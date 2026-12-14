#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/intreadwrite.h>
#include <libavutil/log.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>

#define OPENDJ_FMT_UNKNOWN  0u
#define OPENDJ_FMT_MP3      1u
#define OPENDJ_FMT_FLAC     2u
#define OPENDJ_FMT_WAV      3u
#define OPENDJ_FMT_AIFF     4u
#define OPENDJ_FMT_M4A_AAC  5u
#define OPENDJ_FMT_M4A_ALAC 6u
#define OPENDJ_FMT_OGG      7u

#define OPENDJ_ERR_OPEN        (-1)
#define OPENDJ_ERR_UNSUPPORTED (-2)
#define OPENDJ_ERR_INTERNAL    (-3)
#define OPENDJ_ERR_DECODE      (-4)
#define OPENDJ_ERR_SEEK        (-5)

#define OPENDJ_SEEK_SET  0
#define OPENDJ_SEEK_CUR  1
#define OPENDJ_SEEK_END  2
#define OPENDJ_SEEK_SIZE 3

#define OPENDJ_INITIAL_PENDING_CAP 16384
#define OPENDJ_MAX_CONSECUTIVE_DECODE_ERRORS 64

typedef struct OpenDjFfmpegVersions {
    uint32_t avformat;
    uint32_t avcodec;
    uint32_t swresample;
    uint32_t avutil;
} OpenDjFfmpegVersions;

typedef int32_t (*OpenDjReadCb)(void *opaque, uint8_t *buf, int32_t buf_size);
typedef int64_t (*OpenDjSeekCb)(void *opaque, int64_t offset, int32_t whence);

typedef void (*OpenDjPacketCb)(
    void *opaque,
    int64_t file_pos,
    int64_t pts_samples,
    int64_t duration_samples,
    uint32_t skip_start,
    uint32_t skip_end
);

typedef void (*OpenDjTagCb)(
    void *opaque,
    const char *key,
    const char *value
);

typedef struct OpenDjStreamInfo {
    uint32_t format_code;
    uint32_t src_sample_rate_hz;
    uint32_t out_sample_rate_hz;
    uint32_t channels;
    uint32_t sample_depth;
    uint32_t bitrate_kbps;
    uint32_t duration_ms;
    uint8_t has_duration;
    uint64_t total_frames;
    uint32_t encoder_delay_frames;
    uint32_t encoder_padding_frames;
    uint32_t codec_id;
    const uint8_t *artwork_data;
    uint32_t artwork_size;
    char artwork_mime[64];
    char format_name[64];
} OpenDjStreamInfo;

typedef struct OpenDjDecoder {
    AVFormatContext *fmt_ctx;
    AVIOContext *avio_ctx;
    const AVCodec *codec;
    AVCodecContext *codec_ctx;
    SwrContext *swr_ctx;
    AVPacket *pkt;
    AVPacket *first_pkt;
    AVFrame *frame;
    int has_first_pkt;
    int audio_stream_idx;
    int src_sample_rate_hz;
    int out_sample_rate_hz;
    enum AVCodecID codec_id;
    int64_t origin_pts;
    int has_origin_pts;
    int64_t manual_start_skip_initial;
    int64_t manual_start_skip;
    int demux_eof;
    int codec_eof;
    int swr_flushed;
    uint64_t emitted_frames;

    int swr_in_rate;
    enum AVSampleFormat swr_in_fmt;
    AVChannelLayout swr_in_layout;
    int swr_configured;

    float *pending_left;
    float *pending_right;
    int pending_cap;
    int pending_pos;
    int pending_len;

    void *io_opaque;
    OpenDjReadCb read_cb;
    OpenDjSeekCb seek_cb;
} OpenDjDecoder;

OpenDjFfmpegVersions opendj_ffmpeg_versions(void) {
    OpenDjFfmpegVersions versions;
    versions.avformat = avformat_version();
    versions.avcodec = avcodec_version();
    versions.swresample = swresample_version();
    versions.avutil = avutil_version();
    return versions;
}

void opendj_ffmpeg_init_logging(void) {
    av_log_set_level(AV_LOG_QUIET);
}

static void write_err(char *err_buf, int32_t err_buf_len, const char *msg) {
    if (err_buf == NULL || err_buf_len <= 0) {
        return;
    }
    if (msg == NULL) {
        err_buf[0] = '\0';
        return;
    }
    snprintf(err_buf, (size_t)err_buf_len, "%s", msg);
}

static void write_av_err(char *err_buf, int32_t err_buf_len, const char *prefix, int averr) {
    char av_msg[AV_ERROR_MAX_STRING_SIZE];
    if (err_buf == NULL || err_buf_len <= 0) {
        return;
    }
    av_strerror(averr, av_msg, sizeof(av_msg));
    if (prefix != NULL) {
        snprintf(err_buf, (size_t)err_buf_len, "%s: %s", prefix, av_msg);
    } else {
        snprintf(err_buf, (size_t)err_buf_len, "%s", av_msg);
    }
}

static int shim_avio_read(void *opaque, uint8_t *buf, int buf_size) {
    OpenDjDecoder *dec = (OpenDjDecoder *)opaque;
    int32_t n;
    if (dec == NULL || dec->read_cb == NULL || buf == NULL || buf_size <= 0) {
        return AVERROR(EINVAL);
    }
    n = dec->read_cb(dec->io_opaque, buf, (int32_t)buf_size);
    if (n > 0) {
        return (int)n;
    }
    if (n == 0) {
        return AVERROR_EOF;
    }
    return AVERROR(EIO);
}

static int64_t shim_avio_seek(void *opaque, int64_t offset, int whence) {
    OpenDjDecoder *dec = (OpenDjDecoder *)opaque;
    int base_whence;
    int32_t opendj_whence;
    int64_t pos;

    if (dec == NULL || dec->seek_cb == NULL) {
        return AVERROR(EINVAL);
    }
    if ((whence & AVSEEK_SIZE) != 0) {
        pos = dec->seek_cb(dec->io_opaque, 0, OPENDJ_SEEK_SIZE);
        return pos >= 0 ? pos : AVERROR(EIO);
    }
    base_whence = whence & ~AVSEEK_FORCE;
    if (base_whence == SEEK_SET) {
        opendj_whence = OPENDJ_SEEK_SET;
    } else if (base_whence == SEEK_CUR) {
        opendj_whence = OPENDJ_SEEK_CUR;
    } else if (base_whence == SEEK_END) {
        opendj_whence = OPENDJ_SEEK_END;
    } else {
        return AVERROR(EINVAL);
    }
    pos = dec->seek_cb(dec->io_opaque, offset, opendj_whence);
    return pos >= 0 ? pos : AVERROR(EIO);
}

static int is_pcm_codec(enum AVCodecID codec_id) {
    const char *name = avcodec_get_name(codec_id);
    return (name != NULL && strncmp(name, "pcm_", 4) == 0) ? 1 : 0;
}

static uint32_t detect_format_code(const AVFormatContext *fmt_ctx, enum AVCodecID codec_id) {
    const char *fmt_name = (fmt_ctx != NULL && fmt_ctx->iformat != NULL && fmt_ctx->iformat->name != NULL)
        ? fmt_ctx->iformat->name
        : "";

    switch (codec_id) {
        case AV_CODEC_ID_MP3:
        case AV_CODEC_ID_MP2:
        case AV_CODEC_ID_MP1:
            return OPENDJ_FMT_MP3;
        case AV_CODEC_ID_FLAC:
            return OPENDJ_FMT_FLAC;
        case AV_CODEC_ID_ALAC:
            return OPENDJ_FMT_M4A_ALAC;
        case AV_CODEC_ID_AAC:
        case AV_CODEC_ID_AAC_LATM:
            return OPENDJ_FMT_M4A_AAC;
        case AV_CODEC_ID_VORBIS:
        case AV_CODEC_ID_OPUS:
            return OPENDJ_FMT_OGG;
        default:
            break;
    }

    if (is_pcm_codec(codec_id)) {
        if (strstr(fmt_name, "aiff") != NULL) {
            return OPENDJ_FMT_AIFF;
        }
        if (strstr(fmt_name, "wav") != NULL || strstr(fmt_name, "w64") != NULL) {
            return OPENDJ_FMT_WAV;
        }
    }

    if (strstr(fmt_name, "mp3") != NULL) {
        return OPENDJ_FMT_MP3;
    }
    if (strstr(fmt_name, "flac") != NULL) {
        return OPENDJ_FMT_FLAC;
    }
    if (strstr(fmt_name, "aiff") != NULL) {
        return OPENDJ_FMT_AIFF;
    }
    if (strstr(fmt_name, "wav") != NULL) {
        return OPENDJ_FMT_WAV;
    }
    if (strstr(fmt_name, "ogg") != NULL) {
        return OPENDJ_FMT_OGG;
    }
    if (strstr(fmt_name, "mov") != NULL || strstr(fmt_name, "mp4") != NULL || strstr(fmt_name, "m4a") != NULL) {
        return OPENDJ_FMT_M4A_AAC;
    }
    return OPENDJ_FMT_UNKNOWN;
}

static uint32_t detect_sample_depth(const AVCodecParameters *par) {
    int bits;
    if (par == NULL) {
        return 0u;
    }
    if (par->codec_id == AV_CODEC_ID_MP3 ||
        par->codec_id == AV_CODEC_ID_MP2 ||
        par->codec_id == AV_CODEC_ID_MP1 ||
        par->codec_id == AV_CODEC_ID_AAC ||
        par->codec_id == AV_CODEC_ID_AAC_LATM ||
        par->codec_id == AV_CODEC_ID_VORBIS ||
        par->codec_id == AV_CODEC_ID_OPUS) {
        return 0u;
    }
    if (par->bits_per_raw_sample > 0) {
        return (uint32_t)par->bits_per_raw_sample;
    }
    bits = av_get_bits_per_sample(par->codec_id);
    if (bits > 0) {
        return (uint32_t)bits;
    }
    if (par->bits_per_coded_sample > 0) {
        return (uint32_t)par->bits_per_coded_sample;
    }
    return 0u;
}

static void extract_skip_samples(const AVPacket *pkt, uint32_t *out_skip_start, uint32_t *out_skip_end) {
    size_t sd_size = 0;
    const uint8_t *sd;
    *out_skip_start = 0u;
    *out_skip_end = 0u;
    if (pkt == NULL) {
        return;
    }
    sd = av_packet_get_side_data(pkt, AV_PKT_DATA_SKIP_SAMPLES, &sd_size);
    if (sd != NULL && sd_size >= 8) {
        *out_skip_start = AV_RL32(sd);
        *out_skip_end = AV_RL32(sd + 4);
    }
}

static void detect_artwork(const AVFormatContext *fmt_ctx, OpenDjStreamInfo *info) {
    unsigned int i;
    if (fmt_ctx == NULL || info == NULL) {
        return;
    }
    for (i = 0; i < fmt_ctx->nb_streams; i++) {
        const AVStream *st = fmt_ctx->streams[i];
        if (st == NULL) {
            continue;
        }
        if ((st->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0 &&
            st->attached_pic.data != NULL &&
            st->attached_pic.size > 0) {
            const AVDictionaryEntry *mime_entry = av_dict_get(st->metadata, "mimetype", NULL, 0);
            const char *mime = NULL;

            info->artwork_data = st->attached_pic.data;
            info->artwork_size = (uint32_t)st->attached_pic.size;

            if (mime_entry != NULL && mime_entry->value != NULL && mime_entry->value[0] != '\0') {
                mime = mime_entry->value;
            } else if (st->codecpar != NULL) {
                switch (st->codecpar->codec_id) {
                    case AV_CODEC_ID_MJPEG:
                    case AV_CODEC_ID_JPEG2000:
                        mime = "image/jpeg";
                        break;
                    case AV_CODEC_ID_PNG:
                        mime = "image/png";
                        break;
                    case AV_CODEC_ID_WEBP:
                        mime = "image/webp";
                        break;
                    case AV_CODEC_ID_GIF:
                        mime = "image/gif";
                        break;
                    case AV_CODEC_ID_BMP:
                        mime = "image/bmp";
                        break;
                    default:
                        break;
                }
            }

            if (mime == NULL) {
                const uint8_t *d = st->attached_pic.data;
                int sz = st->attached_pic.size;
                if (sz >= 3 && d[0] == 0xFF && d[1] == 0xD8 && d[2] == 0xFF) {
                    mime = "image/jpeg";
                } else if (sz >= 4 && d[0] == 0x89 && d[1] == 0x50 && d[2] == 0x4E && d[3] == 0x47) {
                    mime = "image/png";
                } else {
                    mime = "application/octet-stream";
                }
            }
            snprintf(info->artwork_mime, sizeof(info->artwork_mime), "%s", mime);
            return;
        }
    }
}

static void emit_dict_tags(const AVDictionary *dict, void *tag_opaque, OpenDjTagCb tag_cb) {
    const AVDictionaryEntry *entry = NULL;
    if (dict == NULL || tag_cb == NULL) {
        return;
    }
    while ((entry = av_dict_iterate(dict, entry)) != NULL) {
        if (entry->key != NULL && entry->value != NULL) {
            tag_cb(tag_opaque, entry->key, entry->value);
        }
    }
}

static int ensure_pending_capacity(OpenDjDecoder *dec, int needed) {
    int new_cap;
    float *new_left;
    float *new_right;

    if (needed <= dec->pending_cap) {
        return 0;
    }
    new_cap = dec->pending_cap > 0 ? dec->pending_cap : OPENDJ_INITIAL_PENDING_CAP;
    while (new_cap < needed) {
        if (new_cap > INT_MAX / 2) {
            new_cap = needed;
            break;
        }
        new_cap *= 2;
    }

    new_left = (float *)av_realloc_array(dec->pending_left, (size_t)new_cap, sizeof(float));
    if (new_left == NULL) {
        return AVERROR(ENOMEM);
    }
    dec->pending_left = new_left;

    new_right = (float *)av_realloc_array(dec->pending_right, (size_t)new_cap, sizeof(float));
    if (new_right == NULL) {
        return AVERROR(ENOMEM);
    }
    dec->pending_right = new_right;
    dec->pending_cap = new_cap;
    return 0;
}

static int ensure_swr(OpenDjDecoder *dec, const AVFrame *frame, char *err_buf, int32_t err_buf_len) {
    AVChannelLayout in_layout;
    AVChannelLayout out_layout = AV_CHANNEL_LAYOUT_STEREO;
    int ret;
    int in_rate;
    enum AVSampleFormat in_fmt;

    memset(&in_layout, 0, sizeof(in_layout));
    if (frame->ch_layout.order == AV_CHANNEL_ORDER_UNSPEC || frame->ch_layout.nb_channels <= 0) {
        int nb_ch = frame->ch_layout.nb_channels > 0 ? frame->ch_layout.nb_channels : 2;
        av_channel_layout_default(&in_layout, nb_ch);
    } else {
        ret = av_channel_layout_copy(&in_layout, &frame->ch_layout);
        if (ret < 0) {
            write_av_err(err_buf, err_buf_len, "av_channel_layout_copy", ret);
            return ret;
        }
    }

    in_rate = frame->sample_rate > 0 ? frame->sample_rate : dec->src_sample_rate_hz;
    in_fmt = (enum AVSampleFormat)frame->format;

    if (dec->swr_configured &&
        dec->swr_ctx != NULL &&
        dec->swr_in_rate == in_rate &&
        dec->swr_in_fmt == in_fmt &&
        av_channel_layout_compare(&in_layout, &dec->swr_in_layout) == 0) {
        av_channel_layout_uninit(&in_layout);
        return 0;
    }

    ret = swr_alloc_set_opts2(
        &dec->swr_ctx,
        &out_layout,
        AV_SAMPLE_FMT_FLTP,
        dec->out_sample_rate_hz,
        &in_layout,
        in_fmt,
        in_rate,
        0,
        NULL
    );
    if (ret < 0 || dec->swr_ctx == NULL) {
        av_channel_layout_uninit(&in_layout);
        write_av_err(err_buf, err_buf_len, "swr_alloc_set_opts2", ret < 0 ? ret : AVERROR(ENOMEM));
        return ret < 0 ? ret : AVERROR(ENOMEM);
    }

    if (in_layout.nb_channels == 1) {
        /* Unity-gain mono-to-stereo duplication (L = M, R = M) so peak amplitude and
         * `DecodedChunk::copy_mono_mix` (0.5 * (L + R)) match source mono samples exactly. */
        const double mono_matrix[2] = {1.0, 1.0};
        ret = swr_set_matrix(dec->swr_ctx, mono_matrix, 1);
        if (ret < 0) {
            av_channel_layout_uninit(&in_layout);
            write_av_err(err_buf, err_buf_len, "swr_set_matrix", ret);
            return ret;
        }
    }

    ret = swr_init(dec->swr_ctx);
    if (ret < 0) {
        av_channel_layout_uninit(&in_layout);
        write_av_err(err_buf, err_buf_len, "swr_init", ret);
        return ret;
    }

    av_channel_layout_uninit(&dec->swr_in_layout);
    ret = av_channel_layout_copy(&dec->swr_in_layout, &in_layout);
    av_channel_layout_uninit(&in_layout);
    if (ret < 0) {
        write_av_err(err_buf, err_buf_len, "av_channel_layout_copy", ret);
        return ret;
    }

    dec->swr_in_rate = in_rate;
    dec->swr_in_fmt = in_fmt;
    dec->swr_configured = 1;
    return 0;
}

static int read_next_audio_packet(
    OpenDjDecoder *dec,
    AVPacket *pkt,
    void *pkt_opaque,
    OpenDjPacketCb pkt_cb
) {
    int ret;
    AVStream *st = dec->fmt_ctx->streams[dec->audio_stream_idx];

    if (dec->has_first_pkt) {
        av_packet_move_ref(pkt, dec->first_pkt);
        dec->has_first_pkt = 0;
    } else {
        for (;;) {
            ret = av_read_frame(dec->fmt_ctx, pkt);
            if (ret < 0) {
                return ret;
            }
            if (pkt->stream_index == dec->audio_stream_idx) {
                break;
            }
            av_packet_unref(pkt);
        }
    }

    if (pkt_cb != NULL) {
        uint32_t skip_start = 0u;
        uint32_t skip_end = 0u;
        AVRational sample_tb;
        int64_t pts_samples = INT64_MIN;
        int64_t dur_samples = 0;

        sample_tb.num = 1;
        sample_tb.den = dec->src_sample_rate_hz;

        extract_skip_samples(pkt, &skip_start, &skip_end);
        if (pkt->pts != AV_NOPTS_VALUE) {
            pts_samples = av_rescale_q(pkt->pts, st->time_base, sample_tb);
        } else if (pkt->dts != AV_NOPTS_VALUE) {
            pts_samples = av_rescale_q(pkt->dts, st->time_base, sample_tb);
        }
        if (pkt->duration > 0) {
            dur_samples = av_rescale_q(pkt->duration, st->time_base, sample_tb);
        }

        pkt_cb(pkt_opaque, pkt->pos, pts_samples, dur_samples, skip_start, skip_end);
    }

    return 0;
}

/* Returns 1 if dec->frame has audio samples, 0 on clean codec EOF, < 0 on error. */
static int decode_next_frame(
    OpenDjDecoder *dec,
    void *pkt_opaque,
    OpenDjPacketCb pkt_cb,
    char *err_buf,
    int32_t err_buf_len
) {
    int consecutive_errors = 0;
    int had_invalid_data = 0;

    for (;;) {
        int ret = avcodec_receive_frame(dec->codec_ctx, dec->frame);
        if (ret == 0) {
            if (dec->frame->nb_samples <= 0) {
                av_frame_unref(dec->frame);
                continue;
            }
            return 1;
        }
        if (ret == AVERROR_EOF) {
            dec->codec_eof = 1;
            if (had_invalid_data && dec->emitted_frames == 0) {
                write_err(err_buf, err_buf_len, "corrupt audio packets yielded no valid frames");
                return OPENDJ_ERR_DECODE;
            }
            return 0;
        }
        if (ret != AVERROR(EAGAIN)) {
            write_av_err(err_buf, err_buf_len, "avcodec_receive_frame", ret);
            return OPENDJ_ERR_DECODE;
        }

        if (dec->demux_eof) {
            dec->codec_eof = 1;
            return 0;
        }

        ret = read_next_audio_packet(dec, dec->pkt, pkt_opaque, pkt_cb);
        if (ret == AVERROR_EOF) {
            dec->demux_eof = 1;
            ret = avcodec_send_packet(dec->codec_ctx, NULL);
            if (ret < 0 && ret != AVERROR_EOF) {
                write_av_err(err_buf, err_buf_len, "avcodec_send_packet(flush)", ret);
                return OPENDJ_ERR_DECODE;
            }
            continue;
        }
        if (ret < 0) {
            write_av_err(err_buf, err_buf_len, "av_read_frame", ret);
            return OPENDJ_ERR_DECODE;
        }

        ret = avcodec_send_packet(dec->codec_ctx, dec->pkt);
        av_packet_unref(dec->pkt);
        if (ret == AVERROR_INVALIDDATA) {
            had_invalid_data = 1;
            consecutive_errors++;
            if (consecutive_errors >= OPENDJ_MAX_CONSECUTIVE_DECODE_ERRORS) {
                write_err(err_buf, err_buf_len, "too many consecutive corrupt audio packets");
                return OPENDJ_ERR_DECODE;
            }
            continue;
        }
        if (ret < 0 && ret != AVERROR(EAGAIN)) {
            write_av_err(err_buf, err_buf_len, "avcodec_send_packet", ret);
            return OPENDJ_ERR_DECODE;
        }
    }
}

void opendj_decoder_close(OpenDjDecoder *dec) {
    if (dec == NULL) {
        return;
    }
    if (dec->frame != NULL) {
        av_frame_free(&dec->frame);
    }
    if (dec->first_pkt != NULL) {
        av_packet_free(&dec->first_pkt);
    }
    if (dec->pkt != NULL) {
        av_packet_free(&dec->pkt);
    }
    if (dec->swr_ctx != NULL) {
        swr_free(&dec->swr_ctx);
    }
    av_channel_layout_uninit(&dec->swr_in_layout);
    if (dec->codec_ctx != NULL) {
        avcodec_free_context(&dec->codec_ctx);
    }
    if (dec->fmt_ctx != NULL) {
        avformat_close_input(&dec->fmt_ctx);
    }
    if (dec->avio_ctx != NULL) {
        av_freep(&dec->avio_ctx->buffer);
        avio_context_free(&dec->avio_ctx);
    }
    av_freep(&dec->pending_left);
    av_freep(&dec->pending_right);
    av_free(dec);
}

int32_t opendj_decoder_open(
    void *io_opaque,
    OpenDjReadCb read_cb,
    OpenDjSeekCb seek_cb,
    int32_t io_buffer_size,
    const char *url_hint,
    uint32_t target_sample_rate_hz,
    OpenDjDecoder **out_dec,
    OpenDjStreamInfo *out_info,
    void *tag_opaque,
    OpenDjTagCb tag_cb,
    char *err_buf,
    int32_t err_buf_len
) {
    OpenDjDecoder *dec = NULL;
    unsigned char *avio_buf = NULL;
    const AVCodec *codec = NULL;
    AVStream *st = NULL;
    const AVCodecParameters *par = NULL;
    int ret;
    int buf_sz;
    uint32_t first_skip_start = 0u;
    uint32_t first_skip_end = 0u;
    int first_pkt_had_skip_sd = 0;

    if (out_dec == NULL || out_info == NULL || read_cb == NULL || seek_cb == NULL) {
        write_err(err_buf, err_buf_len, "null argument passed to opendj_decoder_open");
        return OPENDJ_ERR_INTERNAL;
    }
    *out_dec = NULL;
    memset(out_info, 0, sizeof(*out_info));

    dec = (OpenDjDecoder *)av_mallocz(sizeof(OpenDjDecoder));
    if (dec == NULL) {
        write_err(err_buf, err_buf_len, "failed to allocate OpenDjDecoder");
        return OPENDJ_ERR_INTERNAL;
    }
    dec->audio_stream_idx = -1;
    dec->io_opaque = io_opaque;
    dec->read_cb = read_cb;
    dec->seek_cb = seek_cb;

    buf_sz = io_buffer_size >= 4096 ? (int)io_buffer_size : 65536;
    avio_buf = (unsigned char *)av_malloc((size_t)buf_sz);
    if (avio_buf == NULL) {
        write_err(err_buf, err_buf_len, "failed to allocate AVIO buffer");
        opendj_decoder_close(dec);
        return OPENDJ_ERR_INTERNAL;
    }

    dec->avio_ctx = avio_alloc_context(
        avio_buf,
        buf_sz,
        0,
        dec,
        shim_avio_read,
        NULL,
        shim_avio_seek
    );
    if (dec->avio_ctx == NULL) {
        av_free(avio_buf);
        write_err(err_buf, err_buf_len, "avio_alloc_context failed");
        opendj_decoder_close(dec);
        return OPENDJ_ERR_INTERNAL;
    }
    dec->avio_ctx->seekable = AVIO_SEEKABLE_NORMAL;

    dec->fmt_ctx = avformat_alloc_context();
    if (dec->fmt_ctx == NULL) {
        write_err(err_buf, err_buf_len, "avformat_alloc_context failed");
        opendj_decoder_close(dec);
        return OPENDJ_ERR_INTERNAL;
    }
    dec->fmt_ctx->pb = dec->avio_ctx;
    dec->fmt_ctx->flags |= AVFMT_FLAG_CUSTOM_IO;

    ret = avformat_open_input(&dec->fmt_ctx, url_hint, NULL, NULL);
    if (ret < 0) {
        /* Note: avformat_open_input frees fmt_ctx on error and sets it to NULL, leaving avio_ctx intact. */
        write_av_err(err_buf, err_buf_len, "avformat_open_input", ret);
        opendj_decoder_close(dec);
        return OPENDJ_ERR_OPEN;
    }

    ret = avformat_find_stream_info(dec->fmt_ctx, NULL);
    if (ret < 0) {
        write_av_err(err_buf, err_buf_len, "avformat_find_stream_info", ret);
        opendj_decoder_close(dec);
        return OPENDJ_ERR_OPEN;
    }

    ret = av_find_best_stream(dec->fmt_ctx, AVMEDIA_TYPE_AUDIO, -1, -1, &codec, 0);
    if (ret < 0 || codec == NULL) {
        write_av_err(err_buf, err_buf_len, "no supported audio stream", ret < 0 ? ret : AVERROR_DECODER_NOT_FOUND);
        opendj_decoder_close(dec);
        return OPENDJ_ERR_UNSUPPORTED;
    }
    dec->audio_stream_idx = ret;
    st = dec->fmt_ctx->streams[dec->audio_stream_idx];
    par = st->codecpar;

    if (par == NULL || par->sample_rate <= 0 || par->ch_layout.nb_channels <= 0) {
        write_err(err_buf, err_buf_len, "audio stream has invalid sample rate or channel count");
        opendj_decoder_close(dec);
        return OPENDJ_ERR_UNSUPPORTED;
    }

    dec->codec = codec;
    dec->codec_id = par->codec_id;
    dec->src_sample_rate_hz = par->sample_rate;
    dec->out_sample_rate_hz = target_sample_rate_hz > 0
        ? (int)target_sample_rate_hz
        : par->sample_rate;

    dec->codec_ctx = avcodec_alloc_context3(codec);
    if (dec->codec_ctx == NULL) {
        write_err(err_buf, err_buf_len, "avcodec_alloc_context3 failed");
        opendj_decoder_close(dec);
        return OPENDJ_ERR_INTERNAL;
    }

    ret = avcodec_parameters_to_context(dec->codec_ctx, par);
    if (ret < 0) {
        write_av_err(err_buf, err_buf_len, "avcodec_parameters_to_context", ret);
        opendj_decoder_close(dec);
        return OPENDJ_ERR_OPEN;
    }

    /* ADR 0004: single-threaded per track (no nested worker thread pools). */
    dec->codec_ctx->thread_count = 1;
    dec->codec_ctx->pkt_timebase = st->time_base;

    ret = avcodec_open2(dec->codec_ctx, codec, NULL);
    if (ret < 0) {
        write_av_err(err_buf, err_buf_len, "avcodec_open2", ret);
        opendj_decoder_close(dec);
        return OPENDJ_ERR_OPEN;
    }

    dec->pkt = av_packet_alloc();
    dec->first_pkt = av_packet_alloc();
    dec->frame = av_frame_alloc();
    if (dec->pkt == NULL || dec->first_pkt == NULL || dec->frame == NULL) {
        write_err(err_buf, err_buf_len, "failed to allocate AVPacket/AVFrame");
        opendj_decoder_close(dec);
        return OPENDJ_ERR_INTERNAL;
    }

    if (ensure_pending_capacity(dec, OPENDJ_INITIAL_PENDING_CAP) < 0) {
        write_err(err_buf, err_buf_len, "failed to allocate staging buffer");
        opendj_decoder_close(dec);
        return OPENDJ_ERR_INTERNAL;
    }

    /*
     * Peek the first audio packet (from avformat_find_stream_info's buffered packets) so we can
     * inspect AV_PKT_DATA_SKIP_SAMPLES immediately at open() time for gapless priming parity.
     */
    for (;;) {
        ret = av_read_frame(dec->fmt_ctx, dec->first_pkt);
        if (ret == AVERROR_EOF) {
            dec->has_first_pkt = 0;
            dec->demux_eof = 1;
            break;
        }
        if (ret < 0) {
            write_av_err(err_buf, err_buf_len, "av_read_frame(initial)", ret);
            opendj_decoder_close(dec);
            return OPENDJ_ERR_OPEN;
        }
        if (dec->first_pkt->stream_index == dec->audio_stream_idx) {
            size_t sd_size = 0;
            dec->has_first_pkt = 1;
            if (av_packet_get_side_data(dec->first_pkt, AV_PKT_DATA_SKIP_SAMPLES, &sd_size) != NULL &&
                sd_size >= 8) {
                first_pkt_had_skip_sd = 1;
                extract_skip_samples(dec->first_pkt, &first_skip_start, &first_skip_end);
            }
            break;
        }
        av_packet_unref(dec->first_pkt);
    }

    /* Establish origin_pts (stream PTS corresponding to output frame 0 after priming). */
    if (st->start_time != AV_NOPTS_VALUE && st->start_time > 0) {
        dec->origin_pts = st->start_time;
        dec->has_origin_pts = 1;
    } else if (dec->has_first_pkt && dec->first_pkt->pts != AV_NOPTS_VALUE) {
        AVRational src_tb = {1, dec->src_sample_rate_hz};
        int64_t skip_pts = av_rescale_q((int64_t)first_skip_start, src_tb, st->time_base);
        dec->origin_pts = dec->first_pkt->pts + skip_pts;
        dec->has_origin_pts = 1;
    } else {
        dec->origin_pts = 0;
        dec->has_origin_pts = 1;
    }

    /*
     * If codecpar->initial_padding > 0 but packet 0 carried no AV_PKT_DATA_SKIP_SAMPLES,
     * trim initial_padding manually so frame 0 is still gapless-aligned without double-skipping.
     */
    if (!first_pkt_had_skip_sd && par->initial_padding > 0) {
        int64_t pad_out = (dec->out_sample_rate_hz == dec->src_sample_rate_hz)
            ? (int64_t)par->initial_padding
            : av_rescale_rnd(
                  (int64_t)par->initial_padding,
                  dec->out_sample_rate_hz,
                  dec->src_sample_rate_hz,
                  AV_ROUND_NEAR_INF
              );
        dec->manual_start_skip_initial = pad_out;
        dec->manual_start_skip = pad_out;
    }

    /* Populate OpenDjStreamInfo */
    out_info->format_code = detect_format_code(dec->fmt_ctx, par->codec_id);
    out_info->src_sample_rate_hz = (uint32_t)dec->src_sample_rate_hz;
    out_info->out_sample_rate_hz = (uint32_t)dec->out_sample_rate_hz;
    out_info->channels = (uint32_t)par->ch_layout.nb_channels;
    out_info->sample_depth = detect_sample_depth(par);
    out_info->codec_id = (uint32_t)par->codec_id;

    {
        int64_t bps = par->bit_rate > 0 ? par->bit_rate : dec->fmt_ctx->bit_rate;
        if (bps > 0) {
            int64_t kbps = (bps + 500) / 1000;
            if (kbps < 1) {
                kbps = 1;
            }
            if (kbps > (int64_t)UINT32_MAX) {
                kbps = (int64_t)UINT32_MAX;
            }
            out_info->bitrate_kbps = (uint32_t)kbps;
        }
    }

    if (st->duration != AV_NOPTS_VALUE && st->duration > 0) {
        AVRational ms_tb = {1, 1000};
        AVRational out_tb = {1, dec->out_sample_rate_hz};
        int64_t ms = av_rescale_q(st->duration, st->time_base, ms_tb);
        int64_t frames = av_rescale_q(st->duration, st->time_base, out_tb);
        if (ms >= 0 && frames >= 0) {
            out_info->has_duration = 1;
            out_info->duration_ms = ms > (int64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)ms;
            out_info->total_frames = (uint64_t)frames;
        }
    } else if (dec->fmt_ctx->duration != AV_NOPTS_VALUE && dec->fmt_ctx->duration > 0) {
        AVRational us_tb = {1, AV_TIME_BASE};
        AVRational out_tb = {1, dec->out_sample_rate_hz};
        int64_t ms = dec->fmt_ctx->duration / 1000;
        int64_t frames = av_rescale_q(dec->fmt_ctx->duration, us_tb, out_tb);
        if (ms >= 0 && frames >= 0) {
            out_info->has_duration = 1;
            out_info->duration_ms = ms > (int64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)ms;
            out_info->total_frames = (uint64_t)frames;
        }
    }

    {
        uint32_t delay = par->initial_padding > 0 ? (uint32_t)par->initial_padding : 0u;
        uint32_t pad = par->trailing_padding > 0 ? (uint32_t)par->trailing_padding : 0u;
        if (first_skip_start > delay) {
            delay = first_skip_start;
        }
        if (first_skip_end > pad) {
            pad = first_skip_end;
        }
        out_info->encoder_delay_frames = delay;
        out_info->encoder_padding_frames = pad;
    }

    if (dec->fmt_ctx->iformat != NULL && dec->fmt_ctx->iformat->name != NULL) {
        snprintf(out_info->format_name, sizeof(out_info->format_name), "%s", dec->fmt_ctx->iformat->name);
    }

    detect_artwork(dec->fmt_ctx, out_info);

    /* Emit container tags first, then audio stream tags (stream tags may supplement/override). */
    emit_dict_tags(dec->fmt_ctx->metadata, tag_opaque, tag_cb);
    emit_dict_tags(st->metadata, tag_opaque, tag_cb);

    *out_dec = dec;
    return 0;
}

int32_t opendj_decoder_read_chunk(
    OpenDjDecoder *dec,
    float *out_left,
    float *out_right,
    int32_t max_frames,
    void *pkt_opaque,
    OpenDjPacketCb pkt_cb,
    char *err_buf,
    int32_t err_buf_len
) {
    int written = 0;
    int limit;

    if (dec == NULL || out_left == NULL || out_right == NULL || max_frames <= 0) {
        write_err(err_buf, err_buf_len, "invalid argument passed to opendj_decoder_read_chunk");
        return OPENDJ_ERR_INTERNAL;
    }
    limit = (int)max_frames;

    /* Drain any leftover samples staged from the previous frame. */
    if (dec->pending_pos < dec->pending_len) {
        int avail = dec->pending_len - dec->pending_pos;
        int copy_n = avail < limit ? avail : limit;
        memcpy(out_left, dec->pending_left + dec->pending_pos, (size_t)copy_n * sizeof(float));
        memcpy(out_right, dec->pending_right + dec->pending_pos, (size_t)copy_n * sizeof(float));
        dec->pending_pos += copy_n;
        written += copy_n;
        if (dec->pending_pos >= dec->pending_len) {
            dec->pending_pos = 0;
            dec->pending_len = 0;
        }
    }

    while (written < limit) {
        if (!dec->codec_eof) {
            int got = decode_next_frame(dec, pkt_opaque, pkt_cb, err_buf, err_buf_len);
            int space;
            int out_est;
            int ret;

            if (got < 0) {
                return got;
            }
            if (got == 1) {
                ret = ensure_swr(dec, dec->frame, err_buf, err_buf_len);
                if (ret < 0) {
                    av_frame_unref(dec->frame);
                    return OPENDJ_ERR_DECODE;
                }

                if (dec->emitted_frames == 0 && written == 0 && dec->frame->pts != AV_NOPTS_VALUE) {
                    dec->origin_pts = dec->frame->pts;
                    dec->has_origin_pts = 1;
                }

                out_est = swr_get_out_samples(dec->swr_ctx, dec->frame->nb_samples);
                if (out_est < 0) {
                    av_frame_unref(dec->frame);
                    write_av_err(err_buf, err_buf_len, "swr_get_out_samples", out_est);
                    return OPENDJ_ERR_DECODE;
                }

                space = limit - written;
                if (dec->manual_start_skip == 0 && out_est <= space && dec->pending_len == 0) {
                    /* Fast zero-copy path directly into caller's DecodedChunk planes. */
                    uint8_t *out_planes[2];
                    int converted;
                    out_planes[0] = (uint8_t *)(out_left + written);
                    out_planes[1] = (uint8_t *)(out_right + written);

                    converted = swr_convert(
                        dec->swr_ctx,
                        out_planes,
                        space,
                        (const uint8_t *const *)dec->frame->extended_data,
                        dec->frame->nb_samples
                    );
                    av_frame_unref(dec->frame);
                    if (converted < 0) {
                        write_av_err(err_buf, err_buf_len, "swr_convert", converted);
                        return OPENDJ_ERR_DECODE;
                    }
                    written += converted;
                } else {
                    /* Reusable staging path for frame overflow or initial manual skip. */
                    uint8_t *tmp_planes[2];
                    int converted;
                    int start_idx = 0;
                    int avail;

                    ret = ensure_pending_capacity(dec, out_est > 0 ? out_est : 1);
                    if (ret < 0) {
                        av_frame_unref(dec->frame);
                        write_err(err_buf, err_buf_len, "out of memory resizing staging buffer");
                        return OPENDJ_ERR_INTERNAL;
                    }

                    tmp_planes[0] = (uint8_t *)dec->pending_left;
                    tmp_planes[1] = (uint8_t *)dec->pending_right;

                    converted = swr_convert(
                        dec->swr_ctx,
                        tmp_planes,
                        dec->pending_cap,
                        (const uint8_t *const *)dec->frame->extended_data,
                        dec->frame->nb_samples
                    );
                    av_frame_unref(dec->frame);
                    if (converted < 0) {
                        write_av_err(err_buf, err_buf_len, "swr_convert", converted);
                        return OPENDJ_ERR_DECODE;
                    }

                    if (dec->manual_start_skip > 0) {
                        int64_t skip = dec->manual_start_skip < (int64_t)converted
                            ? dec->manual_start_skip
                            : (int64_t)converted;
                        start_idx = (int)skip;
                        dec->manual_start_skip -= skip;
                    }

                    avail = converted - start_idx;
                    if (avail > 0) {
                        int copy_n = avail < space ? avail : space;
                        memcpy(out_left + written, dec->pending_left + start_idx, (size_t)copy_n * sizeof(float));
                        memcpy(out_right + written, dec->pending_right + start_idx, (size_t)copy_n * sizeof(float));
                        written += copy_n;
                        if (copy_n < avail) {
                            dec->pending_pos = start_idx + copy_n;
                            dec->pending_len = converted;
                        }
                    }
                }
                continue;
            }
        }

        /* Codec reached EOF: flush any residual resampler delay tail. */
        if (!dec->swr_flushed) {
            if (dec->swr_ctx != NULL) {
                int delayed = swr_get_out_samples(dec->swr_ctx, 0);
                if (delayed > 0) {
                    uint8_t *tmp_planes[2];
                    int converted;
                    int start_idx = 0;
                    int avail;
                    int space = limit - written;
                    int ret = ensure_pending_capacity(dec, delayed);
                    if (ret < 0) {
                        write_err(err_buf, err_buf_len, "out of memory flushing resampler");
                        return OPENDJ_ERR_INTERNAL;
                    }

                    tmp_planes[0] = (uint8_t *)dec->pending_left;
                    tmp_planes[1] = (uint8_t *)dec->pending_right;

                    converted = swr_convert(dec->swr_ctx, tmp_planes, dec->pending_cap, NULL, 0);
                    if (converted < 0) {
                        write_av_err(err_buf, err_buf_len, "swr_convert(flush)", converted);
                        return OPENDJ_ERR_DECODE;
                    }
                    if (converted == 0) {
                        dec->swr_flushed = 1;
                        break;
                    }

                    if (dec->manual_start_skip > 0) {
                        int64_t skip = dec->manual_start_skip < (int64_t)converted
                            ? dec->manual_start_skip
                            : (int64_t)converted;
                        start_idx = (int)skip;
                        dec->manual_start_skip -= skip;
                    }
                    avail = converted - start_idx;
                    if (avail > 0) {
                        int copy_n = avail < space ? avail : space;
                        memcpy(out_left + written, dec->pending_left + start_idx, (size_t)copy_n * sizeof(float));
                        memcpy(out_right + written, dec->pending_right + start_idx, (size_t)copy_n * sizeof(float));
                        written += copy_n;
                        if (copy_n < avail) {
                            dec->pending_pos = start_idx + copy_n;
                            dec->pending_len = converted;
                        }
                    }
                    if (swr_get_delay(dec->swr_ctx, dec->out_sample_rate_hz) == 0) {
                        dec->swr_flushed = 1;
                    }
                    continue;
                }
            }
            dec->swr_flushed = 1;
        }
        break;
    }

    dec->emitted_frames += (uint64_t)written;
    return (int32_t)written;
}

static int64_t codec_seek_preroll_samples(const OpenDjDecoder *dec) {
    int64_t preroll = 0;
    const AVStream *st = dec->fmt_ctx->streams[dec->audio_stream_idx];

    if (dec->codec_id == AV_CODEC_ID_MP3 ||
        dec->codec_id == AV_CODEC_ID_MP2 ||
        dec->codec_id == AV_CODEC_ID_MP1) {
        /* 10 MPEG-1 Layer III frames covers the full 511-byte bit reservoir even at low VBR rates. */
        preroll = 11520;
    } else if (dec->codec_id == AV_CODEC_ID_AAC ||
               dec->codec_id == AV_CODEC_ID_AAC_LATM ||
               dec->codec_id == AV_CODEC_ID_VORBIS ||
               dec->codec_id == AV_CODEC_ID_OPUS) {
        preroll = 4096;
    }

    if (st != NULL && st->codecpar != NULL && (int64_t)st->codecpar->seek_preroll > preroll) {
        preroll = (int64_t)st->codecpar->seek_preroll;
    }
    if (dec->out_sample_rate_hz != dec->src_sample_rate_hz && preroll < 256) {
        preroll = 256;
    }
    return preroll;
}

static int reset_codec_for_seek_start(OpenDjDecoder *dec, char *err_buf, int32_t err_buf_len) {
    AVStream *st = dec->fmt_ctx->streams[dec->audio_stream_idx];
    AVCodecContext *new_ctx = avcodec_alloc_context3(dec->codec);
    int ret;

    if (new_ctx == NULL) {
        write_err(err_buf, err_buf_len, "avcodec_alloc_context3(seek reset) failed");
        return AVERROR(ENOMEM);
    }
    ret = avcodec_parameters_to_context(new_ctx, st->codecpar);
    if (ret < 0) {
        avcodec_free_context(&new_ctx);
        write_av_err(err_buf, err_buf_len, "avcodec_parameters_to_context(seek reset)", ret);
        return ret;
    }
    new_ctx->thread_count = 1;
    new_ctx->pkt_timebase = st->time_base;
    ret = avcodec_open2(new_ctx, dec->codec, NULL);
    if (ret < 0) {
        avcodec_free_context(&new_ctx);
        write_av_err(err_buf, err_buf_len, "avcodec_open2(seek reset)", ret);
        return ret;
    }
    avcodec_free_context(&dec->codec_ctx);
    dec->codec_ctx = new_ctx;
    return 0;
}

int32_t opendj_decoder_seek_frame(
    OpenDjDecoder *dec,
    uint64_t target_frame,
    uint64_t *out_landed_frame,
    char *err_buf,
    int32_t err_buf_len
) {
    AVStream *st;
    int64_t target_src;
    int64_t preroll;
    int attempt;

    if (dec == NULL || out_landed_frame == NULL) {
        write_err(err_buf, err_buf_len, "null argument passed to opendj_decoder_seek_frame");
        return OPENDJ_ERR_INTERNAL;
    }
    if (target_frame > (uint64_t)INT64_MAX) {
        write_err(err_buf, err_buf_len, "target_frame exceeds int64 range");
        return OPENDJ_ERR_SEEK;
    }

    st = dec->fmt_ctx->streams[dec->audio_stream_idx];
    target_src = (dec->out_sample_rate_hz == dec->src_sample_rate_hz)
        ? (int64_t)target_frame
        : av_rescale_rnd((int64_t)target_frame, dec->src_sample_rate_hz, dec->out_sample_rate_hz, AV_ROUND_DOWN);
    preroll = codec_seek_preroll_samples(dec);

    for (attempt = 0; attempt < 2; attempt++) {
        int64_t seek_src = (attempt == 0 && target_src > preroll) ? (target_src - preroll) : 0;
        int ret;
        int have_pos = 0;
        int64_t cur_out_frame = 0;
        int overshot = 0;

        if (seek_src == 0) {
            AVRational src_tb = {1, dec->src_sample_rate_hz};
            int64_t back_margin = av_rescale_q(preroll + 8192, src_tb, st->time_base);
            int64_t seek_ts = dec->origin_pts - back_margin;
            int64_t hi = dec->origin_pts > 0 ? dec->origin_pts : 0;
            ret = avformat_seek_file(dec->fmt_ctx, dec->audio_stream_idx, INT64_MIN, seek_ts, hi, 0);
            if (ret < 0) {
                ret = av_seek_frame(dec->fmt_ctx, dec->audio_stream_idx, seek_ts, AVSEEK_FLAG_BACKWARD);
            }
            if (ret < 0) {
                ret = av_seek_frame(dec->fmt_ctx, dec->audio_stream_idx, 0, AVSEEK_FLAG_BYTE);
            }
        } else {
            AVRational src_tb = {1, dec->src_sample_rate_hz};
            int64_t seek_ts = dec->origin_pts + av_rescale_q(seek_src, src_tb, st->time_base);
            ret = av_seek_frame(dec->fmt_ctx, dec->audio_stream_idx, seek_ts, AVSEEK_FLAG_BACKWARD);
            if (ret < 0 && attempt == 0) {
                continue;
            }
        }

        if (ret < 0) {
            write_av_err(err_buf, err_buf_len, "av_seek_frame", ret);
            return OPENDJ_ERR_SEEK;
        }

        /* Reset codec, resampler, and staging state cleanly. */
        if (seek_src == 0) {
            /* Full codec reopen on seek-to-start clears decoder state not zeroed by flush (e.g. AAC PNS/window state). */
            ret = reset_codec_for_seek_start(dec, err_buf, err_buf_len);
            if (ret < 0) {
                return OPENDJ_ERR_SEEK;
            }
        } else {
            avcodec_flush_buffers(dec->codec_ctx);
        }
        if (dec->has_first_pkt) {
            av_packet_unref(dec->first_pkt);
            dec->has_first_pkt = 0;
        }
        if (dec->swr_ctx != NULL) {
            swr_close(dec->swr_ctx);
            if (dec->swr_configured && dec->swr_in_layout.nb_channels == 1) {
                const double mono_matrix[2] = {1.0, 1.0};
                ret = swr_set_matrix(dec->swr_ctx, mono_matrix, 1);
                if (ret < 0) {
                    write_av_err(err_buf, err_buf_len, "swr_set_matrix(after seek)", ret);
                    return OPENDJ_ERR_SEEK;
                }
            }
            ret = swr_init(dec->swr_ctx);
            if (ret < 0) {
                write_av_err(err_buf, err_buf_len, "swr_init(after seek)", ret);
                return OPENDJ_ERR_SEEK;
            }
        }
        dec->pending_pos = 0;
        dec->pending_len = 0;
        dec->demux_eof = 0;
        dec->codec_eof = 0;
        dec->swr_flushed = 0;
        dec->manual_start_skip = (seek_src == 0) ? dec->manual_start_skip_initial : 0;

        /* Decode and discard forward until we land accurately on target_frame. */
        for (;;) {
            int got = decode_next_frame(dec, NULL, NULL, err_buf, err_buf_len);
            int out_est;
            uint8_t *tmp_planes[2];
            int converted;
            int start_idx = 0;
            int avail;
            int64_t frame_end;

            if (got < 0) {
                return OPENDJ_ERR_SEEK;
            }
            if (got == 0) {
                /* Flush resampler delay before concluding EOF. */
                if (dec->swr_ctx != NULL && !dec->swr_flushed) {
                    int delayed = swr_get_out_samples(dec->swr_ctx, 0);
                    if (delayed > 0 && ensure_pending_capacity(dec, delayed) == 0) {
                        tmp_planes[0] = (uint8_t *)dec->pending_left;
                        tmp_planes[1] = (uint8_t *)dec->pending_right;
                        converted = swr_convert(dec->swr_ctx, tmp_planes, dec->pending_cap, NULL, 0);
                        if (converted > 0) {
                            if (dec->manual_start_skip > 0) {
                                int64_t skip = dec->manual_start_skip < (int64_t)converted
                                    ? dec->manual_start_skip
                                    : (int64_t)converted;
                                start_idx = (int)skip;
                                dec->manual_start_skip -= skip;
                            }
                            avail = converted - start_idx;
                            frame_end = cur_out_frame + (int64_t)avail;
                            if (avail > 0 && frame_end > (int64_t)target_frame) {
                                int64_t drop = (int64_t)target_frame > cur_out_frame
                                    ? ((int64_t)target_frame - cur_out_frame)
                                    : 0;
                                dec->pending_pos = start_idx + (int)drop;
                                dec->pending_len = start_idx + avail;
                                dec->swr_flushed = 1;
                                *out_landed_frame = (uint64_t)(cur_out_frame + drop);
                                dec->emitted_frames = *out_landed_frame;
                                return 0;
                            }
                            cur_out_frame = frame_end;
                        }
                    }
                    dec->swr_flushed = 1;
                }
                *out_landed_frame = cur_out_frame > 0 ? (uint64_t)cur_out_frame : 0u;
                dec->emitted_frames = *out_landed_frame;
                return 0;
            }

            ret = ensure_swr(dec, dec->frame, err_buf, err_buf_len);
            if (ret < 0) {
                av_frame_unref(dec->frame);
                return OPENDJ_ERR_SEEK;
            }

            if (!have_pos) {
                int64_t pts = dec->frame->best_effort_timestamp != AV_NOPTS_VALUE
                    ? dec->frame->best_effort_timestamp
                    : dec->frame->pts;
                int64_t frame_src = 0;

                if (seek_src == 0 && (pts == AV_NOPTS_VALUE || pts <= dec->origin_pts)) {
                    frame_src = 0;
                } else if (pts != AV_NOPTS_VALUE) {
                    AVRational src_tb = {1, dec->src_sample_rate_hz};
                    frame_src = av_rescale_q(pts - dec->origin_pts, st->time_base, src_tb);
                    if (frame_src < 0) {
                        frame_src = 0;
                    }
                }

                cur_out_frame = (dec->out_sample_rate_hz == dec->src_sample_rate_hz)
                    ? frame_src
                    : av_rescale_rnd(frame_src, dec->out_sample_rate_hz, dec->src_sample_rate_hz, AV_ROUND_NEAR_INF);

                if (cur_out_frame > (int64_t)target_frame && attempt == 0 && seek_src > 0) {
                    av_frame_unref(dec->frame);
                    overshot = 1;
                    break;
                }
                have_pos = 1;
            }

            out_est = swr_get_out_samples(dec->swr_ctx, dec->frame->nb_samples);
            if (out_est < 0) {
                av_frame_unref(dec->frame);
                write_av_err(err_buf, err_buf_len, "swr_get_out_samples(seek)", out_est);
                return OPENDJ_ERR_SEEK;
            }
            if (ensure_pending_capacity(dec, out_est > 0 ? out_est : 1) < 0) {
                av_frame_unref(dec->frame);
                write_err(err_buf, err_buf_len, "out of memory during seek");
                return OPENDJ_ERR_INTERNAL;
            }

            tmp_planes[0] = (uint8_t *)dec->pending_left;
            tmp_planes[1] = (uint8_t *)dec->pending_right;
            converted = swr_convert(
                dec->swr_ctx,
                tmp_planes,
                dec->pending_cap,
                (const uint8_t *const *)dec->frame->extended_data,
                dec->frame->nb_samples
            );
            av_frame_unref(dec->frame);
            if (converted < 0) {
                write_av_err(err_buf, err_buf_len, "swr_convert(seek)", converted);
                return OPENDJ_ERR_SEEK;
            }

            if (dec->manual_start_skip > 0) {
                int64_t skip = dec->manual_start_skip < (int64_t)converted
                    ? dec->manual_start_skip
                    : (int64_t)converted;
                start_idx = (int)skip;
                dec->manual_start_skip -= skip;
            }

            avail = converted - start_idx;
            frame_end = cur_out_frame + (int64_t)avail;
            if (avail == 0 || frame_end <= (int64_t)target_frame) {
                cur_out_frame = frame_end;
                continue;
            }

            {
                int64_t drop = (int64_t)target_frame > cur_out_frame
                    ? ((int64_t)target_frame - cur_out_frame)
                    : 0;
                dec->pending_pos = start_idx + (int)drop;
                dec->pending_len = start_idx + avail;
                *out_landed_frame = (uint64_t)(cur_out_frame + drop);
                dec->emitted_frames = *out_landed_frame;
                return 0;
            }
        }

        if (!overshot) {
            break;
        }
    }

    write_err(err_buf, err_buf_len, "seek failed after fallback");
    return OPENDJ_ERR_SEEK;
}
