#include <stdint.h>

#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libswresample/swresample.h>

typedef struct OpenDjFfmpegVersions {
    uint32_t avformat;
    uint32_t avcodec;
    uint32_t swresample;
    uint32_t avutil;
} OpenDjFfmpegVersions;

OpenDjFfmpegVersions opendj_ffmpeg_versions(void) {
    OpenDjFfmpegVersions versions;
    versions.avformat = avformat_version();
    versions.avcodec = avcodec_version();
    versions.swresample = swresample_version();
    versions.avutil = avutil_version();
    return versions;
}
