#version 300 es

precision highp float;
precision highp usampler2D;

in vec2 v_uv;
out vec4 frag_color;

// Packed 2D integer data texture storing 150 fps detailed waveform columns row-major:
// - mode 0 (3-Band PWV7): RGBA8UI where R=Low, G=Mid, B=High (0..127)
// - mode 1 (RGB PWV5):    RG8UI / RGBA8UI where R=lo byte, G=hi byte of u16 LE (RRRGGGBBBHHHHH00)
// - mode 2 (Blue PWV3):   R8UI / RGBA8UI where R=(whiteness<<5 | height)
uniform usampler2D u_wave_tex;

// Rendering mode: 0 = 3-Band (PWV7+PWVC), 1 = RGB (PWV5), 2 = Blue/Mono (PWV3).
uniform int u_mode;
// Texture row width in texels (e.g. 4096) and total column count in the track.
uniform int u_tex_width;
uniform int u_total_cols;
// Playhead column coordinate (150 fps fractional column index) and normalized playhead X (0..1).
uniform float u_playhead_col;
uniform float u_playhead_x;
// Number of waveform columns spanning the full viewport width (incorporates 1.5^(1-scaleIdx/1000) & BPM scale).
uniform float u_visible_cols;
// Viewport height in physical pixels for crisp anti-aliased bar edges and center axis.
uniform float u_viewport_height;
// PWVC 3-band normalization gains in percent (default vec3(100.0, 100.0, 100.0)).
uniform vec3 u_pwvc;
// Active loop highlight range in 150 fps columns (u_loop_active > 0.5 enables tint).
uniform float u_loop_start_col;
uniform float u_loop_end_col;
uniform float u_loop_active;

const vec3 COLOR_BG = vec3(0.051, 0.067, 0.090);
const vec3 COLOR_AXIS = vec3(0.180, 0.212, 0.263);
const vec3 COLOR_LOW = vec3(0.000, 0.333333, 0.882353);   // #0055E1
const vec3 COLOR_MID = vec3(1.000, 0.650980, 0.000000);   // #FFA600
const vec3 COLOR_HIGH = vec3(1.000, 1.000000, 1.000000);  // #FFFFFF
const vec3 COLOR_LOOP_TINT = vec3(1.000, 0.651, 0.000);

uvec4 fetch_col(int col_idx) {
    int safe_w = max(u_tex_width, 1);
    int y = col_idx / safe_w;
    int x = col_idx - y * safe_w;
    return texelFetch(u_wave_tex, ivec2(x, y), 0);
}

void main() {
    float col_f = u_playhead_col + (v_uv.x - u_playhead_x) * u_visible_cols;
    int col_idx = int(floor(col_f));

    vec3 color = COLOR_BG;
    float dist_y = abs(v_uv.y * 2.0 - 1.0);
    float aa = 2.0 / max(u_viewport_height, 1.0);

    // Subtle center baseline.
    if (dist_y < aa) {
        color = COLOR_AXIS;
    }

    // Active loop background band tint.
    if (u_loop_active > 0.5 && col_f >= u_loop_start_col && col_f <= u_loop_end_col) {
        color = mix(color, COLOR_LOOP_TINT, 0.14);
    }

    if (col_idx >= 0 && col_idx < u_total_cols) {
        uvec4 sample_raw = fetch_col(col_idx);

        if (u_mode == 0) {
            // 3-Band PWV7 with PWVC normalization gains.
            vec3 gains = max(u_pwvc, vec3(1.0)) * 0.01;
            float low_h = clamp((float(sample_raw.r) / 127.0) * gains.x, 0.0, 1.0);
            float mid_h = clamp((float(sample_raw.g) / 127.0) * gains.y, 0.0, 1.0);
            float high_h = clamp((float(sample_raw.b) / 127.0) * gains.z, 0.0, 1.0);

            float low_mask = 1.0 - smoothstep(max(low_h - aa, 0.0), low_h + aa, dist_y);
            float mid_mask = 1.0 - smoothstep(max(mid_h - aa, 0.0), mid_h + aa, dist_y);
            float high_mask = 1.0 - smoothstep(max(high_h - aa, 0.0), high_h + aa, dist_y);

            color = mix(color, COLOR_LOW, low_mask * step(0.004, low_h));
            color = mix(color, COLOR_MID, mid_mask * step(0.004, mid_h) * 0.92);
            color = mix(color, COLOR_HIGH, high_mask * step(0.004, high_h) * 0.96);
        } else if (u_mode == 1) {
            // RGB PWV5: little-endian u16 packed as RRRGGGBBBHHHHH00.
            uint word = sample_raw.r | (sample_raw.g << 8u);
            float r = float((word >> 13u) & 7u) / 7.0;
            float g = float((word >> 10u) & 7u) / 7.0;
            float b = float((word >> 7u) & 7u) / 7.0;
            float h = float((word >> 2u) & 31u) / 31.0;
            float mask = 1.0 - smoothstep(max(h - aa, 0.0), h + aa, dist_y);
            vec3 rgb = mix(vec3(0.08, 0.14, 0.25), vec3(r, g, b), 0.95);
            color = mix(color, rgb, mask * step(0.004, h));
        } else {
            // Blue / Mono PWV3: bits 7..5 whiteness (0..7), bits 4..0 height (0..31).
            uint byte_val = sample_raw.r;
            float whiteness = float((byte_val >> 5u) & 7u) / 7.0;
            float h = float(byte_val & 31u) / 31.0;
            float mask = 1.0 - smoothstep(max(h - aa, 0.0), h + aa, dist_y);
            vec3 blue_col = mix(COLOR_LOW, COLOR_HIGH, whiteness * 0.85);
            color = mix(color, blue_col, mask * step(0.004, h));
        }

        // Subtle dimming for already-played audio left of the playhead.
        if (v_uv.x < u_playhead_x) {
            color *= 0.80;
        }
    }

    frag_color = vec4(color, 1.0);
}
