#version 300 es

precision highp float;
precision highp usampler2D;

in vec2 v_uv;
out vec4 frag_color;

// 1-row integer overview texture (width = u_total_cols, height = 1):
// - mode 0 (3-Band PWV6): RGBA8UI with R=Low, G=Mid, B=High (0..127), 1200 columns
// - mode 1 (RGB PWV4):    RGBA8UI with R=peak (0..127), G=Low, B=Mid, A=High, 1200 columns
// - mode 2 (Blue PWAV):   R8UI / RGBA8UI with R=(whiteness<<5 | height), 400 columns
uniform usampler2D u_overview_tex;

uniform int u_mode;
uniform int u_total_cols;
uniform float u_progress;          // Playhead normalized position in [0, 1].
uniform float u_viewport_width;
uniform float u_viewport_height;
uniform vec3 u_pwvc;               // 3-band gain percentages [Low, Mid, High].
uniform float u_loop_start_norm;   // Active loop start in [0, 1].
uniform float u_loop_end_norm;     // Active loop end in [0, 1].
uniform float u_loop_active;

const vec3 COLOR_BG = vec3(0.043, 0.055, 0.075);
const vec3 COLOR_LOW = vec3(0.000, 0.333333, 0.882353);   // #0055E1
const vec3 COLOR_MID = vec3(1.000, 0.650980, 0.000000);   // #FFA600
const vec3 COLOR_HIGH = vec3(1.000, 1.000000, 1.000000);  // #FFFFFF
const vec3 COLOR_PLAYHEAD = vec3(1.000, 0.231, 0.188);    // #FF3B30
const vec3 COLOR_LOOP = vec3(1.000, 0.651, 0.000);

void main() {
    vec3 color = COLOR_BG;
    int col_count = max(u_total_cols, 1);
    int col_idx = clamp(int(floor(v_uv.x * float(col_count))), 0, col_count - 1);
    float aa = 1.5 / max(u_viewport_height, 1.0);
    float y_pos = v_uv.y;

    // Loop region highlight strip.
    if (u_loop_active > 0.5 && v_uv.x >= u_loop_start_norm && v_uv.x <= u_loop_end_norm) {
        color = mix(color, COLOR_LOOP, 0.18);
    }

    if (u_total_cols > 0) {
        uvec4 raw = texelFetch(u_overview_tex, ivec2(col_idx, 0), 0);

        if (u_mode == 0) {
            vec3 gains = max(u_pwvc, vec3(1.0)) * 0.01;
            float low_h = clamp((float(raw.r) / 127.0) * gains.x, 0.0, 1.0);
            float mid_h = clamp((float(raw.g) / 127.0) * gains.y, 0.0, 1.0);
            float high_h = clamp((float(raw.b) / 127.0) * gains.z, 0.0, 1.0);

            float low_m = 1.0 - smoothstep(max(low_h - aa, 0.0), low_h + aa, y_pos);
            float mid_m = 1.0 - smoothstep(max(mid_h - aa, 0.0), mid_h + aa, y_pos);
            float high_m = 1.0 - smoothstep(max(high_h - aa, 0.0), high_h + aa, y_pos);

            color = mix(color, COLOR_LOW, low_m * step(0.004, low_h));
            color = mix(color, COLOR_MID, mid_m * step(0.004, mid_h) * 0.92);
            color = mix(color, COLOR_HIGH, high_m * step(0.004, high_h) * 0.96);
        } else if (u_mode == 1) {
            float peak_h = clamp(float(raw.r) / 127.0, 0.0, 1.0);
            float r = clamp(float(raw.g) / 127.0, 0.0, 1.0);
            float g = clamp(float(raw.b) / 127.0, 0.0, 1.0);
            float b = clamp(float(raw.a) / 127.0, 0.0, 1.0);
            vec3 rgb = max(vec3(r, g, b), vec3(0.08));
            float m = 1.0 - smoothstep(max(peak_h - aa, 0.0), peak_h + aa, y_pos);
            color = mix(color, rgb, m * step(0.004, peak_h));
        } else {
            uint byte_val = raw.r;
            float whiteness = float((byte_val >> 5u) & 7u) / 7.0;
            float h = float(byte_val & 31u) / 31.0;
            float m = 1.0 - smoothstep(max(h - aa, 0.0), h + aa, y_pos);
            vec3 blue_col = mix(COLOR_LOW, COLOR_HIGH, whiteness * 0.85);
            color = mix(color, blue_col, m * step(0.004, h));
        }
    }

    // Dim played portion to the left of the needle.
    if (v_uv.x < u_progress) {
        color *= 0.65;
    }

    // Crisp 2px playhead needle.
    float needle_half = 1.0 / max(u_viewport_width, 1.0);
    if (abs(v_uv.x - u_progress) <= needle_half) {
        color = COLOR_PLAYHEAD;
    }

    frag_color = vec4(color, 1.0);
}
