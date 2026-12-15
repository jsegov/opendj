#version 300 es

precision highp float;

// Batched 2D overlay geometry for beatgrid bars (red downbeat / silver ticks), cue flags,
// active loop brackets, and the center playhead cursor.
layout(location = 0) in vec2 a_position; // Normalized viewport coordinates in [0, 1] x [0, 1].
layout(location = 1) in vec4 a_color;    // Per-vertex RGBA color.

out vec4 v_color;

void main() {
    v_color = a_color;
    vec2 ndc = a_position * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
