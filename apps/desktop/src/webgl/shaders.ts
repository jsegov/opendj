import overlayFrag from "../shaders/overlay.frag?raw";
import overlayVert from "../shaders/overlay.vert?raw";
import waveformDetailFrag from "../shaders/waveform_detail.frag?raw";
import waveformDetailVert from "../shaders/waveform_detail.vert?raw";
import waveformOverviewFrag from "../shaders/waveform_overview.frag?raw";
import waveformOverviewVert from "../shaders/waveform_overview.vert?raw";

export const SHADER_SOURCES = {
  detail: {
    vert: waveformDetailVert,
    frag: waveformDetailFrag,
  },
  overview: {
    vert: waveformOverviewVert,
    frag: waveformOverviewFrag,
  },
  overlay: {
    vert: overlayVert,
    frag: overlayFrag,
  },
} as const;

function compileShader(
  gl: WebGL2RenderingContext,
  type: number,
  source: string,
  label: string,
): WebGLShader {
  const shader = gl.createShader(type);
  if (shader === null) {
    throw new Error(`Failed to allocate WebGL2 shader (${label})`);
  }
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (gl.getShaderParameter(shader, gl.COMPILE_STATUS) !== true) {
    const info = gl.getShaderInfoLog(shader) ?? "unknown error";
    gl.deleteShader(shader);
    throw new Error(`WebGL2 shader compile failed (${label}): ${info}`);
  }
  return shader;
}

export function createShaderProgram(
  gl: WebGL2RenderingContext,
  vertSource: string,
  fragSource: string,
  label: string,
): WebGLProgram {
  const vert = compileShader(gl, gl.VERTEX_SHADER, vertSource, `${label}.vert`);
  const frag = compileShader(gl, gl.FRAGMENT_SHADER, fragSource, `${label}.frag`);
  const program = gl.createProgram();
  gl.attachShader(program, vert);
  gl.attachShader(program, frag);
  gl.linkProgram(program);

  gl.deleteShader(vert);
  gl.deleteShader(frag);

  if (gl.getProgramParameter(program, gl.LINK_STATUS) !== true) {
    const info = gl.getProgramInfoLog(program) ?? "unknown error";
    gl.deleteProgram(program);
    throw new Error(`WebGL2 program link failed (${label}): ${info}`);
  }
  return program;
}
