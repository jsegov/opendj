import type { CueRecordDto, TrackPhraseDto } from "../bindings";
import type { ParsedWaveformFrame } from "../ipc/binary";
import {
  DEFAULT_HOT_CUE_COLORS,
  PHRASE_VISUAL_META,
  PIONEER_ACTIVE_LOOP_HEX,
  type WaveformMode,
  hexToCueColor,
} from "../utils/music";
import { packOverviewTextureData } from "./math";
import { FLOATS_PER_VERT, pushQuad } from "./overlayGeometry";
import { SHADER_SOURCES, createShaderProgram } from "./shaders";

interface OverviewRenderState {
  readonly progress: number;
  readonly durationMs: number;
  readonly mode: WaveformMode;
  readonly loopActive: boolean;
  readonly loopInMs: number | null;
  readonly loopOutMs: number | null;
  readonly cues: readonly CueRecordDto[];
  readonly phrases?: readonly TrackPhraseDto[];
  readonly showPhrases?: boolean;
}

interface OverviewUniforms {
  readonly overviewTex: WebGLUniformLocation | null;
  readonly mode: WebGLUniformLocation | null;
  readonly totalCols: WebGLUniformLocation | null;
  readonly progress: WebGLUniformLocation | null;
  readonly viewportWidth: WebGLUniformLocation | null;
  readonly viewportHeight: WebGLUniformLocation | null;
  readonly pwvc: WebGLUniformLocation | null;
  readonly loopStartNorm: WebGLUniformLocation | null;
  readonly loopEndNorm: WebGLUniformLocation | null;
  readonly loopActive: WebGLUniformLocation | null;
}

const MAX_OVERVIEW_VERTS = 2048;

export class OverviewRenderer {
  readonly backend: "webgl2" | "canvas2d";

  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext | null;
  private readonly ctx2d: CanvasRenderingContext2D | null;

  private overviewProgram: WebGLProgram | null = null;
  private overlayProgram: WebGLProgram | null = null;
  private uniforms: OverviewUniforms | null = null;
  private overviewTex: WebGLTexture | null = null;
  private emptyVao: WebGLVertexArrayObject | null = null;
  private overlayVao: WebGLVertexArrayObject | null = null;
  private overlayVbo: WebGLBuffer | null = null;
  private readonly overlayScratch = new Float32Array(MAX_OVERVIEW_VERTS * FLOATS_PER_VERT);

  private currentFrame: ParsedWaveformFrame | null = null;
  private uploadedMode: WaveformMode | null = null;
  private uploadedModeInt = 0;
  private uploadedTotalCols = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    let gl: WebGL2RenderingContext | null = null;
    try {
      gl = canvas.getContext("webgl2", {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        powerPreference: "high-performance",
        preserveDrawingBuffer: false,
      });
    } catch {
      gl = null;
    }

    if (gl !== null) {
      this.gl = gl;
      this.ctx2d = null;
      this.backend = "webgl2";
      this.canvas.dataset.renderer = "webgl2";
      this.initWebGl(gl);
    } else {
      this.gl = null;
      this.ctx2d = canvas.getContext("2d");
      this.backend = "canvas2d";
      this.canvas.dataset.renderer = "canvas2d";
    }
  }

  private initWebGl(gl: WebGL2RenderingContext): void {
    this.overviewProgram = createShaderProgram(
      gl,
      SHADER_SOURCES.overview.vert,
      SHADER_SOURCES.overview.frag,
      "waveform_overview",
    );
    this.overlayProgram = createShaderProgram(
      gl,
      SHADER_SOURCES.overlay.vert,
      SHADER_SOURCES.overlay.frag,
      "overview_overlay",
    );

    this.uniforms = {
      overviewTex: gl.getUniformLocation(this.overviewProgram, "u_overview_tex"),
      mode: gl.getUniformLocation(this.overviewProgram, "u_mode"),
      totalCols: gl.getUniformLocation(this.overviewProgram, "u_total_cols"),
      progress: gl.getUniformLocation(this.overviewProgram, "u_progress"),
      viewportWidth: gl.getUniformLocation(this.overviewProgram, "u_viewport_width"),
      viewportHeight: gl.getUniformLocation(this.overviewProgram, "u_viewport_height"),
      pwvc: gl.getUniformLocation(this.overviewProgram, "u_pwvc"),
      loopStartNorm: gl.getUniformLocation(this.overviewProgram, "u_loop_start_norm"),
      loopEndNorm: gl.getUniformLocation(this.overviewProgram, "u_loop_end_norm"),
      loopActive: gl.getUniformLocation(this.overviewProgram, "u_loop_active"),
    };

    this.overviewTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.overviewTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8UI,
      1,
      1,
      0,
      gl.RGBA_INTEGER,
      gl.UNSIGNED_BYTE,
      new Uint8Array(4),
    );

    this.emptyVao = gl.createVertexArray();
    this.overlayVao = gl.createVertexArray();
    this.overlayVbo = gl.createBuffer();
    gl.bindVertexArray(this.overlayVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.overlayVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.overlayScratch.byteLength, gl.DYNAMIC_DRAW);
    const stride = FLOATS_PER_VERT * 4;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 8);
    gl.bindVertexArray(null);
  }

  setWaveform(frame: ParsedWaveformFrame | null, mode: WaveformMode): void {
    const changed = frame !== this.currentFrame || mode !== this.uploadedMode;
    this.currentFrame = frame;
    if (!changed) {
      return;
    }
    this.uploadedMode = mode;

    if (this.gl === null || this.overviewTex === null) {
      return;
    }
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.overviewTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    if (frame === null) {
      this.uploadedModeInt = 0;
      this.uploadedTotalCols = 0;
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA8UI,
        1,
        1,
        0,
        gl.RGBA_INTEGER,
        gl.UNSIGNED_BYTE,
        new Uint8Array(4),
      );
      return;
    }

    const packed = packOverviewTextureData(frame, mode);
    this.uploadedModeInt = packed.modeInt;
    this.uploadedTotalCols = packed.totalCols;

    const internalFormat = packed.channels === 4 ? gl.RGBA8UI : gl.R8UI;
    const format = packed.channels === 4 ? gl.RGBA_INTEGER : gl.RED_INTEGER;
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      internalFormat,
      packed.texWidth,
      1,
      0,
      format,
      gl.UNSIGNED_BYTE,
      packed.data,
    );
  }

  resize(cssWidth: number, cssHeight: number, dpr: number): void {
    const safeDpr = Math.max(1, Math.min(3, dpr));
    const width = Math.max(1, Math.round(cssWidth * safeDpr));
    const height = Math.max(1, Math.round(cssHeight * safeDpr));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
  }

  render(state: OverviewRenderState): void {
    if (this.currentFrame !== null && this.uploadedMode !== state.mode) {
      this.setWaveform(this.currentFrame, state.mode);
    }
    if (this.gl !== null) {
      this.renderWebGl(this.gl, state);
    } else if (this.ctx2d !== null) {
      this.renderCanvas2d(this.ctx2d, state);
    }
  }

  private renderWebGl(gl: WebGL2RenderingContext, state: OverviewRenderState): void {
    if (
      this.overviewProgram === null ||
      this.overlayProgram === null ||
      this.uniforms === null ||
      this.overviewTex === null
    ) {
      return;
    }

    const width = Math.max(1, this.canvas.width);
    const height = Math.max(1, this.canvas.height);
    gl.viewport(0, 0, width, height);

    const dur = Math.max(1, state.durationMs);
    const loopStartNorm =
      state.loopActive && state.loopInMs !== null
        ? Math.max(0, Math.min(1, state.loopInMs / dur))
        : 0;
    const loopEndNorm =
      state.loopActive && state.loopOutMs !== null
        ? Math.max(0, Math.min(1, state.loopOutMs / dur))
        : 0;

    gl.disable(gl.BLEND);
    gl.useProgram(this.overviewProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.overviewTex);
    gl.uniform1i(this.uniforms.overviewTex, 0);
    gl.uniform1i(this.uniforms.mode, this.uploadedModeInt);
    gl.uniform1i(this.uniforms.totalCols, this.uploadedTotalCols);
    gl.uniform1f(this.uniforms.progress, Math.max(0, Math.min(1, state.progress)));
    gl.uniform1f(this.uniforms.viewportWidth, width);
    gl.uniform1f(this.uniforms.viewportHeight, height);
    const pwvc = this.currentFrame?.pwvc ?? [100, 100, 100];
    gl.uniform3f(this.uniforms.pwvc, pwvc[0], pwvc[1], pwvc[2]);
    gl.uniform1f(this.uniforms.loopStartNorm, loopStartNorm);
    gl.uniform1f(this.uniforms.loopEndNorm, loopEndNorm);
    gl.uniform1f(this.uniforms.loopActive, state.loopActive ? 1.0 : 0.0);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    // Pass 2: 3 px top phrase ribbon + Cue markers on overview bar
    if (state.durationMs > 0 && this.overlayVao !== null && this.overlayVbo !== null) {
      let offset = 0;
      const pxW = 1 / width;
      const pxH = 1 / height;

      if (state.showPhrases !== false && state.phrases !== undefined) {
        for (const phrase of state.phrases) {
          const x0 = Math.max(0, Math.min(1, phrase.start_ms / state.durationMs));
          const x1 = Math.max(0, Math.min(1, phrase.end_ms / state.durationMs));
          if (x1 <= x0) continue;
          const [r, g, b] = PHRASE_VISUAL_META[phrase.label].rgb;
          offset = pushQuad(this.overlayScratch, offset, x0, 1 - 3 * pxH, x1, 1, r, g, b, 0.88);
        }
      }

      for (const cue of state.cues) {
        const x = Math.max(0, Math.min(1, cue.in_time_ms / state.durationMs));
        const col = cue.is_active_loop
          ? hexToCueColor(PIONEER_ACTIVE_LOOP_HEX)
          : (cue.color ??
            hexToCueColor(
              cue.slot.kind === "hot"
                ? (DEFAULT_HOT_CUE_COLORS[cue.slot.index % DEFAULT_HOT_CUE_COLORS.length] ??
                    "#28e214")
                : "#ff127b",
            ));
        const r = col.r / 255;
        const g = col.g / 255;
        const b = col.b / 255;
        offset = pushQuad(this.overlayScratch, offset, x - pxW, 0, x + pxW, 1, r, g, b, 0.9);
      }

      if (offset > 0) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(this.overlayProgram);
        gl.bindVertexArray(this.overlayVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.overlayVbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.overlayScratch.subarray(0, offset));
        gl.drawArrays(gl.TRIANGLES, 0, offset / FLOATS_PER_VERT);
      }
    }

    gl.bindVertexArray(null);
  }

  private renderCanvas2d(ctx: CanvasRenderingContext2D, state: OverviewRenderState): void {
    const width = Math.max(1, this.canvas.width);
    const height = Math.max(1, this.canvas.height);
    ctx.fillStyle = "#0b0e13";
    ctx.fillRect(0, 0, width, height);

    const frame = this.currentFrame;
    if (frame !== null && frame.overview3BandColumns > 0) {
      const cols = frame.overview3BandColumns;
      for (let px = 0; px < width; px += 2) {
        const col = Math.min(cols - 1, Math.floor((px / width) * cols));
        const low = (frame.pwv6[col * 3] ?? 0) / 127;
        const mid = (frame.pwv6[col * 3 + 1] ?? 0) / 127;
        ctx.fillStyle = "#0055E1";
        ctx.fillRect(px, height - low * height, 2, low * height);
        ctx.fillStyle = "#FFA600";
        ctx.fillRect(px, height - mid * height, 2, mid * height);
      }
    }

    if (state.showPhrases !== false && state.phrases !== undefined && state.durationMs > 0) {
      for (const phrase of state.phrases) {
        const x0 = Math.max(0, Math.min(1, phrase.start_ms / state.durationMs)) * width;
        const x1 = Math.max(0, Math.min(1, phrase.end_ms / state.durationMs)) * width;
        if (x1 <= x0) continue;
        ctx.fillStyle = PHRASE_VISUAL_META[phrase.label].hex;
        ctx.fillRect(x0, 0, x1 - x0, 3);
      }
    }

    const needleX = Math.round(Math.max(0, Math.min(1, state.progress)) * width);
    ctx.fillStyle = "#ff3b30";
    ctx.fillRect(needleX - 1, 0, 2, height);
  }

  dispose(): void {
    const gl = this.gl;
    if (gl === null) {
      return;
    }
    if (this.overviewTex !== null) gl.deleteTexture(this.overviewTex);
    if (this.emptyVao !== null) gl.deleteVertexArray(this.emptyVao);
    if (this.overlayVao !== null) gl.deleteVertexArray(this.overlayVao);
    if (this.overlayVbo !== null) gl.deleteBuffer(this.overlayVbo);
    if (this.overviewProgram !== null) gl.deleteProgram(this.overviewProgram);
    if (this.overlayProgram !== null) gl.deleteProgram(this.overlayProgram);
    this.overviewTex = null;
    this.emptyVao = null;
    this.overlayVao = null;
    this.overlayVbo = null;
    this.overviewProgram = null;
    this.overlayProgram = null;
  }
}
