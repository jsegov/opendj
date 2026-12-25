import type {
  AutomationCurveSegmentDto,
  BeatGridDto,
  CueRecordDto,
  TrackPhraseDto,
  VocalSpanDto,
} from "../bindings";
import type { ParsedWaveformFrame } from "../ipc/binary";
import {
  DEFAULT_HOT_CUE_COLORS,
  MEMORY_LOOP_HEX,
  PHRASE_VISUAL_META,
  PIONEER_ACTIVE_LOOP_HEX,
  type WaveformMode,
  hexToCueColor,
} from "../utils/music";
import {
  DEFAULT_BASE_VISIBLE_COLS,
  DEFAULT_PLAYHEAD_X,
  computeVisibleColumns,
  lowerBoundBeatIndex,
  msToColumn,
  packDetailTextureData,
  samplePosToColumn,
} from "./math";
import {
  AUTOMATION_PARAM_STYLES,
  FLOATS_PER_VERT,
  MAX_OVERLAY_VERTS,
  pushAutomationCurveSegment,
  pushQuad,
  sampleCurveSegmentPoints,
} from "./overlayGeometry";
import { SHADER_SOURCES, createShaderProgram } from "./shaders";

interface DetailRenderState {
  readonly samplePos: number;
  readonly sampleRateHz: number;
  readonly effectiveBpm: number;
  readonly originalBpm: number;
  readonly zoomScaleIdx: number;
  readonly mode: WaveformMode;
  readonly playheadX?: number;
  readonly loopActive: boolean;
  readonly loopInMs: number | null;
  readonly loopOutMs: number | null;
  readonly beatGrid: BeatGridDto | null;
  readonly cues: readonly CueRecordDto[];
  readonly phrases?: readonly TrackPhraseDto[];
  readonly vocalSpans?: readonly VocalSpanDto[];
  readonly curves?: readonly AutomationCurveSegmentDto[];
  readonly showPhrases?: boolean;
  readonly showVocals?: boolean;
  readonly showCurves?: boolean;
  readonly nowMs?: number;
}

interface DetailUniforms {
  readonly waveTex: WebGLUniformLocation | null;
  readonly mode: WebGLUniformLocation | null;
  readonly texWidth: WebGLUniformLocation | null;
  readonly totalCols: WebGLUniformLocation | null;
  readonly playheadCol: WebGLUniformLocation | null;
  readonly playheadX: WebGLUniformLocation | null;
  readonly visibleCols: WebGLUniformLocation | null;
  readonly viewportHeight: WebGLUniformLocation | null;
  readonly pwvc: WebGLUniformLocation | null;
  readonly loopStartCol: WebGLUniformLocation | null;
  readonly loopEndCol: WebGLUniformLocation | null;
  readonly loopActive: WebGLUniformLocation | null;
}

const VOCAL_VIOLET_RGB: readonly [number, number, number] = [0xa8 / 255, 0x55 / 255, 0xf7 / 255];

function resolveCueRgb(cue: CueRecordDto): readonly [number, number, number] {
  if (cue.is_active_loop) {
    const red = hexToCueColor(PIONEER_ACTIVE_LOOP_HEX);
    return [red.r / 255, red.g / 255, red.b / 255];
  }
  if (cue.color !== null) {
    return [cue.color.r / 255, cue.color.g / 255, cue.color.b / 255];
  }
  const fallbackHex =
    cue.slot.kind === "hot"
      ? (DEFAULT_HOT_CUE_COLORS[cue.slot.index % DEFAULT_HOT_CUE_COLORS.length] ?? "#28e214")
      : cue.out_time_ms !== null
        ? MEMORY_LOOP_HEX
        : "#ff127b";
  const parsed = hexToCueColor(fallbackHex);
  return [parsed.r / 255, parsed.g / 255, parsed.b / 255];
}

export class WaveformRenderer {
  readonly backend: "webgl2" | "canvas2d";

  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext | null;
  private readonly ctx2d: CanvasRenderingContext2D | null;

  private waveProgram: WebGLProgram | null = null;
  private overlayProgram: WebGLProgram | null = null;
  private uniforms: DetailUniforms | null = null;
  private waveTex: WebGLTexture | null = null;
  private emptyVao: WebGLVertexArrayObject | null = null;
  private overlayVao: WebGLVertexArrayObject | null = null;
  private overlayVbo: WebGLBuffer | null = null;
  private readonly overlayScratch = new Float32Array(MAX_OVERLAY_VERTS * FLOATS_PER_VERT);

  private currentFrame: ParsedWaveformFrame | null = null;
  private uploadedMode: WaveformMode | null = null;
  private uploadedModeInt = 0;
  private uploadedTexWidth = 1;
  private uploadedTotalCols = 0;
  private maxTextureSize = 4096;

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
    const rawMaxSize: unknown = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if (typeof rawMaxSize === "number" && rawMaxSize >= 256) {
      this.maxTextureSize = Math.min(4096, rawMaxSize);
    }

    this.waveProgram = createShaderProgram(
      gl,
      SHADER_SOURCES.detail.vert,
      SHADER_SOURCES.detail.frag,
      "waveform_detail",
    );
    this.overlayProgram = createShaderProgram(
      gl,
      SHADER_SOURCES.overlay.vert,
      SHADER_SOURCES.overlay.frag,
      "overlay",
    );

    this.uniforms = {
      waveTex: gl.getUniformLocation(this.waveProgram, "u_wave_tex"),
      mode: gl.getUniformLocation(this.waveProgram, "u_mode"),
      texWidth: gl.getUniformLocation(this.waveProgram, "u_tex_width"),
      totalCols: gl.getUniformLocation(this.waveProgram, "u_total_cols"),
      playheadCol: gl.getUniformLocation(this.waveProgram, "u_playhead_col"),
      playheadX: gl.getUniformLocation(this.waveProgram, "u_playhead_x"),
      visibleCols: gl.getUniformLocation(this.waveProgram, "u_visible_cols"),
      viewportHeight: gl.getUniformLocation(this.waveProgram, "u_viewport_height"),
      pwvc: gl.getUniformLocation(this.waveProgram, "u_pwvc"),
      loopStartCol: gl.getUniformLocation(this.waveProgram, "u_loop_start_col"),
      loopEndCol: gl.getUniformLocation(this.waveProgram, "u_loop_end_col"),
      loopActive: gl.getUniformLocation(this.waveProgram, "u_loop_active"),
    };

    this.waveTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.waveTex);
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

    if (this.gl === null || this.waveTex === null) {
      return;
    }
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.waveTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    if (frame === null || frame.detailedColumns === 0) {
      this.uploadedModeInt = 0;
      this.uploadedTexWidth = 1;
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

    const packed = packDetailTextureData(frame, mode, this.maxTextureSize);
    this.uploadedModeInt = packed.modeInt;
    this.uploadedTexWidth = packed.texWidth;
    this.uploadedTotalCols = packed.totalCols;

    const internalFormat =
      packed.channels === 4 ? gl.RGBA8UI : packed.channels === 2 ? gl.RG8UI : gl.R8UI;
    const format =
      packed.channels === 4
        ? gl.RGBA_INTEGER
        : packed.channels === 2
          ? gl.RG_INTEGER
          : gl.RED_INTEGER;

    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      internalFormat,
      packed.texWidth,
      packed.texHeight,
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

  render(state: DetailRenderState): void {
    if (this.currentFrame !== null && this.uploadedMode !== state.mode) {
      this.setWaveform(this.currentFrame, state.mode);
    }
    if (this.gl !== null) {
      this.renderWebGl(this.gl, state);
    } else if (this.ctx2d !== null) {
      this.renderCanvas2d(this.ctx2d, state);
    }
  }

  private renderWebGl(gl: WebGL2RenderingContext, state: DetailRenderState): void {
    if (
      this.waveProgram === null ||
      this.overlayProgram === null ||
      this.uniforms === null ||
      this.waveTex === null
    ) {
      return;
    }

    const width = Math.max(1, this.canvas.width);
    const height = Math.max(1, this.canvas.height);
    gl.viewport(0, 0, width, height);

    const frame = this.currentFrame;
    const detailedFps = frame?.detailedFps ?? 150;
    const playheadX = state.playheadX ?? DEFAULT_PLAYHEAD_X;
    const playheadCol = samplePosToColumn(state.samplePos, state.sampleRateHz, detailedFps);
    const visibleCols = computeVisibleColumns(
      DEFAULT_BASE_VISIBLE_COLS,
      state.zoomScaleIdx,
      state.effectiveBpm,
      state.originalBpm,
    );

    const loopStartCol =
      state.loopActive && state.loopInMs !== null ? msToColumn(state.loopInMs, 0, detailedFps) : 0;
    const loopEndCol =
      state.loopActive && state.loopOutMs !== null
        ? msToColumn(state.loopOutMs, 0, detailedFps)
        : 0;

    // Pass 1: Scrolling WebGL2 Waveform
    gl.disable(gl.BLEND);
    gl.useProgram(this.waveProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.waveTex);
    gl.uniform1i(this.uniforms.waveTex, 0);
    gl.uniform1i(this.uniforms.mode, this.uploadedModeInt);
    gl.uniform1i(this.uniforms.texWidth, this.uploadedTexWidth);
    gl.uniform1i(this.uniforms.totalCols, this.uploadedTotalCols);
    gl.uniform1f(this.uniforms.playheadCol, playheadCol);
    gl.uniform1f(this.uniforms.playheadX, playheadX);
    gl.uniform1f(this.uniforms.visibleCols, visibleCols);
    gl.uniform1f(this.uniforms.viewportHeight, height);
    const pwvc = frame?.pwvc ?? [100, 100, 100];
    gl.uniform3f(this.uniforms.pwvc, pwvc[0], pwvc[1], pwvc[2]);
    gl.uniform1f(this.uniforms.loopStartCol, loopStartCol);
    gl.uniform1f(this.uniforms.loopEndCol, loopEndCol);
    gl.uniform1f(this.uniforms.loopActive, state.loopActive ? 1.0 : 0.0);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    // Pass 2: Batched Overlays (Phrases, PVDI Vocals, Loop/Beatgrid/Cues, Curves, Playhead)
    const floatCount = this.buildOverlayGeometry(
      state,
      width,
      height,
      detailedFps,
      playheadCol,
      playheadX,
      visibleCols,
    );

    if (floatCount > 0 && this.overlayVao !== null && this.overlayVbo !== null) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.overlayProgram);
      gl.bindVertexArray(this.overlayVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.overlayVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.overlayScratch.subarray(0, floatCount));
      gl.drawArrays(gl.TRIANGLES, 0, floatCount / FLOATS_PER_VERT);
    }

    gl.bindVertexArray(null);
  }

  private buildOverlayGeometry(
    state: DetailRenderState,
    width: number,
    height: number,
    detailedFps: number,
    playheadCol: number,
    playheadX: number,
    visibleCols: number,
  ): number {
    const buf = this.overlayScratch;
    let offset = 0;
    const pxW = 1 / width;
    const pxH = 1 / height;

    const colToNormX = (col: number): number => playheadX + (col - playheadCol) / visibleCols;
    const minVisibleCol = playheadCol - playheadX * visibleCols - 4;
    const maxVisibleCol = playheadCol + (1 - playheadX) * visibleCols + 4;

    // 1. Phrase Tint Bands (top & bottom 10%, alpha 0.14)
    if (state.showPhrases !== false && state.phrases !== undefined && state.phrases.length > 0) {
      for (const phrase of state.phrases) {
        const x0 = colToNormX(msToColumn(phrase.start_ms, 0, detailedFps));
        const x1 = colToNormX(msToColumn(phrase.end_ms, 0, detailedFps));
        const clamped0 = Math.max(0, x0);
        const clamped1 = Math.min(1, x1);
        if (clamped1 <= clamped0) {
          continue;
        }
        const [r, g, b] = PHRASE_VISUAL_META[phrase.label].rgb;
        offset = pushQuad(buf, offset, clamped0, 0.9, clamped1, 1.0, r, g, b, 0.14);
        offset = pushQuad(buf, offset, clamped0, 0.0, clamped1, 0.1, r, g, b, 0.14);
        // Subtle 2px top accent bar
        offset = pushQuad(buf, offset, clamped0, 1 - 2 * pxH, clamped1, 1.0, r, g, b, 0.65);
      }
    }

    // 2. PVDI Vocal Presence Ribbon (bottom 4px violet + 1px lead border)
    if (
      state.showVocals !== false &&
      state.vocalSpans !== undefined &&
      state.vocalSpans.length > 0
    ) {
      const [vr, vg, vb] = VOCAL_VIOLET_RGB;
      for (const span of state.vocalSpans) {
        const x0 = colToNormX(msToColumn(span.start_ms, 0, detailedFps));
        const x1 = colToNormX(msToColumn(span.end_ms, 0, detailedFps));
        const clamped0 = Math.max(0, x0);
        const clamped1 = Math.min(1, x1);
        if (clamped1 <= clamped0) {
          continue;
        }
        const alpha = Math.min(0.9, 0.25 + 0.15 * span.peak_level);
        offset = pushQuad(buf, offset, clamped0, 0, clamped1, 4 * pxH, vr, vg, vb, alpha);
        if (span.vocal_class === "lead") {
          offset = pushQuad(buf, offset, clamped0, 4 * pxH, clamped1, 5 * pxH, vr, vg, vb, 0.85);
        }
      }
    }

    // 3. Live active loop boundary brackets
    if (state.loopActive && state.loopInMs !== null && state.loopOutMs !== null) {
      const inX = colToNormX(msToColumn(state.loopInMs, 0, detailedFps));
      const outX = colToNormX(msToColumn(state.loopOutMs, 0, detailedFps));
      if (inX >= -0.02 && inX <= 1.02) {
        offset = pushQuad(buf, offset, inX - pxW, 0, inX + pxW, 1, 1.0, 0.651, 0.0, 0.95);
      }
      if (outX >= -0.02 && outX <= 1.02) {
        offset = pushQuad(buf, offset, outX - pxW, 0, outX + pxW, 1, 1.0, 0.651, 0.0, 0.95);
      }
      const clampedStart = Math.max(0, inX);
      const clampedEnd = Math.min(1, outX);
      if (clampedEnd > clampedStart) {
        offset = pushQuad(
          buf,
          offset,
          clampedStart,
          1 - 4 * pxH,
          clampedEnd,
          1,
          1.0,
          0.651,
          0.0,
          0.9,
        );
      }
    }

    // 4. Beatgrid ticks & red downbeat (Beat 1) bar markers
    if (state.beatGrid !== null && state.beatGrid.entries.length > 0) {
      const minMs = Math.max(0, (minVisibleCol / detailedFps) * 1000);
      const maxMs = (maxVisibleCol / detailedFps) * 1000;
      const startIdx = lowerBoundBeatIndex(state.beatGrid.entries, minMs);

      for (let i = startIdx; i < state.beatGrid.entries.length; i += 1) {
        const beat = state.beatGrid.entries[i];
        if (beat === undefined) {
          break;
        }
        const beatMs = beat.time_ms + beat.time_us / 1000;
        if (beatMs > maxMs) {
          break;
        }
        const col = msToColumn(beat.time_ms, beat.time_us, detailedFps);
        const x = colToNormX(col);
        if (x < -0.01 || x > 1.01) {
          continue;
        }
        if (beat.beat_num === 1) {
          offset = pushQuad(buf, offset, x - pxW, 0, x + pxW, 1, 1.0, 0.231, 0.188, 0.88);
          offset = pushQuad(
            buf,
            offset,
            x - 3 * pxW,
            1 - 6 * pxH,
            x + 3 * pxW,
            1,
            1.0,
            0.231,
            0.188,
            1.0,
          );
        } else {
          offset = pushQuad(buf, offset, x - 0.5 * pxW, 0, x + 0.5 * pxW, 1, 0.86, 0.9, 0.96, 0.28);
          offset = pushQuad(buf, offset, x - pxW, 1 - 4 * pxH, x + pxW, 1, 0.86, 0.9, 0.96, 0.55);
        }
      }
    }

    // 5. Persisted Hot Cues, Memory Cues & Pioneer-Red Active Loops
    for (const cue of state.cues) {
      const [r, g, b] = resolveCueRgb(cue);
      const inCol = msToColumn(cue.in_time_ms, cue.in_time_us, detailedFps);
      const inX = colToNormX(inCol);

      if (cue.out_time_ms !== null) {
        const outCol = msToColumn(cue.out_time_ms, cue.out_time_us, detailedFps);
        const outX = colToNormX(outCol);
        const segStart = Math.max(0, inX);
        const segEnd = Math.min(1, outX);
        if (segEnd > segStart) {
          offset = pushQuad(
            buf,
            offset,
            segStart,
            0,
            segEnd,
            1,
            r,
            g,
            b,
            cue.is_active_loop ? 0.18 : 0.09,
          );
          offset = pushQuad(
            buf,
            offset,
            segStart,
            0,
            segEnd,
            (cue.is_active_loop ? 4 : 3) * pxH,
            r,
            g,
            b,
            0.9,
          );
        }
      }

      if (inX >= -0.02 && inX <= 1.02) {
        offset = pushQuad(buf, offset, inX - pxW, 0, inX + pxW, 1, r, g, b, 0.9);
        if (cue.slot.kind === "hot") {
          offset = pushQuad(buf, offset, inX, 1 - 14 * pxH, inX + 12 * pxW, 1, r, g, b, 0.98);
        } else {
          offset = pushQuad(buf, offset, inX - 5 * pxW, 0, inX + 5 * pxW, 10 * pxH, r, g, b, 0.95);
        }
      }
    }

    // 6. Automation Curves, Ghost Curves & Preempted Manual Curves
    if (state.showCurves !== false && state.curves !== undefined && state.curves.length > 0) {
      const nowMs = state.nowMs ?? performance.now();
      for (const seg of state.curves) {
        const startX = colToNormX(msToColumn(seg.start_ms, 0, detailedFps));
        const endX = colToNormX(msToColumn(seg.end_ms, 0, detailedFps));
        offset = pushAutomationCurveSegment(buf, offset, seg, startX, endX, width, height, nowMs);
      }
    }

    // 7. Center playhead cursor needle (drawn last on top)
    offset = pushQuad(
      buf,
      offset,
      playheadX - 1.5 * pxW,
      0,
      playheadX + 1.5 * pxW,
      1,
      1.0,
      0.231,
      0.188,
      1.0,
    );
    offset = pushQuad(
      buf,
      offset,
      playheadX - 5 * pxW,
      1 - 5 * pxH,
      playheadX + 5 * pxW,
      1,
      1.0,
      0.231,
      0.188,
      1.0,
    );
    offset = pushQuad(
      buf,
      offset,
      playheadX - 5 * pxW,
      0,
      playheadX + 5 * pxW,
      5 * pxH,
      1.0,
      0.231,
      0.188,
      1.0,
    );

    return offset;
  }

  private renderCanvas2d(ctx: CanvasRenderingContext2D, state: DetailRenderState): void {
    const width = Math.max(1, this.canvas.width);
    const height = Math.max(1, this.canvas.height);
    const midY = height * 0.5;
    const frame = this.currentFrame;
    const detailedFps = frame?.detailedFps ?? 150;
    const playheadX = state.playheadX ?? DEFAULT_PLAYHEAD_X;
    const playheadCol = samplePosToColumn(state.samplePos, state.sampleRateHz, detailedFps);
    const visibleCols = computeVisibleColumns(
      DEFAULT_BASE_VISIBLE_COLS,
      state.zoomScaleIdx,
      state.effectiveBpm,
      state.originalBpm,
    );
    const colToNormX = (col: number): number => playheadX + (col - playheadCol) / visibleCols;

    ctx.fillStyle = "#0d1117";
    ctx.fillRect(0, 0, width, height);

    // Phrase tint bands
    if (state.showPhrases !== false && state.phrases !== undefined) {
      for (const phrase of state.phrases) {
        const x0 = Math.max(0, colToNormX(msToColumn(phrase.start_ms, 0, detailedFps))) * width;
        const x1 = Math.min(1, colToNormX(msToColumn(phrase.end_ms, 0, detailedFps))) * width;
        if (x1 <= x0) continue;
        ctx.save();
        ctx.fillStyle = PHRASE_VISUAL_META[phrase.label].hex;
        ctx.globalAlpha = 0.14;
        ctx.fillRect(x0, 0, x1 - x0, height * 0.12);
        ctx.fillRect(x0, height * 0.88, x1 - x0, height * 0.12);
        ctx.restore();
      }
    }

    // Center axis
    ctx.fillStyle = "#2e3643";
    ctx.fillRect(0, midY - 0.5, width, 1);

    // Waveform columns fallback
    if (frame !== null && frame.detailedColumns > 0) {
      const pwvc = frame.pwvc;
      const stepPx = Math.max(1, Math.floor(width / 360));
      for (let px = 0; px < width; px += stepPx) {
        const uvX = px / width;
        const col = Math.floor(playheadCol + (uvX - playheadX) * visibleCols);
        if (col < 0 || col >= frame.detailedColumns) {
          continue;
        }
        const dim = uvX < playheadX ? 0.78 : 1.0;
        if (state.mode === "three_band" && frame.pwv7.byteLength >= (col + 1) * 3) {
          const low = Math.min(1, ((frame.pwv7[col * 3] ?? 0) / 127) * (pwvc[0] / 100));
          const mid = Math.min(1, ((frame.pwv7[col * 3 + 1] ?? 0) / 127) * (pwvc[1] / 100));
          const high = Math.min(1, ((frame.pwv7[col * 3 + 2] ?? 0) / 127) * (pwvc[2] / 100));
          ctx.globalAlpha = dim;
          ctx.fillStyle = "#0055E1";
          ctx.fillRect(px, midY - low * midY, stepPx, low * height);
          ctx.fillStyle = "#FFA600";
          ctx.fillRect(px, midY - mid * midY, stepPx, mid * height);
          ctx.fillStyle = "#FFFFFF";
          ctx.fillRect(px, midY - high * midY, stepPx, high * height);
        } else if (state.mode === "rgb" && frame.pwv5.byteLength >= (col + 1) * 2) {
          const word = (frame.pwv5[col * 2] ?? 0) | ((frame.pwv5[col * 2 + 1] ?? 0) << 8);
          const r = Math.round((((word >>> 13) & 7) / 7) * 255);
          const g = Math.round((((word >>> 10) & 7) / 7) * 255);
          const b = Math.round((((word >>> 7) & 7) / 7) * 255);
          const h = ((word >>> 2) & 31) / 31;
          ctx.globalAlpha = dim;
          ctx.fillStyle = `rgb(${String(r)}, ${String(g)}, ${String(b)})`;
          ctx.fillRect(px, midY - h * midY, stepPx, h * height);
        } else if (frame.pwv3.byteLength > col) {
          const byteVal = frame.pwv3[col] ?? 0;
          const h = (byteVal & 31) / 31;
          ctx.globalAlpha = dim;
          ctx.fillStyle = "#2b7fff";
          ctx.fillRect(px, midY - h * midY, stepPx, h * height);
        }
      }
      ctx.globalAlpha = 1;
    }

    // PVDI vocal ribbon fallback
    if (state.showVocals !== false && state.vocalSpans !== undefined) {
      ctx.save();
      ctx.fillStyle = "#a855f7";
      for (const span of state.vocalSpans) {
        const x0 = Math.max(0, colToNormX(msToColumn(span.start_ms, 0, detailedFps))) * width;
        const x1 = Math.min(1, colToNormX(msToColumn(span.end_ms, 0, detailedFps))) * width;
        if (x1 <= x0) continue;
        ctx.globalAlpha = Math.min(0.9, 0.25 + 0.15 * span.peak_level);
        ctx.fillRect(x0, height - 4, x1 - x0, 4);
      }
      ctx.restore();
    }

    // Automation curve polylines fallback
    if (state.showCurves !== false && state.curves !== undefined) {
      for (const seg of state.curves) {
        const startX = colToNormX(msToColumn(seg.start_ms, 0, detailedFps));
        const endX = colToNormX(msToColumn(seg.end_ms, 0, detailedFps));
        if (endX < -0.05 || startX > 1.05) continue;
        const pts = sampleCurveSegmentPoints(seg, startX, endX, width);
        if (pts.length < 2) continue;
        const style = AUTOMATION_PARAM_STYLES[seg.param];
        const isPreempted =
          seg.visual_state === "preempted_manual" || seg.visual_state === "aborted";
        ctx.save();
        ctx.strokeStyle = isPreempted ? "#94a3b8" : style.hex;
        ctx.lineWidth = style.thicknessPx;
        ctx.globalAlpha = isPreempted ? 0.25 : style.alpha;
        if (seg.visual_state === "ghost_pending" || isPreempted) {
          ctx.setLineDash([8, 5]);
        }
        ctx.beginPath();
        for (let i = 0; i < pts.length; i += 1) {
          const p = pts[i];
          if (p === undefined) continue;
          const cx = p.x * width;
          const cy = (1 - p.y) * height;
          if (i === 0) ctx.moveTo(cx, cy);
          else ctx.lineTo(cx, cy);
        }
        ctx.stroke();
        ctx.restore();
      }
    }

    // Playhead cursor
    const playPx = Math.round(playheadX * width);
    ctx.fillStyle = "#ff3b30";
    ctx.fillRect(playPx - 1, 0, 2, height);
  }

  dispose(): void {
    const gl = this.gl;
    if (gl === null) {
      return;
    }
    if (this.waveTex !== null) gl.deleteTexture(this.waveTex);
    if (this.emptyVao !== null) gl.deleteVertexArray(this.emptyVao);
    if (this.overlayVao !== null) gl.deleteVertexArray(this.overlayVao);
    if (this.overlayVbo !== null) gl.deleteBuffer(this.overlayVbo);
    if (this.waveProgram !== null) gl.deleteProgram(this.waveProgram);
    if (this.overlayProgram !== null) gl.deleteProgram(this.overlayProgram);
    this.waveTex = null;
    this.emptyVao = null;
    this.overlayVao = null;
    this.overlayVbo = null;
    this.waveProgram = null;
    this.overlayProgram = null;
  }
}
