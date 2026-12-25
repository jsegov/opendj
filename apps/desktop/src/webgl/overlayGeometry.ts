import type { AutomationCurveSegmentDto, DeckAutomationParamDto } from "../bindings";
import { evalRampCurve } from "../utils/music";

/** Maximum batched Pass-2 overlay vertices per waveform deck (`576 KiB` scratch buffer). */
export const MAX_OVERLAY_VERTS = 24_576;

/** Per-vertex float count matching `overlay.vert` (`a_position: vec2`, `a_color: vec4`). */
export const FLOATS_PER_VERT = 6;

interface Point2D {
  readonly x: number;
  readonly y: number;
}

interface CurveParamStyle {
  readonly rgb: readonly [number, number, number];
  readonly hex: string;
  readonly thicknessPx: number;
  readonly alpha: number;
  readonly fillAlpha: number;
}

/**
 * High-contrast automation curve palette distinct from `PWV7` (`#0055E1` / `#FFA600` / `#FFFFFF`).
 */
export const AUTOMATION_PARAM_STYLES: Record<DeckAutomationParamDto, CurveParamStyle> = {
  fader: {
    rgb: [0xf8 / 255, 0xfa / 255, 0xfc / 255],
    hex: "#f8fafc",
    thicknessPx: 2.0,
    alpha: 0.9,
    fillAlpha: 0.08,
  },
  eq_low: {
    rgb: [0x00 / 255, 0xe5 / 255, 0xff / 255],
    hex: "#00e5ff",
    thicknessPx: 2.0,
    alpha: 0.92,
    fillAlpha: 0.1,
  },
  eq_mid: {
    rgb: [0x4a / 255, 0xde / 255, 0x80 / 255],
    hex: "#4ade80",
    thicknessPx: 2.0,
    alpha: 0.92,
    fillAlpha: 0,
  },
  eq_high: {
    rgb: [0xe8 / 255, 0x79 / 255, 0xf9 / 255],
    hex: "#e879f9",
    thicknessPx: 1.75,
    alpha: 0.88,
    fillAlpha: 0,
  },
  filter: {
    rgb: [0xfa / 255, 0xcc / 255, 0x15 / 255],
    hex: "#facc15",
    thicknessPx: 2.0,
    alpha: 0.9,
    fillAlpha: 0.1,
  },
  trim_db: {
    rgb: [0xcb / 255, 0xd5 / 255, 0xe1 / 255],
    hex: "#cbd5e1",
    thicknessPx: 1.5,
    alpha: 0.78,
    fillAlpha: 0,
  },
  pitch_ratio: {
    rgb: [0x38 / 255, 0xbd / 255, 0xf8 / 255],
    hex: "#38bdf8",
    thicknessPx: 1.75,
    alpha: 0.86,
    fillAlpha: 0,
  },
};

const PREEMPTED_RGB: readonly [number, number, number] = [0x94 / 255, 0xa3 / 255, 0xb8 / 255];

/**
 * Perceptual dB -> normalized viewport Y (`[0, 1]`, bottom=0, top=1):
 * - `-60 dB` (full isolator kill) -> `0.04`
 * - `-26 dB` (EQ slider floor)    -> `0.14`
 * - `0 dB` (unity flat)           -> `0.78`
 * - `+6 dB` (max EQ boost)        -> `0.95`
 */
export function eqDbToY(db: number): number {
  if (!Number.isFinite(db) || db <= -60) {
    return 0.04;
  }
  if (db >= 6) {
    return 0.95;
  }
  if (db <= -26) {
    const t = (db + 60) / 34;
    return 0.04 + t * 0.1;
  }
  if (db <= 0) {
    const t = (db + 26) / 26;
    return 0.14 + t * 0.64;
  }
  const t = db / 6;
  return 0.78 + t * 0.17;
}

function automationValueToY(param: DeckAutomationParamDto, value: number, killed: boolean): number {
  switch (param) {
    case "fader":
      return 0.06 + Math.max(0, Math.min(1, value)) * 0.88;
    case "eq_low":
    case "eq_mid":
    case "eq_high":
      return eqDbToY(killed ? -60 : value);
    case "filter": {
      const clamped = Math.max(-1, Math.min(1, value));
      return 0.5 + clamped * 0.44;
    }
    case "trim_db": {
      const clamped = Math.max(-24, Math.min(12, value));
      return 0.08 + ((clamped + 24) / 36) * 0.84;
    }
    case "pitch_ratio": {
      const clamped = Math.max(0.85, Math.min(1.15, value));
      return 0.12 + ((clamped - 0.85) / 0.3) * 0.76;
    }
  }
}

export function pushQuad(
  buf: Float32Array,
  offset: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  r: number,
  g: number,
  b: number,
  a: number,
): number {
  return pushTrapezoid(buf, offset, x0, y0, y1, x1, y0, y1, r, g, b, a, a);
}

/**
 * Emits 2 triangles (6 vertices) forming a vertical trapezoid with optional bottom-to-top alpha
 * gradient. Safely no-ops if `buf` lacks capacity for 6 more vertices.
 */
export function pushTrapezoid(
  buf: Float32Array,
  offset: number,
  x0: number,
  y0Bot: number,
  y0Top: number,
  x1: number,
  y1Bot: number,
  y1Top: number,
  r: number,
  g: number,
  b: number,
  aBot: number,
  aTop: number,
): number {
  if (offset + 6 * FLOATS_PER_VERT > buf.length) {
    return offset;
  }
  let o = offset;
  // Triangle 1: (x0, y0Bot), (x1, y1Bot), (x0, y0Top)
  buf[o++] = x0;
  buf[o++] = y0Bot;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = aBot;

  buf[o++] = x1;
  buf[o++] = y1Bot;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = aBot;

  buf[o++] = x0;
  buf[o++] = y0Top;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = aTop;

  // Triangle 2: (x0, y0Top), (x1, y1Bot), (x1, y1Top)
  buf[o++] = x0;
  buf[o++] = y0Top;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = aTop;

  buf[o++] = x1;
  buf[o++] = y1Bot;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = aBot;

  buf[o++] = x1;
  buf[o++] = y1Top;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = aTop;

  return o;
}

/**
 * Emits a screen-space aspect-invariant line ribbon (6 vertices) from `(x0, y0)` to `(x1, y1)` in
 * normalized `[0, 1] x [0, 1]` UV coordinates with exact pixel half-thickness `halfThickPx`.
 */
export function pushSlopedRibbon(
  buf: Float32Array,
  offset: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  halfThickPx: number,
  width: number,
  height: number,
  r: number,
  g: number,
  b: number,
  a: number,
): number {
  if (offset + 6 * FLOATS_PER_VERT > buf.length) {
    return offset;
  }
  const safeW = Math.max(1, width);
  const safeH = Math.max(1, height);
  const dxPx = (x1 - x0) * safeW;
  const dyPx = (y1 - y0) * safeH;
  const lenPx = Math.hypot(dxPx, dyPx);
  if (lenPx < 1e-4) {
    return offset;
  }

  const nxPx = (-dyPx / lenPx) * halfThickPx;
  const nyPx = (dxPx / lenPx) * halfThickPx;
  const nxUv = nxPx / safeW;
  const nyUv = nyPx / safeH;

  const ax = x0 - nxUv;
  const ay = y0 - nyUv;
  const bx = x0 + nxUv;
  const by = y0 + nyUv;
  const cx = x1 - nxUv;
  const cy = y1 - nyUv;
  const dx = x1 + nxUv;
  const dy = y1 + nyUv;

  let o = offset;
  // Triangle 1: a, c, b
  buf[o++] = ax;
  buf[o++] = ay;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = a;

  buf[o++] = cx;
  buf[o++] = cy;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = a;

  buf[o++] = bx;
  buf[o++] = by;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = a;

  // Triangle 2: b, c, d
  buf[o++] = bx;
  buf[o++] = by;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = a;

  buf[o++] = cx;
  buf[o++] = cy;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = a;

  buf[o++] = dx;
  buf[o++] = dy;
  buf[o++] = r;
  buf[o++] = g;
  buf[o++] = b;
  buf[o++] = a;

  return o;
}

/**
 * Walks a normalized `[0, 1] x [0, 1]` polyline emitting pixel-uniform dashed `pushSlopedRibbon`
 * strokes (`dashPx`, `gapPx`, marching `phasePx`) for pulsing ghost & preempted curves.
 */
export function pushDashedCurve(
  buf: Float32Array,
  offset: number,
  points: readonly Point2D[],
  dashPx: number,
  gapPx: number,
  halfThickPx: number,
  phasePx: number,
  width: number,
  height: number,
  r: number,
  g: number,
  b: number,
  a: number,
): number {
  if (points.length < 2) {
    return offset;
  }
  const safeW = Math.max(1, width);
  const safeH = Math.max(1, height);
  const safeDash = Math.max(1, dashPx);
  const safeGap = Math.max(1, gapPx);
  const period = safeDash + safeGap;
  let dist = ((phasePx % period) + period) % period;
  let curOffset = offset;

  for (let i = 0; i < points.length - 1; i += 1) {
    const p0 = points[i];
    const p1 = points[i + 1];
    if (p0 === undefined || p1 === undefined) {
      continue;
    }
    const segLen = Math.hypot((p1.x - p0.x) * safeW, (p1.y - p0.y) * safeH);
    if (segLen < 1e-4) {
      continue;
    }

    let walked = 0;
    while (walked < segLen) {
      const cyclePos = dist % period;
      const inDash = cyclePos < safeDash;
      const remainingInState = inDash ? safeDash - cyclePos : period - cyclePos;
      const step = Math.min(segLen - walked, remainingInState);

      if (inDash && step > 0.25) {
        const t0 = walked / segLen;
        const t1 = (walked + step) / segLen;
        const sx0 = p0.x + (p1.x - p0.x) * t0;
        const sy0 = p0.y + (p1.y - p0.y) * t0;
        const sx1 = p0.x + (p1.x - p0.x) * t1;
        const sy1 = p0.y + (p1.y - p0.y) * t1;
        const nextOffset = pushSlopedRibbon(
          buf,
          curOffset,
          sx0,
          sy0,
          sx1,
          sy1,
          halfThickPx,
          safeW,
          safeH,
          r,
          g,
          b,
          a,
        );
        if (nextOffset === curOffset) {
          return curOffset;
        }
        curOffset = nextOffset;
      }

      walked += step;
      dist += step;
    }
  }

  return curOffset;
}

/**
 * Samples an `AutomationCurveSegmentDto` into normalized `[0, 1] x [0, 1]` polyline points with
 * dynamic subdivision (`clamp(ceil(spanPx / 12), 4, 24)` for nonlinear shapes, `1` for linear/step).
 */
export function sampleCurveSegmentPoints(
  seg: AutomationCurveSegmentDto,
  startX: number,
  endX: number,
  width: number,
): Point2D[] {
  const yStart = automationValueToY(seg.param, seg.start_value, seg.kill_start);
  const yEnd = automationValueToY(seg.param, seg.end_value, seg.kill_end);

  if (Math.abs(endX - startX) < 1e-5) {
    return [
      { x: startX, y: yStart },
      { x: endX, y: yEnd },
    ];
  }

  if (seg.curve === "step_at_end") {
    return [
      { x: startX, y: yStart },
      { x: endX, y: yStart },
      { x: endX, y: yEnd },
    ];
  }

  if (seg.curve === "linear") {
    return [
      { x: startX, y: yStart },
      { x: endX, y: yEnd },
    ];
  }

  const spanPx = Math.abs(endX - startX) * Math.max(1, width);
  const steps = Math.max(4, Math.min(24, Math.ceil(spanPx / 12)));
  const points: Point2D[] = [];
  for (let i = 0; i <= steps; i += 1) {
    const t = i / steps;
    const w = evalRampCurve(seg.curve, t);
    const val = seg.start_value + (seg.end_value - seg.start_value) * w;
    const killed =
      (seg.param === "eq_low" || seg.param === "eq_mid" || seg.param === "eq_high") &&
      ((t <= 0 && seg.kill_start) || (t >= 1 && seg.kill_end) || val <= -60);
    points.push({
      x: startX + (endX - startX) * t,
      y: automationValueToY(seg.param, val, killed),
    });
  }
  return points;
}

/**
 * Appends a full automation curve segment (optional fill trapezoid + ribbon/dashed stroke +
 * pulsing Beat-1 ghost trigger marker) into the Pass-2 overlay vertex buffer.
 */
export function pushAutomationCurveSegment(
  buf: Float32Array,
  offset: number,
  seg: AutomationCurveSegmentDto,
  startX: number,
  endX: number,
  width: number,
  height: number,
  nowMs: number,
): number {
  if (endX < -0.05 || startX > 1.05) {
    return offset;
  }

  const style = AUTOMATION_PARAM_STYLES[seg.param];
  const points = sampleCurveSegmentPoints(seg, startX, endX, width);
  if (points.length < 2) {
    return offset;
  }

  let cur = offset;
  const pxW = 1 / Math.max(1, width);
  const isGhost = seg.visual_state === "ghost_pending";
  const isPreempted = seg.visual_state === "preempted_manual" || seg.visual_state === "aborted";
  const isCompleted = seg.visual_state === "completed";

  const [r, g, b] = isPreempted ? PREEMPTED_RGB : style.rgb;
  const halfThickPx = style.thicknessPx * 0.5;

  if (isGhost) {
    const pulse = 0.45 + 0.35 * (0.5 + 0.5 * Math.sin(nowMs * 0.008));
    const phasePx = (nowMs * 0.03) % 13;
    cur = pushDashedCurve(
      buf,
      cur,
      points,
      8,
      5,
      halfThickPx,
      phasePx,
      width,
      height,
      r,
      g,
      b,
      pulse,
    );
    // Vertical 2px pulsing Beat-1 trigger marker at startX
    if (startX >= -0.02 && startX <= 1.02) {
      cur = pushQuad(buf, cur, startX - pxW, 0, startX + pxW, 1, r, g, b, pulse * 0.85);
    }
    return cur;
  }

  if (isPreempted) {
    return pushDashedCurve(buf, cur, points, 6, 6, 0.85, 0, width, height, r, g, b, 0.25);
  }

  const strokeAlpha = isCompleted ? style.alpha * 0.55 : style.alpha;
  const fillAlpha = isCompleted ? style.fillAlpha * 0.45 : style.fillAlpha;

  // Translucent under-curve fill (fader area, eq_low cut shading, bipolar filter toward 0.5)
  if (fillAlpha > 0) {
    const baseLineY = seg.param === "filter" ? 0.5 : 0.04;
    for (let i = 0; i < points.length - 1; i += 1) {
      const p0 = points[i];
      const p1 = points[i + 1];
      if (p0 === undefined || p1 === undefined) {
        continue;
      }
      cur = pushTrapezoid(
        buf,
        cur,
        p0.x,
        Math.min(baseLineY, p0.y),
        Math.max(baseLineY, p0.y),
        p1.x,
        Math.min(baseLineY, p1.y),
        Math.max(baseLineY, p1.y),
        r,
        g,
        b,
        fillAlpha * 0.35,
        fillAlpha,
      );
    }
  }

  for (let i = 0; i < points.length - 1; i += 1) {
    const p0 = points[i];
    const p1 = points[i + 1];
    if (p0 === undefined || p1 === undefined) {
      continue;
    }
    cur = pushSlopedRibbon(
      buf,
      cur,
      p0.x,
      p0.y,
      p1.x,
      p1.y,
      halfThickPx,
      width,
      height,
      r,
      g,
      b,
      strokeAlpha,
    );
  }

  return cur;
}
