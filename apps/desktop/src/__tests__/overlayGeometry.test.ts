import { describe, expect, it } from "vitest";
import type { AutomationCurveSegmentDto } from "../bindings";
import { computeEffectivePitchKey } from "../utils/music";
import {
  FLOATS_PER_VERT,
  MAX_OVERLAY_VERTS,
  eqDbToY,
  pushAutomationCurveSegment,
  pushDashedCurve,
  pushSlopedRibbon,
  pushTrapezoid,
  sampleCurveSegmentPoints,
} from "../webgl/overlayGeometry";

describe("WebGL2 overlayGeometry pure vertex builders", () => {
  it("maps perceptual EQ dB strictly monotonically with exact canonical anchors", () => {
    expect(eqDbToY(-60)).toBeCloseTo(0.04, 6);
    expect(eqDbToY(-26)).toBeCloseTo(0.14, 6);
    expect(eqDbToY(0)).toBeCloseTo(0.78, 6);
    expect(eqDbToY(6)).toBeCloseTo(0.95, 6);
    expect(eqDbToY(-100)).toBeCloseTo(0.04, 6);
    expect(eqDbToY(12)).toBeCloseTo(0.95, 6);

    let prev = -1;
    for (let db = -60; db <= 6; db += 1) {
      const y = eqDbToY(db);
      expect(y).toBeGreaterThan(prev);
      prev = y;
    }
  });

  it("emits 6-vertex trapezoids with bottom-to-top alpha gradients and clamps on overflow", () => {
    const buf = new Float32Array(12 * FLOATS_PER_VERT);
    const next = pushTrapezoid(buf, 0, 0.1, 0.2, 0.8, 0.5, 0.3, 0.9, 0.2, 0.6, 0.9, 0.1, 0.5);
    expect(next).toBe(6 * FLOATS_PER_VERT);
    // Vertex 0 (x0, y0Bot, aBot)
    expect(buf[0]).toBeCloseTo(0.1, 5);
    expect(buf[1]).toBeCloseTo(0.2, 5);
    expect(buf[5]).toBeCloseTo(0.1, 5);
    // Vertex 2 (x0, y0Top, aTop)
    expect(buf[2 * FLOATS_PER_VERT + 1]).toBeCloseTo(0.8, 5);
    expect(buf[2 * FLOATS_PER_VERT + 5]).toBeCloseTo(0.5, 5);

    // Second trapezoid fills remaining 6 verts; third safely clamps without writing past end.
    const second = pushTrapezoid(buf, next, 0.5, 0.1, 0.5, 0.9, 0.2, 0.6, 1, 1, 1, 0.2, 0.4);
    expect(second).toBe(12 * FLOATS_PER_VERT);
    const clamped = pushTrapezoid(buf, second, 0.1, 0.1, 0.5, 0.2, 0.1, 0.5, 1, 1, 1, 0.2, 0.4);
    expect(clamped).toBe(12 * FLOATS_PER_VERT);
  });

  it("maintains exact aspect-invariant pixel thickness in pushSlopedRibbon on wide canvases", () => {
    const width = 1200;
    const height = 80;
    const halfThickPx = 2.0;
    const buf = new Float32Array(24 * FLOATS_PER_VERT);

    // Diagonal segment across wide 15:1 canvas
    const end = pushSlopedRibbon(
      buf,
      0,
      0.2,
      0.1,
      0.7,
      0.9,
      halfThickPx,
      width,
      height,
      0,
      0.9,
      1,
      0.9,
    );
    expect(end).toBe(6 * FLOATS_PER_VERT);

    // Vertex 0 is (a) = p0 - n, Vertex 2 is (b) = p0 + n -> distance in pixels must equal 2 * halfThickPx
    const axPx = (buf[0] ?? 0) * width;
    const ayPx = (buf[1] ?? 0) * height;
    const bxPx = (buf[2 * FLOATS_PER_VERT] ?? 0) * width;
    const byPx = (buf[2 * FLOATS_PER_VERT + 1] ?? 0) * height;
    const thicknessPx = Math.hypot(bxPx - axPx, byPx - ayPx);
    expect(thicknessPx).toBeCloseTo(halfThickPx * 2, 4);
  });

  it("emits marching dashed segments in pushDashedCurve and honors MAX_OVERLAY_VERTS clamping", () => {
    expect(MAX_OVERLAY_VERTS).toBe(24_576);
    const pts = [
      { x: 0.1, y: 0.2 },
      { x: 0.5, y: 0.8 },
      { x: 0.9, y: 0.5 },
    ];
    const buf = new Float32Array(1200 * FLOATS_PER_VERT);
    const offA = pushDashedCurve(buf, 0, pts, 8, 5, 1.0, 0, 1000, 100, 0, 0.9, 1, 0.8);
    const offB = pushDashedCurve(buf, 0, pts, 8, 5, 1.0, 4, 1000, 100, 0, 0.9, 1, 0.8);
    expect(offA).toBeGreaterThan(6 * FLOATS_PER_VERT);
    expect(offB).toBeGreaterThan(6 * FLOATS_PER_VERT);
    // Shifted marching phase alters first dash endpoint
    expect(buf[0]).not.toBe(0);

    // Tiny buffer clamps safely without throwing or exceeding buffer length
    const tiny = new Float32Array(6 * FLOATS_PER_VERT);
    const clamped = pushDashedCurve(tiny, 0, pts, 8, 5, 1.0, 0, 1000, 100, 0, 0.9, 1, 0.8);
    expect(clamped).toBe(6 * FLOATS_PER_VERT);
  });

  it("subdivides nonlinear automation curves and emits active, ghost_pending, and preempted_manual geometry", () => {
    const baseSeg: AutomationCurveSegmentDto = {
      group_id: 1,
      deck: "B",
      param: "eq_low",
      start_frame: 0,
      end_frame: 44_100,
      start_ms: 0,
      end_ms: 1000,
      start_value: -60,
      end_value: 0,
      kill_start: true,
      kill_end: false,
      curve: "s_curve",
      visual_state: "active",
      milestone_label: "LOW SWAP",
    };

    const pts = sampleCurveSegmentPoints(baseSeg, 0.2, 0.7, 1000);
    expect(pts.length).toBeGreaterThanOrEqual(5);
    expect(pts.length).toBeLessThanOrEqual(25);
    expect(pts[0]?.y).toBeCloseTo(0.04, 5);
    expect(pts[pts.length - 1]?.y).toBeCloseTo(0.78, 5);

    const scratch = new Float32Array(MAX_OVERLAY_VERTS * FLOATS_PER_VERT);
    const activeEnd = pushAutomationCurveSegment(scratch, 0, baseSeg, 0.2, 0.7, 1000, 100, 1000);
    expect(activeEnd).toBeGreaterThan(0);

    const ghostEnd = pushAutomationCurveSegment(
      scratch,
      0,
      { ...baseSeg, visual_state: "ghost_pending" },
      0.2,
      0.7,
      1000,
      100,
      1500,
    );
    expect(ghostEnd).toBeGreaterThan(0);

    const preemptedEnd = pushAutomationCurveSegment(
      scratch,
      0,
      { ...baseSeg, visual_state: "preempted_manual" },
      0.2,
      0.7,
      1000,
      100,
      1500,
    );
    expect(preemptedEnd).toBeGreaterThan(0);
    // Preempted manual uses dimmed alpha 0.25
    expect(scratch[5]).toBeCloseTo(0.25, 4);
  });

  it("matches dual-mode Key Lock ON vs OFF PAWSA Angel Dust semitone snap & dead zone math", () => {
    // 123 BPM -> 128 BPM with Key Lock ON stays 10B (0¢)
    const klOn = computeEffectivePitchKey("10B", "D", 128 / 123, true);
    expect(klOn.shifted).toBe(false);
    expect(klOn.effectiveCamelot).toBe("10B");
    expect(klOn.inDeadZone).toBe(false);

    // 123 BPM -> 130 BPM with Key Lock OFF snaps +1 semitone -> 5B (Eb), -4.2¢ (clean!)
    const klOffSnap = computeEffectivePitchKey("10B", "D", 130 / 123, false);
    expect(klOffSnap.shifted).toBe(true);
    expect(klOffSnap.semitoneShift).toBe(1);
    expect(klOffSnap.effectiveCamelot).toBe("5B");
    expect(klOffSnap.effectiveClassic).toBe("Eb");
    expect(klOffSnap.detuneCents).toBeCloseTo(-4.18, 1);
    expect(klOffSnap.inDeadZone).toBe(false);

    // 123 BPM -> 126.6 BPM with Key Lock OFF falls into quarter-tone dead zone (~+50¢)
    const klOffDead = computeEffectivePitchKey("10B", "D", 126.6 / 123, false);
    expect(klOffDead.inDeadZone).toBe(true);
  });
});
