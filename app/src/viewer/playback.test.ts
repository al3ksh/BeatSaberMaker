import { describe, expect, it } from "vitest";
import { densityBins, stepBeatTime, withLoopEdge } from "./playback";
import { buildTempoMap } from "./timing";

describe("viewer playback helpers", () => {
  it("steps to the neighbouring whole beat", () => {
    const tempo = buildTempoMap(120); // 0.5 s per beat
    expect(stepBeatTime(1.2, tempo, 1)).toBeCloseTo(1.5, 6);
    expect(stepBeatTime(1.2, tempo, -1)).toBeCloseTo(1.0, 6);
    expect(stepBeatTime(1.5, tempo, 1)).toBeCloseTo(2.0, 6);
    expect(stepBeatTime(1.5, tempo, -1)).toBeCloseTo(1.0, 6);
    expect(stepBeatTime(0, tempo, -1)).toBe(0);
  });

  it("keeps a loop in order", () => {
    expect(withLoopEdge(null, "start", 10, 100)).toEqual({ start: 10, end: 100 });
    expect(withLoopEdge({ start: 10, end: 100 }, "end", 20, 100)).toEqual({ start: 10, end: 20 });
    expect(withLoopEdge({ start: 10, end: 20 }, "start", 30, 100)).toEqual({ start: 30, end: 100 });
    expect(withLoopEdge({ start: 10, end: 20 }, "end", 5, 100)).toEqual({ start: 0, end: 5 });
  });

  it("scales note density to the busiest slice", () => {
    const notes = [0.1, 0.2, 5.5].map((timeS) => ({ timeS }));
    expect(densityBins(notes, 10, 2)).toEqual([1, 0.5]);
  });
});
