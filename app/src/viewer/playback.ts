import { beatToSeconds, secondsToBeat } from "./timing";
import type { TempoMap, TimedObject } from "./types";

export interface LoopRange {
  start: number;
  end: number;
}

export const MIN_LOOP_S = 0.25;

/** Song time of the next whole beat before or after `timeS`. */
export function stepBeatTime(timeS: number, tempo: TempoMap, direction: -1 | 1): number {
  const beat = secondsToBeat(timeS, tempo);
  const target = direction > 0 ? Math.floor(beat + 0.01) + 1 : Math.ceil(beat - 0.01) - 1;
  return Math.max(0, beatToSeconds(target, tempo));
}

/** Set one end of a loop; the other end moves out of the way when the two would cross. */
export function withLoopEdge(
  loop: LoopRange | null,
  edge: "start" | "end",
  timeS: number,
  duration: number,
): LoopRange {
  if (edge === "start") {
    const start = Math.max(0, Math.min(timeS, duration - MIN_LOOP_S));
    return { start, end: loop && loop.end > start + MIN_LOOP_S ? loop.end : duration };
  }
  const end = Math.max(MIN_LOOP_S, Math.min(timeS, duration));
  return { start: loop && loop.start < end - MIN_LOOP_S ? loop.start : 0, end };
}

/** Note count in each of `bins` equal slices of the song, scaled so the busiest is 1. */
export function densityBins(
  notes: readonly TimedObject[],
  duration: number,
  bins: number,
): number[] {
  const out = new Array<number>(bins).fill(0);
  if (duration <= 0) return out;
  for (const n of notes) {
    const i = Math.floor((n.timeS / duration) * bins);
    if (i >= 0 && i < bins) out[i] += 1;
  }
  const max = Math.max(1, ...out);
  return out.map((v) => v / max);
}
