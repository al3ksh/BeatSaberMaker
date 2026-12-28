/**
 * How objects travel, as in the game: they first rush in from far away, then "jump": they rise from
 * the floor line into their row and turn to their direction while approaching at NJS.
 */
import { ROW_HEIGHT } from "./geometry";

/** Seconds of the fast run-in before the jump starts. */
export const MOVE_IN_S = 0.45;
export const MOVE_IN_SPEED = 55; // m/s
/** Height the jump starts from: below the bottom row. */
export const JUMP_FLOOR_Y = 0.25;

/** World Z of something `timeToHit` seconds away: NJS inside the jump, much faster before it. */
export function approachZ(timeToHit: number, halfJumpS: number, njs: number): number {
  if (timeToHit <= halfJumpS) return -timeToHit * njs;
  return -halfJumpS * njs - (timeToHit - halfJumpS) * Math.max(njs, MOVE_IN_SPEED);
}

/** 0 at the jump start, 1 at the hit. */
export function jumpProgress(timeToHit: number, halfJumpS: number): number {
  if (halfJumpS <= 0) return 1;
  return Math.max(0, Math.min(1, 1 - timeToHit / halfJumpS));
}

/** Gravity arc: fast rise at first, level by the hit. `startLayer` lifts notes stacked on others. */
export function jumpY(targetY: number, progress: number, startLayer = 0): number {
  const from = JUMP_FLOOR_Y + startLayer * ROW_HEIGHT;
  const rest = 1 - progress;
  return targetY - (targetY - from) * rest * rest;
}

/** 0 -> 1 turn into the cut direction. Done early: the arrow has to be readable from far away. */
export function turnProgress(progress: number): number {
  const t = Math.max(0, Math.min(1, progress / 0.18));
  return t * t * (3 - 2 * t);
}

/** For objects hit together in one lane: how many sit below each one. */
export function jumpStartLayers(
  items: readonly { timeS: number; x: number; y: number }[],
): Map<{ timeS: number; x: number; y: number }, number> {
  const columns = new Map<string, { timeS: number; x: number; y: number }[]>();
  for (const item of items) {
    const key = `${Math.round(item.timeS * 1000)}:${item.x}`;
    const column = columns.get(key);
    if (column) column.push(item);
    else columns.set(key, [item]);
  }
  const out = new Map<{ timeS: number; x: number; y: number }, number>();
  for (const column of columns.values()) {
    column.sort((a, b) => a.y - b.y).forEach((item, layer) => out.set(item, layer));
  }
  return out;
}
