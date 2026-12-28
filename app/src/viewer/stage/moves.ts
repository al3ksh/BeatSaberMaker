import type { LightsState } from "../lights";
import { RING_Y, type Move, type Vec3 } from "./stages";

/** Where the two ends of a part are now. Writes x, y, z of both into `out`. */
export function placeEnds(
  a: Vec3,
  b: Vec3,
  move: Move | undefined,
  lights: LightsState,
  brightness: number,
  out: Float32Array | number[],
  at = 0,
): void {
  let [ax, ay, az, bx, by, bz] = [a[0], a[1], a[2], b[0], b[1], b[2]];
  if (move?.kind === "ring") {
    // ring events turn the frames in eighths and pull them together or apart
    const angle = lights.ringRotation * move.turn * 1.5 + move.index * move.twist * (1 + lights.ringRotation * 0.25);
    const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
    const z = move.baseZ - move.index * move.gap * (lights.ringSpacing / 6);
    [ax, ay, az] = [ax * cos - ay * sin, RING_Y + ax * sin + ay * cos, az + z];
    [bx, by, bz] = [bx * cos - by * sin, RING_Y + bx * sin + by * cos, bz + z];
  } else if (move?.kind === "swing") {
    const phase = move.side < 0 ? lights.leftLaserPhase : lights.rightLaserPhase;
    const angle = -move.side * Math.sin(phase + move.index * 0.55) * move.amount;
    const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
    const [dx, dy] = [bx - ax, by - ay];
    [bx, by] = [ax + dx * cos - dy * sin, ay + dx * sin + dy * cos];
  } else if (move?.kind === "grow") {
    const part = move.least + (1 - move.least) * Math.min(1, brightness);
    [bx, by, bz] = [ax + (bx - ax) * part, ay + (by - ay) * part, az + (bz - az) * part];
  }
  out[at] = ax;
  out[at + 1] = ay;
  out[at + 2] = az;
  out[at + 3] = bx;
  out[at + 4] = by;
  out[at + 5] = bz;
}
