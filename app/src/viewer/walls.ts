/** Modded walls (Noodle Extensions / Chroma): reading `customData` and placing each wall in time. */
import * as THREE from "three";
import { LANE_WIDTH, ROW_HEIGHT, BASE_Y, obstacleBox } from "./geometry";
import { MOVE_IN_S, approachZ } from "./motion";
import { computeJumpMetrics } from "./timing";
import type { ViewerObstacle, WallArt, WallKeyframe } from "./types";
import { computeWallZSpan } from "./visibility";

function record(v: unknown): Record<string, unknown> | null {
  return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

/** An array starting with `length` finite numbers, or undefined. */
function numbers(v: unknown, length: number): number[] | undefined {
  if (!Array.isArray(v) || v.length < length) return undefined;
  const out = v.slice(0, length) as unknown[];
  return out.every((n) => typeof n === "number" && Number.isFinite(n))
    ? (out as number[])
    : undefined;
}

function finite(v: unknown): number | undefined {
  return typeof v === "number" && Number.isFinite(v) ? v : undefined;
}

/** `[[...values, t, easing?], ...]`; a point definition name or anything malformed gives undefined. */
function track(v: unknown, size: number): WallKeyframe[] | undefined {
  if (!Array.isArray(v) || v.length === 0) return undefined;
  const out: WallKeyframe[] = [];
  for (const point of v) {
    const n = numbers(point, size + 1);
    if (!n) return undefined;
    const easing = (point as unknown[])[size + 1];
    out.push({ t: n[size], v: n.slice(0, size), back: easing === "easeOutBack" });
  }
  return out.sort((a, b) => a.t - b.t);
}

function linear(c: number): number {
  const v = Math.min(16, Math.max(0, c));
  return v < 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

/** The parts of an obstacle's `customData` the preview draws; undefined for a plain wall. */
export function parseWallArt(customData: unknown, bpm: number): WallArt | undefined {
  const data = record(customData);
  if (!data) return undefined;
  const art: WallArt = { bpm };

  const coordinates = numbers(data.coordinates, 2);
  if (coordinates) art.coordinates = [coordinates[0], coordinates[1]];
  const size = numbers(data.size, 2);
  if (size) {
    const length = finite((data.size as unknown[])[2]);
    art.size = [size[0], size[1]];
    if (length !== undefined) art.length = length;
  }
  const rotation = numbers(data.localRotation, 3);
  if (rotation) art.rotation = [rotation[0], rotation[1], rotation[2]];
  const color = numbers(data.color, 3);
  if (color) {
    const alpha = finite((data.color as unknown[])[3]) ?? 1;
    art.color = [linear(color[0]), linear(color[1]), linear(color[2]), Math.min(1, Math.max(0, alpha))];
  }
  if (data.uninteractable === true) art.uninteractable = true;
  const njs = finite(data.noteJumpMovementSpeed);
  if (njs !== undefined && njs > 0) art.njs = njs;
  const offset = finite(data.noteJumpStartBeatOffset);
  if (offset !== undefined) art.offset = offset;

  const animation = record(data.animation);
  if (animation) {
    const dissolve = track(animation.dissolve, 1);
    if (dissolve) art.dissolve = dissolve;
    const scale = track(animation.scale, 3);
    if (scale) art.scale = scale;
    const position = track(animation.offsetPosition, 3);
    if (position) art.position = position;
  }
  return Object.keys(art).length > 1 ? art : undefined;
}

function easeOutBack(x: number): number {
  const c = 1.70158;
  return 1 + (c + 1) * Math.pow(x - 1, 3) + c * Math.pow(x - 1, 2);
}

/** The value of a track at `t`, written into `out`; the ends hold. */
export function sampleTrack(frames: readonly WallKeyframe[], t: number, out: number[]): number[] {
  let lo = 0;
  let hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= t) lo = mid + 1;
    else hi = mid;
  }
  const a = frames[Math.max(0, lo - 1)];
  const b = frames[Math.min(frames.length - 1, lo)];
  let u = b.t > a.t ? Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t))) : 1;
  if (b.back) u = easeOutBack(u);
  for (let i = 0; i < a.v.length; i += 1) out[i] = a.v[i] + (b.v[i] - a.v[i]) * u;
  return out;
}

/** A wall with everything that does not change from frame to frame worked out. */
export interface PreparedWall {
  wall: ViewerObstacle;
  timeS: number;
  /** When it stops being drawn: its own depth decides if it has one. */
  endTimeS: number;
  njs: number;
  halfJumpS: number;
  /** Metres: the middle and the bottom of the wall, and its size. */
  centerX: number;
  bottomY: number;
  width: number;
  height: number;
  /** Metres, only for walls that set their own length or are turned or moved. */
  depth: number | null;
}

export interface PreparedWalls {
  items: PreparedWall[];
  /** The longest time any wall shows before its start. */
  maxLead: number;
}

function hasShape(art: WallArt): boolean {
  return Boolean(art.coordinates || art.size || art.rotation || art.scale || art.position);
}

export function prepareWalls(
  obstacles: readonly ViewerObstacle[],
  njs: number,
  halfJumpS: number,
): PreparedWalls {
  let maxLead = halfJumpS + MOVE_IN_S;
  const items = obstacles.map((wall): PreparedWall => {
    const art = wall.art;
    let ownNjs = njs;
    let ownHalfJump = halfJumpS;
    if (art && (art.njs !== undefined || art.offset !== undefined)) {
      // the map's offset is what its jump has on top of the offset-free one
      const mapOffset = (halfJumpS * art.bpm) / 60 - computeJumpMetrics(art.bpm, njs).hjdBeats;
      const jump = computeJumpMetrics(art.bpm, art.njs ?? njs, art.offset ?? mapOffset);
      ownNjs = jump.njs;
      ownHalfJump = jump.halfJumpDurationSec;
      maxLead = Math.max(maxLead, ownHalfJump + MOVE_IN_S);
    }

    const box = obstacleBox(wall.x, wall.y, wall.w, wall.h);
    let { width, height } = box;
    let left = box.centerX - width / 2;
    let bottomY = box.centerY - height / 2;
    if (art?.coordinates) {
      left = art.coordinates[0] * LANE_WIDTH;
      bottomY = BASE_Y - ROW_HEIGHT / 2 + art.coordinates[1] * LANE_WIDTH;
      width = wall.w * LANE_WIDTH;
    }
    if (art?.size) {
      width = Math.abs(art.size[0]) * LANE_WIDTH;
      height = Math.abs(art.size[1]) * LANE_WIDTH;
    }

    let depth: number | null = null;
    let endTimeS = wall.endTimeS;
    if (art && (hasShape(art) || art.length !== undefined)) {
      depth =
        art.length !== undefined ? Math.abs(art.length) * LANE_WIDTH : wall.durationS * ownNjs;
      endTimeS = wall.timeS + depth / ownNjs;
    }
    return {
      wall,
      timeS: wall.timeS,
      endTimeS,
      njs: ownNjs,
      halfJumpS: ownHalfJump,
      centerX: left + width / 2,
      bottomY,
      width,
      height,
      depth,
    };
  });
  return { items, maxLead };
}

export interface WallPose {
  position: THREE.Vector3;
  rotation: THREE.Euler;
  scale: THREE.Vector3;
  /** Dissolve times the colour's alpha, 0..1. */
  alpha: number;
}

export function createWallPose(): WallPose {
  return {
    position: new THREE.Vector3(),
    rotation: new THREE.Euler(),
    scale: new THREE.Vector3(),
    alpha: 1,
  };
}

const sample = [0, 0, 0];

/** Where the wall's box is at `t`; false when there is nothing to draw. */
export function wallPose(item: PreparedWall, t: number, out: WallPose): boolean {
  const { timeS, endTimeS, njs, halfJumpS, depth } = item;
  if (t >= endTimeS || t < timeS - halfJumpS - MOVE_IN_S) return false;
  const art = item.wall.art;
  // 0 at the start of the jump, 0.5 at the hit, 1 at its end
  const life = Math.min(1, Math.max(0, (t - timeS) / (2 * halfJumpS) + 0.5));
  out.alpha = art?.color ? art.color[3] : 1;
  if (art?.dissolve) out.alpha *= Math.min(1, Math.max(0, sampleTrack(art.dissolve, life, sample)[0]));
  if (out.alpha <= 0.001) return false;

  if (depth === null) {
    const span = computeWallZSpan(timeS, endTimeS, t, njs, halfJumpS);
    if (!span) return false;
    out.position.set(item.centerX, item.bottomY + item.height / 2, (span.zFront + span.zBack) * 0.5);
    out.rotation.set(0, 0, 0);
    out.scale.set(item.width, item.height, Math.max(0.06, span.zFront - span.zBack));
    return true;
  }

  let { width, height } = item;
  let x = item.centerX;
  let y = item.bottomY;
  let zFront = approachZ(timeS - t, halfJumpS, njs);
  let zBack = zFront - depth;
  // like a plain wall it stops at the hit plane, unless it is turned out of that plane
  const turn = art?.rotation;
  if (!turn || (turn[0] === 0 && turn[1] === 0)) zFront = Math.min(zFront, 0);
  let length = Math.max(0.01, zFront - zBack);
  if (art?.scale) {
    sampleTrack(art.scale, life, sample);
    width *= Math.abs(sample[0]);
    height *= Math.abs(sample[1]);
    length *= Math.abs(sample[2]);
    if (width < 0.001 || height < 0.001 || length < 0.001) return false;
  }
  if (art?.position) {
    sampleTrack(art.position, life, sample);
    x += sample[0] * LANE_WIDTH;
    y += sample[1] * LANE_WIDTH;
    zFront -= sample[2] * LANE_WIDTH;
  }

  // the game is left-handed with z ahead, so x and y turn the other way here
  const rad = Math.PI / 180;
  if (turn) out.rotation.set(-turn[0] * rad, -turn[1] * rad, turn[2] * rad, "YXZ");
  else out.rotation.set(0, 0, 0);
  // the pivot is the middle of the bottom edge at the front
  out.position.set(0, height / 2, -length / 2).applyEuler(out.rotation);
  out.position.x += x;
  out.position.y += y;
  out.position.z += zFront;
  out.scale.set(width, height, length);
  return true;
}
