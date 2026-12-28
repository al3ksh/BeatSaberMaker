import {
  cutDirectionAngleRad,
  cutDirectionVector,
  gridX,
  gridY,
} from "./geometry";
import { approachZ, jumpProgress, jumpY } from "./motion";
import type { ViewerArc, ViewerChain } from "./types";

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface ArcControlPoints {
  p0: Vec3;
  p1: Vec3;
  p2: Vec3;
  p3: Vec3;
}

export interface ChainLinkInstance {
  timeS: number;
  worldX: number;
  worldY: number;
  rotZ: number;
  color: 0 | 1;
}

/** Length of an arc's handle for mu = 1, in metres. */
export const ARC_HANDLE_M = 1.3;

/**
 * Cubic Bezier control points for an arc at `currentTimeS`: each handle sits in the plane of its end
 * note, along the cut direction, as long as `mu` / `tmu` say.
 */
export function computeArcControlPoints(
  arc: ViewerArc,
  currentTimeS: number,
  njs: number,
  halfJumpS = Infinity,
): ArcControlPoints {
  // the ends ride up with their notes' jumps
  const p0: Vec3 = {
    x: gridX(arc.x),
    y: jumpY(gridY(arc.y), jumpProgress(arc.timeS - currentTimeS, halfJumpS)),
    z: approachZ(arc.timeS - currentTimeS, halfJumpS, njs),
  };
  const p3: Vec3 = {
    x: gridX(arc.tx),
    y: jumpY(gridY(arc.ty), jumpProgress(arc.tailTimeS - currentTimeS, halfJumpS)),
    z: approachZ(arc.tailTimeS - currentTimeS, halfJumpS, njs),
  };

  const headDir = cutDirectionVector(arc.direction);
  const tailDir = cutDirectionVector(arc.tailDirection);
  const k0 = arc.mu * ARC_HANDLE_M;
  const k3 = arc.tmu * ARC_HANDLE_M;

  // midAnchorMode (1=CW, 2=CCW) picks the side an arc swings to when it stays in one lane
  const side = arc.midAnchorMode === 1 ? 1 : arc.midAnchorMode === 2 ? -1 : 0;
  const bow = arc.x === arc.tx ? side * 0.6 : 0;

  const p1: Vec3 = { x: p0.x + headDir.x * k0 + bow, y: p0.y + headDir.y * k0, z: p0.z };
  const p2: Vec3 = { x: p3.x - tailDir.x * k3 + bow, y: p3.y - tailDir.y * k3, z: p3.z };

  return { p0, p1, p2, p3 };
}

/** Evaluate cubic Bezier curve at parameter u in [0, 1]. */
export function evaluateCubicBezier(
  p0: Vec3,
  p1: Vec3,
  p2: Vec3,
  p3: Vec3,
  u: number,
): Vec3 {
  const t = Math.max(0, Math.min(1, u));
  const inv = 1 - t;
  const inv2 = inv * inv;
  const t2 = t * t;
  const b0 = inv2 * inv;
  const b1 = 3 * inv2 * t;
  const b2 = 3 * inv * t2;
  const b3 = t2 * t;
  return {
    x: b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
    y: b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
    z: b0 * p0.z + b1 * p1.z + b2 * p2.z + b3 * p3.z,
  };
}

/**
 * Generate the `sc - 1` chain link instances from head toward tail along a
 * quadratic Bezier spline, respecting `squish` (s in (0, 1]).
 */
export function generateChainLinks(chain: ViewerChain): ChainLinkInstance[] {
  const linkCount = Math.max(0, chain.segments - 1);
  if (linkCount === 0) return [];

  const hx = gridX(chain.x);
  const hy = gridY(chain.y);
  const tx = gridX(chain.tx);
  const ty = gridY(chain.ty);
  const distXY = Math.hypot(tx - hx, ty - hy);
  const dir = cutDirectionVector(chain.direction);
  const cx = hx + dir.x * (distXY * 0.5);
  const cy = hy + dir.y * (distXY * 0.5);
  const fallbackRot = cutDirectionAngleRad(chain.direction);

  const links: ChainLinkInstance[] = [];
  for (let i = 1; i <= linkCount; i += 1) {
    const frac = i / linkCount;
    const u = frac * chain.squish;
    const inv = 1 - u;

    const worldX = inv * inv * hx + 2 * inv * u * cx + u * u * tx;
    const worldY = inv * inv * hy + 2 * inv * u * cy + u * u * ty;

    // Tangent for link orientation
    const tanX = 2 * inv * (cx - hx) + 2 * u * (tx - cx);
    const tanY = 2 * inv * (cy - hy) + 2 * u * (ty - cy);
    const rotZ =
      Math.hypot(tanX, tanY) > 1e-4 ? Math.atan2(-tanX, tanY) : fallbackRot;

    links.push({
      timeS: chain.timeS + (chain.tailTimeS - chain.timeS) * frac,
      worldX,
      worldY,
      rotZ,
      color: chain.color,
    });
  }
  return links;
}
