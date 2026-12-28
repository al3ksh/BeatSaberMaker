import * as THREE from "three";
import type { MapColors, MapRgb } from "../types";

export interface HandColors {
  body: THREE.Color;
  glow: THREE.Color;
  arc: THREE.Color;
  /** Near-black block: needs a light edge to stay visible. */
  dark: boolean;
  /** Near-white block: needs a dark arrow. */
  bright: boolean;
}

export interface WallColors {
  fill: [number, number, number];
  edge: [number, number, number];
}

export interface ViewerColors {
  hands: [HandColors, HandColors];
  obstacle: WallColors;
  /** The map's light colours, linear. */
  lights?: MapColors;
}

export const RIM_COLOR = new THREE.Color("#8b93a7");
export const RIM_SCALE = 1.08;
/** Instance tints multiplied into the white HDR arrow material. */
export const ARROW_TINT_LIGHT = new THREE.Color(1, 1, 1);
export const ARROW_TINT_DARK = new THREE.Color(0.004, 0.004, 0.006);

const DARK_LUMINANCE = 0.03;
const BRIGHT_LUMINANCE = 0.75;
const PALE_LUMINANCE = 0.3;
const DARK_ARC_PEAK = 0.22;
/** The stage light is dim: white blocks get this much, or they would look grey. No bloom yet. */
const BRIGHT_BODY_LUMINANCE = 1.15;

const DEFAULT_HANDS: [HandColors, HandColors] = [
  {
    body: new THREE.Color("#dc142c"),
    glow: new THREE.Color(2.4, 0.26, 0.42),
    arc: new THREE.Color(2.6, 0.52, 0.72),
    dark: false,
    bright: false,
  },
  {
    body: new THREE.Color("#1864f5"),
    glow: new THREE.Color(0.28, 1.25, 2.8),
    arc: new THREE.Color(0.45, 1.45, 2.8),
    dark: false,
    bright: false,
  },
];

const DEFAULT_WALL: WallColors = { fill: [0.95, 0.09, 0.19], edge: [2.2, 0.25, 0.42] };

/** Map files hold sRGB; the shaders and lights work with linear values. */
export function toLinear(rgb: MapRgb): [number, number, number] {
  const c = new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
  return [c.r, c.g, c.b];
}

function luminance(c: THREE.Color): number {
  return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
}

export function resolveHandColors(rgb: MapRgb | undefined, fallback: HandColors): HandColors {
  if (!rgb) return fallback;
  const body = new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
  const lum = luminance(body);
  const dark = lum < DARK_LUMINANCE;
  const bright = lum > BRIGHT_LUMINANCE;
  // Additive effects of a near-black colour would be invisible, so they turn grey.
  const base = dark ? new THREE.Color(0.35, 0.36, 0.42) : body.clone();
  base.multiplyScalar(1 / Math.max(base.r, base.g, base.b));
  const peak = bright ? 1.7 : 2.6;
  if (bright) body.multiplyScalar(BRIGHT_BODY_LUMINANCE / lum);
  // pale blocks are toned down, or their white arrow would not stand out
  else if (lum > PALE_LUMINANCE && Math.min(body.r, body.g, body.b) > 0.12) body.multiplyScalar(PALE_LUMINANCE / lum);
  return {
    body,
    glow: base.clone().multiplyScalar(peak),
    // a dark hand's arc stays dim, or it would look like the arc of a white hand
    arc: base.multiplyScalar(dark ? DARK_ARC_PEAK : peak),
    dark,
    bright,
  };
}

function linearLights(colors: MapColors): MapColors {
  const out: MapColors = {};
  for (const key of ["envLeft", "envRight", "envLeftBoost", "envRightBoost"] as const) {
    const rgb = colors[key];
    if (rgb) out[key] = toLinear(rgb);
  }
  return out;
}

/** The map's colours for the viewer; anything the map does not set keeps the fixed colour. */
export function resolveViewerColors(colors?: MapColors): ViewerColors {
  const obstacle = colors?.obstacle && toLinear(colors.obstacle);
  return {
    hands: [
      resolveHandColors(colors?.left, DEFAULT_HANDS[0]),
      resolveHandColors(colors?.right, DEFAULT_HANDS[1]),
    ],
    obstacle: obstacle
      ? {
          fill: obstacle,
          edge: [obstacle[0] * 2.3, obstacle[1] * 2.3, obstacle[2] * 2.3],
        }
      : DEFAULT_WALL,
    ...(colors ? { lights: linearLights(colors) } : {}),
  };
}
