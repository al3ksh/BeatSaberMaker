/** Small drawing tools of the moving stage: a view into the scene, colours and light. */

export type Rgb = readonly [number, number, number];
/** A point on the canvas and how many pixels one metre takes there. */
export type Dot = readonly [x: number, y: number, k: number];

export interface View {
  g: CanvasRenderingContext2D;
  /** Where the track meets the horizon. */
  x: number;
  y: number;
  /** Focal length in pixels. */
  f: number;
  /** Draw what the ground mirrors: everything upside down below this height. */
  mirror?: number;
}

/** The eye: this far behind the line where notes are cut, and this high. */
export const BACK = 3.4;
export const EYE = 2.15;

export function at(v: View, x: number, y: number, z: number): Dot {
  const k = v.f / (z + BACK);
  const up = v.mirror === undefined ? y : 2 * v.mirror - y;
  return [v.x + x * k, v.y + (EYE - up) * k, k];
}

export function toRgb(color: string): Rgb {
  const parts = color.startsWith("#")
    ? [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16))
    : (color.match(/\d+/g) ?? []).map(Number);
  return [parts[0] || 0, parts[1] || 0, parts[2] || 0];
}

export const mix = (a: Rgb, b: Rgb, t: number): Rgb => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];

export const css = (c: Rgb, alpha = 1) =>
  `rgb(${Math.round(c[0])} ${Math.round(c[1])} ${Math.round(c[2])} / ${Math.max(0, Math.min(1, alpha))})`;

export const WHITE: Rgb = [255, 255, 255];
export const BLACK: Rgb = [9, 8, 13];
export const isLight = (c: Rgb) => 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2] > 185;

export function shape(g: CanvasRenderingContext2D, points: ReadonlyArray<readonly number[]>) {
  g.beginPath();
  for (const p of points) g.lineTo(p[0], p[1]);
  g.closePath();
  g.fill();
}

/** Draws light: it adds to what is already there. */
export function lit(g: CanvasRenderingContext2D, draw: () => void) {
  const before = g.globalCompositeOperation;
  g.globalCompositeOperation = "lighter";
  draw();
  g.globalCompositeOperation = before;
  g.globalAlpha = 1;
}

/** From the widest halo to the core: how many times the tube's width, and how strong. */
const LAYERS = [
  [13, 0.018],
  [9.5, 0.022],
  [6.8, 0.03],
  [4.6, 0.042],
  [3, 0.07],
  [1.9, 0.13],
  [1, 0.95],
] as const;

/** A tube of light between two points: a wide faint halo and a bright core. Call inside `lit`. */
export function neon(
  g: CanvasRenderingContext2D,
  a: Dot,
  b: Dot,
  width: number,
  color: Rgb,
  power: number,
) {
  if (power < 0.02) return;
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy);
  if (len < 0.5) return;
  const nx = -dy / len / 2;
  const ny = dx / len / 2;
  const size = width * Math.max(a[2], b[2]);
  for (let i = 0; i < LAYERS.length; i++) {
    const [wide, strength] = LAYERS[i];
    // A thin line needs one soft edge, a wide one needs them all or the steps show.
    if (wide > 1 && size < 6 && i % 2 === 0) continue;
    const alpha = wide > 1 && size < 6 ? strength * 2 : strength;
    const wa = Math.max(0.9, width * a[2]) * wide;
    const wb = Math.max(0.9, width * b[2]) * wide;
    // Far away a halo is thinner than a pixel anyway.
    if (wide > 1 && Math.max(wa, wb) < 2.2) continue;
    g.globalAlpha = Math.min(1, alpha * power);
    g.fillStyle = css(wide === 1 ? mix(color, WHITE, Math.min(0.75, power * 0.5)) : color);
    shape(g, [
      [a[0] + nx * wa, a[1] + ny * wa],
      [b[0] + nx * wb, b[1] + ny * wb],
      [b[0] - nx * wb, b[1] - ny * wb],
      [a[0] - nx * wa, a[1] - ny * wa],
    ]);
  }
}

const spots = new Map<string, HTMLCanvasElement>();

/** A round soft light. Call inside `lit`. */
export function spot(
  g: CanvasRenderingContext2D,
  x: number,
  y: number,
  size: number,
  color: Rgb,
  power: number,
  flat = 1,
) {
  if (power < 0.01 || size < 1) return;
  const key = color.join();
  let sprite = spots.get(key);
  if (!sprite) {
    if (spots.size > 24) spots.clear();
    sprite = document.createElement("canvas");
    sprite.width = sprite.height = 128;
    const s = sprite.getContext("2d");
    if (s) {
      const fill = s.createRadialGradient(64, 64, 0, 64, 64, 64);
      for (const [stop, alpha] of [[0, 1], [0.18, 0.62], [0.42, 0.22], [0.7, 0.055], [1, 0]]) {
        fill.addColorStop(stop, css(color, alpha));
      }
      s.fillStyle = fill;
      s.fillRect(0, 0, 128, 128);
    }
    spots.set(key, sprite);
  }
  g.globalAlpha = Math.min(1, power);
  g.drawImage(sprite, x - size, y - size * flat, size * 2, size * 2 * flat);
}

/** 1 on the beat, falling to 0 before the next one. */
export const hit = (beat: number, sharp = 2.4) => (1 - (((beat % 1) + 1) % 1)) ** sharp;

/** A number between 0 and 1 that is always the same for the same seed. */
export const chance = (seed: number) => (((Math.sin(seed * 127.1) * 43758.5453) % 1) + 1) % 1;
