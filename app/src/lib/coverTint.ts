import type { CSSProperties } from "react";
import { blackBars } from "./picture";

const SIZE = 32;
const HUES = 18;
type Look = { hue: [number, number] | null; bars: number };
const PLAIN: Look = { hue: null, bars: 0 };
const cache = new Map<string, Promise<Look>>();

function toHsl(r: number, g: number, b: number): [number, number, number] {
  const max = Math.max(r, g, b) / 255;
  const min = Math.min(r, g, b) / 255;
  const d = max - min;
  const l = (max + min) / 2;
  if (!d) return [0, 0, l];
  const [x, y, z] = [r, g, b].map((v) => v / 255);
  const h = max === x ? ((y - z) / d + 6) % 6 : max === y ? (z - x) / d + 2 : (x - y) / d + 4;
  return [h * 60, d / (1 - Math.abs(2 * l - 1)), l];
}

const isMuddy = (hue: number) => hue > 6 && hue < 80;

/** The colour a picture is remembered by, as [hue, strength 0..1]; null when it is grey. */
export function mainHue(pixels: ArrayLike<number>): [number, number] | null {
  const bins = Array.from({ length: HUES }, () => ({ weight: 0, x: 0, y: 0 }));
  let total = 0;
  for (let i = 0; i < pixels.length; i += 4) {
    const chroma =
      (Math.max(pixels[i], pixels[i + 1], pixels[i + 2]) -
        Math.min(pixels[i], pixels[i + 1], pixels[i + 2])) /
      255;
    total += 1;
    if (chroma < 0.08) continue;
    const [h] = toHsl(pixels[i], pixels[i + 1], pixels[i + 2]);
    const bin = bins[Math.floor((h / 360) * HUES) % HUES];
    // Dark orange and yellow turn to mud, so another colour of the cover goes first.
    const w = Math.sqrt(chroma) * (isMuddy(h) ? 0.3 : 1);
    bin.weight += w;
    bin.x += w * Math.cos((h * Math.PI) / 180);
    bin.y += w * Math.sin((h * Math.PI) / 180);
  }
  // Neighbours count too, or a colour on the edge of two bins would lose to a smaller one.
  const near = bins.map((b, i) => {
    const others = [bins[(i + 1) % HUES], bins[(i + HUES - 1) % HUES]];
    return b.weight + 0.5 * (others[0].weight + others[1].weight);
  });
  const best = bins[near.indexOf(Math.max(...near))];
  const strength = total ? best.weight / total : 0;
  if (strength < 0.02) return null;
  const hue = (Math.atan2(best.y, best.x) * 180) / Math.PI;
  return [Math.round((hue + 360) % 360), Math.min(1, strength / 0.2)];
}

function readPicture(src: string): Promise<Look> {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onerror = () => resolve(PLAIN);
    img.onload = () => {
      try {
        const canvas = document.createElement("canvas");
        canvas.width = SIZE;
        canvas.height = SIZE * 2;
        const g = canvas.getContext("2d", { willReadFrequently: true });
        if (!g) return resolve(PLAIN);
        g.drawImage(img, 0, 0, SIZE, SIZE * 2);
        const { data } = g.getImageData(0, 0, SIZE, SIZE * 2);
        resolve({ hue: mainHue(data), bars: blackBars(data, SIZE, SIZE * 2) });
      } catch {
        resolve(PLAIN);
      }
    };
    img.src = src;
  });
}

function look(src: string): Promise<Look> {
  let known = cache.get(src);
  if (!known) {
    if (cache.size > 60) cache.clear();
    known = readPicture(src);
    cache.set(src, known);
  }
  return known;
}

/** The black bars of a picture, as a part of its height at the top and at the bottom. */
export const coverBars = async (src: string) => (await look(src)).bars;

/** Dark surface colours for the panel around a cover; empty keeps the usual ones. */
export async function coverTint(src: string): Promise<CSSProperties> {
  return surfaces((await look(src)).hue);
}

/** The same for a map without a cover, from its left saber colour, e.g. rgb(1,2,3). */
export function saberTint(color: string): CSSProperties {
  const rgb = color.startsWith("#")
    ? [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16))
    : (color.match(/\d+/g) ?? []).map(Number);
  return surfaces(mainHue([...rgb, 255]));
}

function surfaces(found: [number, number] | null): CSSProperties {
  if (!found) return {};
  const [hue, strength] = found;
  const tone = (sat: number, light: number) => `hsl(${hue} ${Math.round(sat * (0.5 + strength / 2) * (isMuddy(hue) ? 0.5 : 1))}% ${light}%)`;
  return {
    "--side": tone(38, 14),
    "--hover": tone(30, 20),
    "--lift": tone(28, 24),
    "--line": tone(24, 29),
    "--dim": tone(22, 74),
  } as CSSProperties;
}
