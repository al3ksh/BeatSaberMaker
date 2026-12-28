import { css, mix, toRgb, WHITE } from "../scene/draw";
import type { MapSample } from "../types";

const W = 1280;
const H = 720;
const SIZE = 176;
const TURN = [180, 0, 90, -90, 135, -135, 45, -45];
const cache = new Map<string, string>();

/** A picture for a song without one: its own first notes across a cut in the map's two colours. */
export function blockCover(
  sample: MapSample,
  colors: { left: string; right: string },
): string | null {
  if (typeof ResizeObserver === "undefined") return null;
  const notes = sample.notes.slice(0, 13);
  const key = `${colors.left}${colors.right}${notes.join()}`;
  const known = cache.get(key);
  if (known) return known;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext("2d");
  if (!g) return null;
  const [left, right] = [toRgb(colors.left), toRgb(colors.right)];
  const half = (points: number[][], color: typeof left) => {
    const fill = g.createLinearGradient(0, 0, 0, H);
    fill.addColorStop(0, css(mix(color, WHITE, 0.08)));
    fill.addColorStop(1, css(mix(color, [0, 0, 0], 0.18)));
    g.fillStyle = fill;
    g.beginPath();
    points.forEach(([x, y]) => g.lineTo(x, y));
    g.fill();
  };
  half([[0, 0], [887, 0], [513, H], [0, H]], left);
  half([[887, 0], [W, 0], [W, H], [513, H]], right);
  const seen = new Set<string>();
  notes.forEach(([, , , row, dir], i) => {
    const column = i % 7;
    const place = `${column}:${row}`;
    if (seen.has(place)) return;
    seen.add(place);
    const x = 90 + column * 186;
    const y = 610 - row * 250 - (column % 2) * 34;
    const onLeft = x - 700 + (y - 360) * 0.52 < 0;
    g.save();
    g.translate(x, y);
    g.rotate(((TURN[dir] ?? 0) * Math.PI) / 180);
    g.fillStyle = "rgb(0 0 0 / 0.17)";
    g.beginPath();
    g.roundRect(-SIZE / 2, -SIZE / 2, SIZE, SIZE, 30);
    g.fill();
    g.fillStyle = css(onLeft ? right : left);
    g.beginPath();
    if (dir < 8) {
      g.moveTo(-54, -58);
      g.lineTo(54, -58);
      g.lineTo(0, -8);
    } else {
      g.arc(0, 0, 28, 0, 7);
    }
    g.fill();
    g.restore();
  });
  const url = canvas.toDataURL("image/jpeg", 0.9);
  if (cache.size > 40) cache.clear();
  cache.set(key, url);
  return url;
}
