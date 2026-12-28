import { useEffect, useRef } from "react";
import type { MapSample } from "../types";
import type { SaberColors } from "./layout";

const FAR = 46;
const SPEED = 13;
/** The eye: this far behind the line where notes are cut, and this high. */
const BACK = 3.4;
const EYE = 2.15;
const CUT_S = 0.32;
const LANE = 0.6;
const ROWS = [0.75, 1.3, 1.85];
/** Clockwise turn from a downward cut, by the map format's cut direction. */
const TURN = [180, 0, 90, -90, 135, -135, 45, -45].map((a) => (a * Math.PI) / 180);

type View = { g: CanvasRenderingContext2D; x: number; y: number; f: number };

const at = (v: View, x: number, y: number, z: number) => {
  const k = v.f / (z + BACK);
  return [v.x + x * k, v.y + (EYE - y) * k, k] as const;
};

const fade = (z: number) => Math.max(0, Math.min(1, (FAR - z) / 16));

function floor(v: View, now: number) {
  const { g } = v;
  const near = 0.6 - BACK;
  const line = (x0: number, z0: number, x1: number, z1: number, alpha: number) => {
    const [a, b] = at(v, x0, 0, z0);
    const [c, d] = at(v, x1, 0, z1);
    g.globalAlpha = alpha;
    g.beginPath();
    g.moveTo(a, b);
    g.lineTo(c, d);
    g.stroke();
  };
  const corners = [
    at(v, -2 * LANE, 0, near),
    at(v, -2 * LANE, 0, FAR),
    at(v, 2 * LANE, 0, FAR),
    at(v, 2 * LANE, 0, near),
  ];
  g.globalAlpha = 1;
  g.fillStyle = "#1c1a22";
  g.beginPath();
  corners.forEach(([x, y]) => g.lineTo(x, y));
  g.fill();
  g.strokeStyle = "#aca7b9";
  g.lineWidth = 1;
  for (let i = -2; i <= 2; i++) line(i * LANE, near, i * LANE, FAR, Math.abs(i) === 2 ? 0.5 : 0.14);
  const gap = 4;
  for (let z = gap - ((now * SPEED) % gap); z < FAR; z += gap) {
    line(-2 * LANE, z, 2 * LANE, z, 0.22 * fade(z));
  }
  g.lineWidth = 2;
  line(-2 * LANE, 0, 2 * LANE, 0, 0.7);
}

function wall(v: View, z0: number, z1: number, [, , x, y, w, h]: number[]) {
  const { g } = v;
  const left = (x - 2) * LANE;
  const right = left + w * LANE;
  const bottom = y * LANE;
  const top = bottom + Math.min(h, 6) * LANE;
  const box = [z1, z0].map((z) => [
    at(v, left, bottom, z),
    at(v, left, top, z),
    at(v, right, top, z),
    at(v, right, bottom, z),
  ]);
  const path = (points: ReadonlyArray<readonly number[]>) => {
    g.beginPath();
    points.forEach(([px, py]) => g.lineTo(px, py));
    g.closePath();
  };
  const [back, front] = box;
  g.fillStyle = g.strokeStyle = "#f3f1f7";
  g.lineWidth = 1;
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    path([back[i], back[j], front[j], front[i]]);
    g.globalAlpha = 0.05 * fade(z0);
    g.fill();
    g.globalAlpha = 0.3 * fade(z0);
    g.stroke();
  }
  path(front);
  g.stroke();
}

function note(v: View, z: number, cut: number, [, hand, lane, row, dir]: number[], c: SaberColors) {
  const { g } = v;
  const x = (lane - 1.5) * LANE;
  const y = ROWS[row] ?? ROWS[1];
  const color = hand ? c.right : c.left;
  const turn = TURN[dir] ?? 0;
  const base = g.getTransform();
  /** Moves to the block's slice this deep and returns its size on screen. */
  const block = (depth: number, fill: string) => {
    const [px, py, k] = at(v, x, y, z + depth * (1 - cut));
    const s = 0.46 * k * (1 - cut);
    g.setTransform(base);
    g.translate(px, py);
    g.rotate(turn);
    g.fillStyle = fill;
    return s;
  };
  const alpha = fade(z);
  // Uncut it is one block; a cut block is two halves that drift apart and shrink away.
  const halves = cut > 0 ? [-1, 1] : [0];
  for (const side of halves) {
    const face = (s: number) => {
      g.beginPath();
      if (side) g.roundRect((side < 0 ? -s / 2 : 0) + side * cut * 0.3 * v.f / BACK, -s / 2, s / 2, s, s * 0.12);
      else g.roundRect(-s / 2, -s / 2, s, s, s * 0.16);
      g.fill();
    };
    for (let i = 5; i > 0; i--) {
      const s = block(i * 0.07, color);
      g.globalAlpha = alpha;
      face(s);
      g.fillStyle = "rgb(20 18 25 / 0.5)";
      face(s);
    }
    const s = block(0, color);
    g.globalAlpha = alpha;
    face(s);
    if (!side) {
      // White reads on every colour but white itself.
      g.fillStyle = isLight(color) ? "#1c1a22" : "#ffffff";
      g.beginPath();
      if (dir < 8) {
        g.moveTo(-s * 0.33, -s * 0.34);
        g.lineTo(s * 0.33, -s * 0.34);
        g.lineTo(0, -s * 0.06);
      } else {
        g.arc(0, 0, s * 0.17, 0, 7);
      }
      g.fill();
    }
    g.setTransform(base);
  }
}

function isLight(color: string): boolean {
  const [r, g, b] = color.startsWith("#")
    ? [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16))
    : (color.match(/\d+/g) ?? []).map(Number);
  return 0.3 * r + 0.59 * g + 0.11 * b > 185;
}

function paint(v: View, now: number, sample: MapSample, colors: SaberColors) {
  floor(v, now);
  const loop = sample.seconds;
  const ahead = (t: number) => (((t - now) % loop) + loop) % loop;
  const things: Array<[z: number, draw: () => void]> = [];
  for (const w of sample.walls) {
    let start = ahead(w[0]);
    // Still passing by: it began before now.
    if (loop - start < w[1]) start -= loop;
    const z0 = Math.max(0.6 - BACK, start * SPEED);
    const z1 = Math.min(FAR, (start + w[1]) * SPEED);
    if (z0 < FAR && z1 > z0) things.push([z0, () => wall(v, z0, z1, w)]);
  }
  for (const n of sample.notes) {
    const t = ahead(n[0]);
    const past = loop - t;
    if (past < CUT_S) things.push([0, () => note(v, 0, past / CUT_S, n, colors)]);
    else if (t * SPEED < FAR) things.push([t * SPEED, () => note(v, t * SPEED, 0, n, colors)]);
  }
  things.sort((a, b) => b[0] - a[0]).forEach(([, draw]) => draw());
  v.g.globalAlpha = 1;
}

/** The notes of a map coming down the track, as the player sees them. */
export function Playfield({ sample, colors }: { sample: MapSample; colors: SaberColors }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const clock = useRef(0);
  useEffect(() => {
    const canvas = ref.current;
    const g = typeof ResizeObserver === "undefined" ? null : canvas?.getContext("2d");
    if (!canvas || !g) return;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)");
    let frame = 0;
    let last = 0;

    const draw = () => {
      const ratio = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (!w || !h) return;
      if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
        canvas.width = Math.round(w * ratio);
        canvas.height = Math.round(h * ratio);
      }
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      g.clearRect(0, 0, w, h);
      paint({ g, x: w / 2, y: h * 0.1, f: Math.min(h * 1.4, w * 0.95) }, clock.current, sample, colors);
    };
    const tick = (ms: number) => {
      if (last) clock.current += Math.min(0.1, (ms - last) / 1000);
      last = ms;
      draw();
      frame = requestAnimationFrame(tick);
    };
    // Nothing moves while the window is in the background: the PC may be running the game.
    const update = () => {
      cancelAnimationFrame(frame);
      last = 0;
      draw();
      if (!still.matches && !document.hidden && document.hasFocus() && canvas.clientWidth) {
        frame = requestAnimationFrame(tick);
      }
    };

    const observer = new ResizeObserver(update);
    observer.observe(canvas);
    window.addEventListener("focus", update);
    window.addEventListener("blur", update);
    document.addEventListener("visibilitychange", update);
    still.addEventListener("change", update);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("focus", update);
      window.removeEventListener("blur", update);
      document.removeEventListener("visibilitychange", update);
      still.removeEventListener("change", update);
    };
  }, [sample, colors.left, colors.right]);
  return <canvas ref={ref} className="playfield" aria-hidden="true" />;
}
