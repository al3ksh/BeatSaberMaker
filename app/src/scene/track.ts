/** The track with a stretch of a real map on it, played by two sabers. */
import type { MapSample } from "../types";
import {
  type Rgb,
  type View,
  BACK,
  BLACK,
  WHITE,
  at,
  chance,
  css,
  hit,
  isLight,
  lit,
  mix,
  neon,
  shape,
  spot,
  toRgb,
} from "./draw";
import { type Light, type StageKind, STAGES } from "./stages";

const FAR = 52;
const SPEED = 13;
const CUT_S = 0.34;
const LANE = 0.6;
const HALF = 2 * LANE;
const BLOCK = 0.46;
const NEAR = 0.6 - BACK;
/** The ground around the track, which mirrors the lights. */
const GROUND = -0.6;
const ROWS = [0.75, 1.3, 1.85];
/** Clockwise turn from a downward cut, by the map format's cut direction. */
const TURN = [180, 0, 90, -90, 135, -135, 45, -45].map((a) => (a * Math.PI) / 180);

export interface Scene {
  sample: MapSample;
  colors: { left: string; right: string };
  bpm: number;
  stage: StageKind;
}

const fade = (z: number) => Math.max(0, Math.min(1, (FAR - z) / 18));
const placeOf = ([, , lane, row]: number[]) => [(lane - 1.5) * LANE, ROWS[row] ?? ROWS[1]] as const;

function sky(v: View, w: number, h: number, l: Light) {
  const { g } = v;
  const base = mix(l.left, l.right, 0.5);
  const fill = g.createLinearGradient(0, 0, 0, h);
  const line = Math.max(0.05, Math.min(0.9, v.y / h));
  fill.addColorStop(0, css(mix(BLACK, base, 0.12)));
  fill.addColorStop(line, css(mix(BLACK, base, 0.27)));
  fill.addColorStop(Math.min(1, line + 0.12), css(mix(BLACK, base, 0.14)));
  fill.addColorStop(1, css(BLACK));
  g.fillStyle = fill;
  g.fillRect(0, 0, w, h);
  const beat = hit(l.beat, 1.8);
  lit(g, () => {
    const wide = v.f * 1.15;
    spot(g, v.x - wide * 0.42, v.y, wide, l.left, 0.3 + beat * 0.16, 0.55);
    spot(g, v.x + wide * 0.42, v.y, wide, l.right, 0.3 + beat * 0.16, 0.55);
  });
}

/** Light behind the end of the track; it covers the far tips of everything. */
function horizon(v: View, l: Light) {
  const { g } = v;
  const beat = hit(l.beat, 1.8);
  lit(g, () => {
    spot(g, v.x, v.y, v.f * 2, mix(l.left, l.right, 0.5), 0.2 + beat * 0.08, 0.07);
    spot(g, v.x - v.f * 0.2, v.y, v.f * 0.62, l.left, 0.3 + beat * 0.2, 0.16);
    spot(g, v.x + v.f * 0.2, v.y, v.f * 0.62, l.right, 0.3 + beat * 0.2, 0.16);
    spot(g, v.x, v.y + v.f * 0.012, v.f * 0.16, WHITE, 0.34 + beat * 0.3, 0.42);
  });
}

function floor(v: View, l: Light) {
  const { g } = v;
  const beat = hit(l.beat, 2);
  const corner = (x: number, y: number, z: number) => at(v, x, y, z);
  // The sides make it a solid slab instead of a line in the air.
  for (const side of [-1, 1]) {
    const c = side < 0 ? l.left : l.right;
    g.fillStyle = css(mix(BLACK, c, 0.2 + beat * 0.1));
    shape(g, [
      corner(side * HALF, 0, NEAR),
      corner(side * HALF, 0, FAR),
      corner(side * HALF, -0.2, FAR),
      corner(side * HALF, -0.2, NEAR),
    ]);
  }
  const far = corner(0, 0, FAR);
  const near = corner(0, 0, -1);
  const top = g.createLinearGradient(0, far[1], 0, near[1]);
  const mid = mix(l.left, l.right, 0.5);
  top.addColorStop(0, css(mix(BLACK, mid, 0.42)));
  top.addColorStop(0.12, css(mix(BLACK, mid, 0.15)));
  top.addColorStop(0.5, css(mix(BLACK, mid, 0.05)));
  top.addColorStop(1, css(BLACK));
  g.fillStyle = top;
  shape(g, [
    corner(-HALF, 0, NEAR),
    corner(-HALF, 0, FAR),
    corner(HALF, 0, FAR),
    corner(HALF, 0, NEAR),
  ]);
  lit(g, () => {
    // The rails shine onto the track.
    for (const side of [-1, 1]) {
      const c = side < 0 ? l.left : l.right;
      for (const [to, alpha] of [[0.94, 0.16], [0.8, 0.09], [0.55, 0.05]]) {
        g.globalAlpha = alpha * (0.7 + beat * 0.8);
        g.fillStyle = css(c);
        shape(g, [
          corner(side * HALF, 0, NEAR),
          corner(side * HALF, 0, FAR),
          corner(side * HALF * to, 0, FAR),
          corner(side * HALF * to, 0, NEAR),
        ]);
      }
    }
    for (const x of [-LANE, 0, LANE]) {
      neon(g, corner(x, 0, NEAR), corner(x, 0, FAR), 0.006, WHITE, 0.1);
    }
    const gap = 4;
    for (let z = gap - ((l.time * SPEED) % gap); z < FAR; z += gap) {
      neon(g, corner(-HALF, 0, z), corner(HALF, 0, z), 0.012, WHITE, 0.17 * fade(z));
    }
    neon(g, corner(-HALF, 0, 0), corner(HALF, 0, 0), 0.022, WHITE, 0.75);
    neon(g, corner(-HALF, 0, NEAR), corner(-HALF, 0, FAR), 0.032, l.left, 0.75 + beat * 0.5);
    neon(g, corner(HALF, 0, NEAR), corner(HALF, 0, FAR), 0.032, l.right, 0.75 + beat * 0.5);
  });
}

function wall(v: View, z0: number, z1: number, [, , x, y, w, h]: number[], l: Light) {
  const { g } = v;
  const left = (x - 2) * LANE;
  const right = left + w * LANE;
  const bottom = y * LANE;
  const top = bottom + Math.min(h, 6) * LANE;
  const [back, front] = [z1, z0].map((z) => [
    at(v, left, bottom, z),
    at(v, left, top, z),
    at(v, right, top, z),
    at(v, right, bottom, z),
  ]);
  const c = mix(left + right < 0 ? l.left : l.right, WHITE, 0.25);
  const near = fade(z0);
  lit(g, () => {
    g.fillStyle = css(c);
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) % 4;
      g.globalAlpha = 0.07 * near;
      shape(g, [back[i], back[j], front[j], front[i]]);
      neon(g, front[i], back[i], 0.014, c, 0.38 * near);
      neon(g, back[i], back[j], 0.014, c, 0.3 * near);
      neon(g, front[i], front[j], 0.024, c, 0.85 * near);
    }
  });
}

const box = (g: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) => {
  g.beginPath();
  g.roundRect(x, y, w, h, r);
  g.fill();
};

function note(v: View, z: number, n: number[], l: Light) {
  const { g } = v;
  const [x, y] = placeOf(n);
  const [, hand, , , dir] = n;
  const c = hand ? l.right : l.left;
  const turn = TURN[dir] ?? 0;
  const alpha = fade(z);
  const base = g.getTransform();
  /** Moves to the block's slice this deep and returns its size on screen. */
  const slice = (depth: number, up = 1) => {
    const [px, py, k] = at(v, x, y * up, z + depth);
    g.setTransform(base);
    g.translate(px, py);
    if (up < 0) g.scale(1, -1);
    g.rotate(turn);
    return BLOCK * k;
  };
  const [px, py, k] = at(v, x, y, z);
  lit(g, () => {
    const [fx, fy, fk] = at(v, x, 0, z);
    spot(g, fx, fy, fk * 0.62, c, 0.34 * alpha, 0.32);
    spot(g, px, py, k * 0.66, c, 0.3 * alpha);
  });
  const face = (s: number) => box(g, -s / 2, -s / 2, s, s, s * 0.17);
  // Its mirror image in the track.
  g.globalAlpha = 0.1 * alpha;
  g.fillStyle = css(c);
  face(slice(0, -1));
  g.globalAlpha = alpha;
  for (let i = 5; i > 0; i--) {
    g.fillStyle = css(mix(BLACK, c, 0.3 + (5 - i) * 0.055));
    face(slice(i * 0.066));
  }
  const s = slice(0);
  g.fillStyle = css(mix(c, WHITE, 0.42));
  face(s);
  // Light from above, wherever the block points.
  const [ux, uy] = [-Math.sin(turn) * s * 0.5, -Math.cos(turn) * s * 0.5];
  const shade = g.createLinearGradient(ux, uy, -ux, -uy);
  shade.addColorStop(0, css(mix(c, WHITE, 0.2)));
  shade.addColorStop(0.55, css(c));
  shade.addColorStop(1, css(mix(c, BLACK, 0.3)));
  g.fillStyle = shade;
  const rim = Math.max(0.7, s * 0.035);
  box(g, rim - s / 2, rim - s / 2, s - 2 * rim, s - 2 * rim, s * 0.14);
  const mark = (grow: number) => {
    g.beginPath();
    if (dir < 8) {
      g.moveTo(-s * (0.33 + grow), -s * (0.35 + grow * 0.6));
      g.lineTo(s * (0.33 + grow), -s * (0.35 + grow * 0.6));
      g.lineTo(0, -s * (0.04 - grow));
    } else {
      g.arc(0, 0, s * (0.16 + grow), 0, 7);
    }
    g.fill();
  };
  const dark = isLight(c);
  if (!dark) {
    g.fillStyle = css(WHITE, 0.28);
    mark(0.05);
  }
  g.fillStyle = dark ? css(BLACK) : "#fff";
  mark(0);
  g.setTransform(base);
  g.globalAlpha = 1;
}

/** A block after the cut: two halves that fly apart, their insides still hot. */
function halves(v: View, past: number, n: number[], l: Light) {
  const p = past / CUT_S;
  const { g } = v;
  const [x, y] = placeOf(n);
  const [t, hand, lane, , dir] = n;
  const c = hand ? l.right : l.left;
  const turn = TURN[dir] ?? 0;
  const alpha = Math.min(1, (1 - p) * 1.2);
  const heat = 0.6 * Math.max(0, 1 - p * 1.7);
  const base = g.getTransform();
  for (const side of [-1, 1]) {
    const apart = side * (0.04 + 0.4 * (1 - (1 - p) ** 2));
    const spin = side * p * (0.2 + 0.25 * chance(t + lane + side)) + turn;
    const slice = (depth: number) => {
      const [px, py, k] = at(
        v,
        x + Math.cos(turn) * apart,
        y - Math.sin(turn) * apart * 0.6 - 1.5 * p * p,
        depth - p * 0.7,
      );
      g.setTransform(base);
      g.translate(px, py);
      g.rotate(spin);
      return BLOCK * k;
    };
    const half = (s: number) => box(g, side < 0 ? -s / 2 : 0, -s / 2, s / 2, s, s * 0.08);
    g.globalAlpha = alpha;
    g.fillStyle = css(mix(BLACK, c, 0.34));
    for (let i = 9; i > 0; i--) half(slice(i * 0.037));
    // The inside: one face from the front edge of the cut to the back.
    const edge = (depth: number) => {
      const s = slice(depth);
      const m = g.getTransform();
      return [-1, 1].map((end) => {
        const p2 = m.transformPoint({ x: 0, y: end * s * 0.48 });
        return [p2.x, p2.y];
      });
    };
    const [back, front] = [edge(0.33), edge(0)];
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = css(mix(mix(BLACK, c, 0.55), WHITE, heat * 0.9));
    shape(g, [back[0], back[1], front[1], front[0]]);
    const s = slice(0);
    g.fillStyle = css(mix(c, BLACK, 0.08));
    half(s);
    g.fillStyle = css(mix(c, WHITE, 0.3 + heat * 0.7));
    g.fillRect(side < 0 ? -s * 0.035 : 0, -s * 0.49, s * 0.035, s * 0.98);
    g.setTransform(base);
  }
  g.globalAlpha = 1;
}

/** The flash along the cut and the sparks that leave it. */
function burst(v: View, past: number, n: number[], l: Light) {
  const { g } = v;
  const [x, y] = placeOf(n);
  const [t, hand, lane, , dir] = n;
  const c = hand ? l.right : l.left;
  const turn = TURN[dir] ?? 0;
  const [dx, dy] = [-Math.sin(turn), -Math.cos(turn)];
  const [px, py, k] = at(v, x, y, 0);
  lit(g, () => {
    const q = past / 0.2;
    if (q < 1) {
      const long = 0.4 + 0.5 * (1 - (1 - q) ** 3);
      const thin = 0.045 * (1 - q);
      const ends = [at(v, x - dx * long, y - dy * long, 0), at(v, x + dx * long, y + dy * long, 0)];
      const flat = [-(ends[1][1] - ends[0][1]), ends[1][0] - ends[0][0]];
      const len = Math.hypot(flat[0], flat[1]) || 1;
      for (const [wide, alpha, color] of [[5, 0.22, c], [1, 1, WHITE]] as const) {
        const w = (thin * k * wide) / len;
        g.globalAlpha = alpha * (1 - q * 0.6);
        g.fillStyle = css(color);
        shape(g, [ends[0], [px + flat[0] * w, py + flat[1] * w], ends[1], [px - flat[0] * w, py - flat[1] * w]]);
      }
      spot(g, px, py, k * (0.4 + q * 0.4), c, 0.5 * (1 - q));
      spot(g, px, py, k * 0.24, WHITE, 0.5 * (1 - q) ** 2);
    }
    const p = past / CUT_S;
    for (let i = 0; i < 7; i++) {
      const r = (s: number) => chance(t * 3.1 + lane * 5.3 + i * 1.7 + s * 11.9);
      const life = 0.45 + r(5) * 0.55;
      const u = p / life;
      if (u >= 1) continue;
      const a = (r(1) - 0.5) * 2.3 + turn;
      const speed = 0.7 + r(2) * 1.9;
      const spark = (w: number) => {
        const far = speed * (1 - (1 - w) ** 2);
        return at(v, x - Math.sin(a) * far, y - Math.cos(a) * far - 1.1 * w * w, (r(3) - 0.35) * far);
      };
      neon(g, spark(Math.max(0, u - 0.13)), spark(u), 0.013, i % 3 ? c : WHITE, 1.3 * (1 - u));
    }
  });
}

type Key = readonly [t: number, x: number, y: number];
const paths = new WeakMap<MapSample, [Key[], Key[]]>();

/** Where the tip of each saber is over time: through every note along its cut. */
function sabersOf(sample: MapSample): [Key[], Key[]] {
  const known = paths.get(sample);
  if (known) return known;
  const loop = sample.seconds;
  const made = [0, 1].map((hand): Key[] => {
    const notes = sample.notes.filter((n) => n[1] === hand).sort((a, b) => a[0] - b[0]);
    // Notes at one moment are one swing through their middle.
    const swings: Array<[t: number, x: number, y: number, dir: number]> = [];
    for (let i = 0; i < notes.length; ) {
      const same = notes.filter((n) => Math.abs(n[0] - notes[i][0]) < 0.03);
      const mean = (f: (n: number[]) => number) => same.reduce((s, n) => s + f(n), 0) / same.length;
      swings.push([notes[i][0], mean((n) => placeOf(n)[0]), mean((n) => placeOf(n)[1]), notes[i][4]]);
      i += same.length;
    }
    let down = true;
    const keys = swings.flatMap(([t, x, y, dir], i): Key[] => {
      const turn = TURN[dir] ?? (down ? 0 : Math.PI);
      down = Math.cos(turn) < 0;
      const gap = Math.min(t - (swings[i - 1]?.[0] ?? t - 1), (swings[i + 1]?.[0] ?? t + 1) - t);
      const half = Math.min(0.1, gap * 0.4);
      const [dx, dy] = [-Math.sin(turn) * 0.62, -Math.cos(turn) * 0.62];
      return [[t - half, x - dx, y - dy], [t + half, x + dx, y + dy]];
    });
    if (!keys.length) return [[0, hand ? 0.5 : -0.5, 1.2]];
    const [first, end] = [keys[0], keys[keys.length - 1]];
    return [[end[0] - loop, end[1], end[2]], ...keys, [first[0] + loop, first[1], first[2]]];
  }) as [Key[], Key[]];
  paths.set(sample, made);
  return made;
}

/** Where the saber's tip is at a moment of the loop. */
export function tipAt(sample: MapSample, hand: 0 | 1, time: number): readonly [x: number, y: number] {
  const keys = sabersOf(sample)[hand];
  const t = ((time % sample.seconds) + sample.seconds) % sample.seconds;
  let i = keys.findIndex((k) => k[0] > t);
  if (i < 0) i = keys.length - 1;
  const b = keys[i];
  const a = keys[Math.max(0, i - 1)];
  const p = b[0] > a[0] ? Math.max(0, Math.min(1, (t - a[0]) / (b[0] - a[0]))) : 1;
  // Fast through a note, easy between notes.
  const e = b[0] - a[0] < 0.21 ? p : p * p * (3 - 2 * p);
  return [a[1] + (b[1] - a[1]) * e, a[2] + (b[2] - a[2]) * e];
}

function saber(v: View, sample: MapSample, hand: 0 | 1, l: Light) {
  const { g } = v;
  const c = hand ? l.right : l.left;
  const blade = (t: number) => {
    const [x, y] = tipAt(sample, hand, t);
    const hx = (hand ? 0.5 : -0.5) + x * 0.25;
    const hy = 0.92 + (y - 1.3) * 0.25;
    return [at(v, hx, hy, -0.75), at(v, x + (x - hx) * 0.1, y + (y - hy) * 0.1, 0.12)] as const;
  };
  const [hilt, tip] = blade(l.time);
  const along = (p: number) =>
    [0, 1, 2].map((i) => hilt[i] + (tip[i] - hilt[i]) * p) as unknown as readonly [number, number, number];
  lit(g, () => {
    // Each layer of the trail reaches further back, so it fades without stripes.
    const past = Array.from({ length: 15 }, (_, i) => blade(l.time - i * 0.0075));
    const low = ([h, e]: (typeof past)[number]) => [h[0] + (e[0] - h[0]) * 0.4, h[1] + (e[1] - h[1]) * 0.4];
    g.fillStyle = css(c);
    for (let i = 2; i < past.length; i++) {
      const part = past.slice(0, i + 1);
      g.globalAlpha = 0.042;
      shape(g, [...part.map((b) => b[1]), ...part.map(low).reverse()]);
    }
    neon(g, along(0.17), tip, 0.036, c, 1.35);
    spot(g, tip[0], tip[1], tip[2] * 0.2, c, 0.5);
  });
  const handle = (from: number, to: number, width: number, fill: string) => {
    const [a, b] = [along(from), along(to)];
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    const n = [(-(b[1] - a[1]) / len) * width * a[2], ((b[0] - a[0]) / len) * width * a[2]];
    g.fillStyle = fill;
    shape(g, [[a[0] + n[0], a[1] + n[1]], [b[0] + n[0], b[1] + n[1]], [b[0] - n[0], b[1] - n[1]], [a[0] - n[0], a[1] - n[1]]]);
  };
  handle(-0.1, 0.17, 0.026, "#25222c");
  handle(-0.1, -0.07, 0.03, "#4a4655");
  handle(0.02, 0.04, 0.028, css(mix(c, BLACK, 0.25)));
  handle(0.13, 0.18, 0.033, css(mix(c, WHITE, 0.15)));
}

/** Specks of dust that drift past the player. */
function dust(v: View, l: Light) {
  lit(v.g, () => {
    for (let i = 0; i < 46; i++) {
      const z = (((chance(i + 3) * 34 - l.time * (1.1 + chance(i + 9))) % 34) + 34) % 34;
      const x = (chance(i + 17) - 0.5) * 15;
      const [px, py, k] = at(v, x, 0.1 + chance(i + 29) * 4.6, z);
      const s = Math.min(4, 0.03 * k);
      v.g.globalAlpha = 0.5 * Math.min(1, z / 5) * Math.min(1, (34 - z) / 12);
      v.g.fillStyle = css(mix(x < 0 ? l.left : l.right, WHITE, 0.45));
      v.g.fillRect(px, py, s, s);
    }
  });
}

/** One picture of the stage at this second. */
export function paintScene(v: View, w: number, h: number, time: number, scene: Scene) {
  const { g } = v;
  const { sample } = scene;
  // Fast songs flash on every second beat, or it would flicker.
  const bpm = scene.bpm > 150 ? scene.bpm / 2 : scene.bpm || 120;
  const l: Light = {
    time,
    beat: (time * bpm) / 60,
    left: toRgb(scene.colors.left),
    right: toRgb(scene.colors.right),
  };
  sky(v, w, h, l);
  const stage = STAGES[scene.stage];
  lit(g, () => stage({ ...v, mirror: GROUND }, l));
  // The mirror image sinks into the dark ground.
  const ground = g.createLinearGradient(0, v.y, 0, h);
  ground.addColorStop(0, css(BLACK, 0.28));
  ground.addColorStop(0.5, css(BLACK, 0.6));
  ground.addColorStop(1, css(BLACK, 0.9));
  g.fillStyle = ground;
  g.fillRect(0, v.y, w, h - v.y);
  lit(g, () => stage(v, l));
  horizon(v, l);
  floor(v, l);

  const loop = sample.seconds;
  const ahead = (t: number) => (((t - time) % loop) + loop) % loop;
  const things: Array<[z: number, draw: () => void]> = [];
  for (const o of sample.walls) {
    let start = ahead(o[0]);
    // Still passing by: it began before now.
    if (loop - start < o[1]) start -= loop;
    const z0 = Math.max(NEAR, start * SPEED);
    const z1 = Math.min(FAR, (start + o[1]) * SPEED);
    if (z0 < FAR && z1 > z0) things.push([z0, () => wall(v, z0, z1, o, l)]);
  }
  for (const n of sample.notes) {
    const t = ahead(n[0]);
    const past = loop - t;
    if (past < CUT_S) things.push([-past, () => (halves(v, past, n, l), burst(v, past, n, l))]);
    else if (t * SPEED < FAR) things.push([t * SPEED, () => note(v, t * SPEED, n, l)]);
  }
  things.sort((a, b) => b[0] - a[0]).forEach(([, draw]) => draw());
  dust(v, l);
  saber(v, sample, 0, l);
  saber(v, sample, 1, l);
  g.globalAlpha = 1;
}
