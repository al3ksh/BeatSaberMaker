/** What stands around the track. Own designs, one family per kind of game background. */
import { type Rgb, type View, BLACK, at, chance, css, hit, mix, neon, shape } from "./draw";

export type StageKind = "rings" | "peaks" | "tunnel" | "beams" | "towers";

const KINDS: Record<StageKind, string> = {
  rings: "Default BigMirror Nice Triangle Dragons Dragons2 KDA Gaga GreenDay CrabRave TheSecond GreenDayGrenade",
  peaks: "Origins Pyro Rocket Halloween Billie FitBeat GlassDesert Halloween2 Halloween2026",
  tunnel: "Kaleidoscope DaftPunk Lattice Collider Interscope BTS Timbaland Grid Prism",
  beams:
    "Panic Panic2 Skrillex TheWeeknd EDM Queen TheRollingStones Lizzo LinkinPark LinkinPark2 Coldplay Britney Metallica Prodigy RockMixtape2",
  towers: "Weave Monstercat RockMixtape HipHop Monstercat2 HipHopMixtape2",
};

const BY_ENVIRONMENT = new Map<string, StageKind>(
  Object.entries(KINDS).flatMap(([kind, names]) =>
    names.split(" ").map((name) => [`${name}Environment`, kind as StageKind] as const),
  ),
);

/** The stage for a game background; rings, as in the first one, for a background we do not know. */
export function stageOf(environment?: string | null): StageKind {
  return BY_ENVIRONMENT.get(environment ?? "") ?? "rings";
}

export interface Light {
  time: number;
  /** Beats since the start. */
  beat: number;
  left: Rgb;
  right: Rgb;
}

const FAR = 78;
const fog = (z: number) => Math.max(0, Math.min(1, (FAR - z) / 52)) ** 1.4;

/** Leaning lamps on both sides; the beat runs along them away from the player. */
function lamps(v: View, l: Light, out = 2.7) {
  for (let i = 11; i >= 0; i--) {
    const z = 0.6 + i * 4;
    const power = (0.1 + 1.25 * hit(l.beat - i * 0.09)) * fog(z);
    for (const side of [-1, 1]) {
      const c = side < 0 ? l.left : l.right;
      neon(v.g, at(v, side * out, -0.3, z), at(v, side * (out + 0.9), 3.1, z), 0.075, c, power);
    }
  }
}

function rings(v: View, l: Light) {
  const bar = l.beat / 4;
  for (let i = 13; i >= 0; i--) {
    const z = 7 + i * 5;
    // Every bar the rings turn an eighth, one after another.
    const own = bar - i * 0.035;
    const step = Math.floor(own);
    const turn = (step + 1 - (1 - Math.min(1, (own - step) * 2.2)) ** 3) * (Math.PI / 4) + i * 0.05;
    const power = (0.16 + 0.95 * hit(l.beat - i * 0.07, 2)) * fog(z);
    const r = 5.3;
    const corner = (j: number) => {
      const a = turn + (j * Math.PI) / 2;
      return at(v, Math.sin(a) * r, 1.7 + Math.cos(a) * r, z);
    };
    for (let j = 0; j < 4; j++) {
      neon(v.g, corner(j), corner(j + 1), 0.1, (i + j) % 2 ? l.right : l.left, power);
    }
  }
  lamps(v, l);
}

const PEAKS = Array.from({ length: 16 }, (_, i) => {
  const side = i % 2 ? 1 : -1;
  const row = Math.floor(i / 2);
  return {
    side,
    z: 9 + row * 7.5,
    x: side * (6.6 + chance(i + 1) * 4 + row * 0.9),
    h: 3.4 + chance(i + 40) * 4.4 + row * 0.55,
    w: 3 + chance(i + 80) * 1.8 + row * 0.25,
  };
}).sort((a, b) => b.z - a.z);

/** Glass mountains with a lit ridge. */
function peaks(v: View, l: Light) {
  const { g } = v;
  for (const p of PEAKS) {
    const c = p.side < 0 ? l.left : l.right;
    const near = fog(p.z);
    const power = (0.18 + 0.95 * hit(l.beat / 2 - p.z * 0.012, 2)) * near;
    const top = at(v, p.x, p.h, p.z + p.w * 0.4);
    const a = at(v, p.x - p.w, -0.6, p.z + p.w * 0.4);
    const b = at(v, p.x + p.w, -0.6, p.z + p.w * 0.4);
    const ridge = at(v, p.x - p.side * p.w * 0.35, -0.6, p.z - p.w * 0.6);
    g.globalCompositeOperation = "source-over";
    const inner = p.side < 0 ? b : a;
    const outer = p.side < 0 ? a : b;
    g.globalAlpha = near * (v.mirror === undefined ? 1 : 0.4);
    g.fillStyle = css(mix(BLACK, c, 0.05 + power * 0.05));
    shape(g, [top, outer, ridge]);
    g.fillStyle = css(mix(BLACK, c, 0.16 + power * 0.22));
    shape(g, [top, ridge, inner]);
    g.globalCompositeOperation = "lighter";
    neon(g, top, ridge, 0.055, c, power);
    neon(g, top, inner, 0.045, c, power * 0.7);
  }
  lamps(v, l);
}

/** Six-sided frames around the player; light runs through them. */
function tunnel(v: View, l: Light) {
  const N = 6;
  const corner = (i: number, z: number) => {
    const a = (i / N) * Math.PI * 2 + Math.PI / 6;
    return at(v, Math.sin(a) * 5, 1.5 + Math.cos(a) * 4.1, z);
  };
  const side = (i: number) => (Math.sin(((i + 0.5) / N) * Math.PI * 2 + Math.PI / 6) < 0 ? l.left : l.right);
  for (let r = 14; r >= 0; r--) {
    const z = 2.4 + r * 4.4;
    const power = (0.1 + 1.15 * hit(l.beat - r * 0.075, 2.2)) * fog(z);
    for (let i = 0; i < N; i++) {
      const c = side(i);
      neon(v.g, corner(i, z), corner(i + 1, z), 0.085, c, power);
      if (r < 13 && (r + i) % 2) neon(v.g, corner(i, z), corner(i, z + 4.4), 0.03, c, 0.32 * fog(z));
    }
  }
}

/** Searchlights from both sides that sway over the track, as at a concert. */
function beams(v: View, l: Light) {
  for (let i = 6; i >= 0; i--) {
    const z = 5 + i * 7;
    for (const side of [-1, 1]) {
      const c = (i % 2 ? side > 0 : side < 0) ? l.left : l.right;
      const sway = Math.sin(l.time * 0.55 + i * 0.7 + (side > 0 ? 1.3 : 0)) * 0.5;
      const power = (0.2 + 0.75 * hit(l.beat / 2 + (i % 2) * 0.5, 1.6)) * fog(z);
      for (const fan of [-0.34, 0, 0.34]) {
        const a = -side * 0.42 + sway + fan;
        let from = at(v, side * 4.6, -0.5, z);
        // The beam gets thinner in the air.
        for (let s = 1; s <= 4; s++) {
          const to = at(v, side * 4.6 + Math.sin(a) * s * 3.4, -0.5 + Math.cos(a) * s * 3.4, z);
          neon(v.g, from, to, 0.06, c, power * (1.05 - s * 0.24));
          from = to;
        }
      }
    }
  }
  lamps(v, l);
}

/** Columns that jump like an equalizer. */
function towers(v: View, l: Light) {
  const { g } = v;
  for (let i = 12; i >= 0; i--) {
    const z = 2.5 + i * 4.6;
    const near = fog(z);
    for (const side of [-1, 1]) {
      const c = side < 0 ? l.left : l.right;
      const jump = hit(l.beat - chance(i + 7) * 0.5, 1.7);
      const h = 1.1 + chance(i * 2 + (side > 0 ? 1 : 0)) * 2.4 + jump * (1 + chance(i + 30) * 2.2);
      const x = side * (4.1 + (i % 3) * 1.15);
      const w = 0.85;
      const [a, b] = [x - (side * w) / 2, x + (side * w) / 2];
      const front = [at(v, a, -0.6, z), at(v, a, h, z), at(v, b, h, z), at(v, b, -0.6, z)];
      const inner = [front[0], front[1], at(v, a, h, z + w), at(v, a, -0.6, z + w)];
      g.globalCompositeOperation = "source-over";
      g.globalAlpha = near * (v.mirror === undefined ? 1 : 0.4);
      g.fillStyle = css(mix(BLACK, c, 0.1 + jump * 0.12));
      shape(g, front);
      g.fillStyle = css(mix(BLACK, c, 0.24 + jump * 0.3));
      shape(g, inner);
      g.globalCompositeOperation = "lighter";
      const power = (0.22 + jump * 0.95) * near;
      neon(g, front[0], front[1], 0.05, c, power);
      neon(g, front[1], front[2], 0.06, c, power);
      neon(g, inner[1], inner[2], 0.05, c, power * 0.8);
    }
  }
}

/** Call inside `lit`. */
export const STAGES: Record<StageKind, (v: View, l: Light) => void> = {
  rings,
  peaks,
  tunnel,
  beams,
  towers,
};
