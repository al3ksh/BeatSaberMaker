/**
 * What stands around the track in the preview. Own, simplified designs that follow the idea of each
 * game background (what it is built of and how it moves), not copies of the game's models.
 */

/** Light types 0-4 of a map, or the constant colour of a hand. */
export type Channel = 0 | 1 | 2 | 3 | 4 | "left" | "right";
export type Vec3 = readonly [number, number, number];

export type Move =
  /** Part of a frame around the track: turns and moves apart with the ring events. */
  | { kind: "ring"; index: number; baseZ: number; gap: number; twist: number; turn: number }
  /** A beam that swings around its foot with the laser speed events. */
  | { kind: "swing"; side: -1 | 1; index: number; amount: number }
  /** Grows from its foot with the light's brightness. */
  | { kind: "grow"; least: number };

export interface Tube {
  a: Vec3;
  b: Vec3;
  /** Radius of the bright core, metres. */
  r: number;
  channel: Channel;
  gain: number;
  /** Seconds this light runs behind its channel, so changes travel away from the player. */
  delay: number;
  move?: Move;
}

/** A dark bar between two points. */
export interface Beam {
  a: Vec3;
  b: Vec3;
  w: number;
  d: number;
  move?: Move;
}

/** A dark standing box. */
export interface Block {
  at: Vec3;
  size: Vec3;
  turn: number;
}

export interface Stage {
  /** The game background it stands for. */
  name: string;
  kind: StageKind;
  tubes: Tube[];
  beams: Beam[];
  blocks: Block[];
  /** Half width of the mirror floor in metres; the track alone is 1.4. */
  mirror: number;
  stars: boolean;
  /** Radius of a big glowing disc on the horizon, 0 for none. */
  disc: number;
}

export type StageKind =
  | "frames"
  | "mirror"
  | "triangle"
  | "strips"
  | "arches"
  | "tunnel"
  | "pyramid"
  | "towers"
  | "curtain"
  | "concert"
  | "city"
  | "peaks"
  | "disc"
  | "collider";

/** The centre of the frames around the track. */
export const RING_Y = 1.7;
class Builder {
  readonly stage: Stage;
  private seed: number;

  constructor(kind: StageKind, seed: number, name: string) {
    this.stage = { name, kind, tubes: [], beams: [], blocks: [], mirror: 1.4, stars: false, disc: 0 };
    this.seed = seed * 7919 + 13;
  }

  /** Repeatable 0..1. */
  chance(): number {
    this.seed = (this.seed * 48271) % 2147483647;
    return this.seed / 2147483647;
  }

  tube(channel: Channel, a: Vec3, b: Vec3, r = 0.03, extra: Partial<Tube> = {}): void {
    this.stage.tubes.push({ a, b, r, channel, gain: 1, delay: 0, ...extra });
  }

  beam(a: Vec3, b: Vec3, w = 0.2, d = 0.3, move?: Move): void {
    this.stage.beams.push({ a, b, w, d, ...(move ? { move } : {}) });
  }

  block(at: Vec3, size: Vec3, turn = 0): void {
    this.stage.blocks.push({ at, size, turn });
  }

  /** Frames of `sides` corners along the track. `lit` is the lit part of every side, 0..1. */
  frames(o: {
    sides: number;
    radius: number;
    count: number;
    baseZ: number;
    gap: number;
    twist?: number;
    turn?: number;
    lit?: number;
    r?: number;
    channel?: Channel;
    start?: number;
    body?: number;
    squash?: number;
    skip?: (ring: number, side: number) => boolean;
  }): void {
    const { sides, radius, count, baseZ, gap, twist = 0, turn = 1, lit = 1, r = 0.035 } = o;
    const start = o.start ?? Math.PI / sides;
    const corner = (k: number, scale = 1): Vec3 => {
      const angle = start + (k * Math.PI * 2) / sides;
      return [Math.sin(angle) * radius * scale, Math.cos(angle) * radius * scale * (o.squash ?? 1), 0];
    };
    for (let i = 0; i < count; i += 1) {
      const move: Move = { kind: "ring", index: i, baseZ, gap, twist, turn };
      for (let k = 0; k < sides; k += 1) {
        const [p, q] = [corner(k), corner(k + 1)];
        const body = o.body ?? 0.22;
        if (body > 0) this.beam(corner(k, 1 + body / radius), corner(k + 1, 1 + body / radius), body, 0.4, move);
        if (o.skip?.(i, k)) continue;
        const cut = (1 - lit) / 2;
        this.tube(o.channel ?? 1, lerp3(p, q, cut), lerp3(p, q, 1 - cut), r, { move, delay: i * 0.022 });
      }
    }
  }

  /** Swinging beams on both sides of the track. */
  lasers(o: { count: number; x: number; z: number; step: number; lean?: number; length?: number; r?: number; amount?: number; y?: number }): void {
    const { count, x, z, step, lean = 0.5, length = 30, r = 0.035, amount = 0.34, y = -0.7 } = o;
    for (let i = 0; i < count; i += 1) {
      for (const side of [-1, 1] as const) {
        const foot: Vec3 = [side * x, y, z - i * step];
        const tip: Vec3 = [side * (x - Math.sin(lean) * length), y + Math.cos(lean) * length, z - i * step - 3];
        this.tube(side < 0 ? 2 : 3, foot, tip, r, { move: { kind: "swing", side, index: i, amount }, delay: i * 0.02 });
        this.block([side * x, y - 0.12, z - i * step], [0.55, 0.35, 0.55]);
      }
    }
  }

  /** A fan of beams far behind the track. */
  fan(o: { count: number; z?: number; spread?: number; tilt?: number; length?: number; r?: number; y?: number }): void {
    const { count, z = -62, spread = 2.4, tilt = 0.17, length = 44, r = 0.07, y = -1.5 } = o;
    for (let i = 0; i < count; i += 1) {
      const k = i - (count - 1) / 2;
      this.tube(0, [k * spread, y, z], [k * spread + Math.sin(k * tilt) * length, y + Math.cos(k * tilt) * length, z], r, {
        delay: Math.abs(k) * 0.03,
      });
    }
  }

  /** The sign on the horizon, driven by the centre light. */
  wings(z = -56, y = 3.4, s = 1): void {
    for (const side of [-1, 1]) {
      this.tube(4, [side * 0.35 * s, y, z], [side * 4.2 * s, y + 1.9 * s, z], 0.07 * s);
      this.tube(4, [side * 1.1 * s, y - 1.1 * s, z], [side * 4.6 * s, y + 0.55 * s, z], 0.045 * s);
    }
  }

  /** Low lights beside the track that run into the distance. */
  runway(x = 2.5, channel: Channel = 4, y = -0.35, dash = 3, gap = 1.2, count = 16): void {
    for (let i = 0; i < count; i += 1) {
      for (const side of [-1, 1]) {
        const z = -1.5 - i * (dash + gap);
        this.tube(channel, [side * x, y, z], [side * x, y, z - dash], 0.018, { delay: i * 0.018, gain: 0.75 });
        this.block([side * (x + 0.45), y - 0.14, z - dash / 2], [1.1, 0.16, dash]);
      }
    }
  }
}

function lerp3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

const BUILD: Record<StageKind, (b: Builder) => void> = {
  /** A long row of dark frames standing on their corners, with slanted lamps outside them. */
  frames(b) {
    b.frames({ sides: 4, radius: 5.1, count: 26, baseZ: -10, gap: 2.4, twist: 0.022, turn: 0.75, start: 0, body: 0.5, skip: () => true });
    for (let i = 0; i < 9; i += 1) {
      const z = -5 - i * 6.2;
      for (const side of [-1, 1]) {
        const own: Channel = side < 0 ? 2 : 3;
        b.tube(i % 2 ? 1 : own, [side * 3.7, 7.1, z], [side * 6.2, 4.6, z], 0.035, { delay: i * 0.025 });
        b.tube(i % 2 ? own : 1, [side * 3.7, -3.7, z], [side * 6.2, -1.2, z], 0.035, { delay: i * 0.025 });
      }
    }
    b.lasers({ count: 4, x: 6.4, z: -20, step: 9, lean: 0.42, r: 0.03, y: -3 });
    b.fan({ count: 6, y: -9 });
    b.wings();
  },

  /** A wide mirror lake with large frames standing in it. */
  mirror(b) {
    b.stage.mirror = 30;
    b.frames({ sides: 4, radius: 8.6, count: 9, baseZ: -13, gap: 6.4, twist: 0.045, lit: 0.9, r: 0.05, body: 0.3 });
    b.lasers({ count: 6, x: 4.4, z: -10, step: 7, lean: 0.24, length: 34 });
    b.fan({ count: 8, spread: 3, tilt: 0.12 });
    for (const side of [-1, 1]) {
      for (let i = 0; i < 3; i += 1) {
        b.tube(4, [side * (6 + i * 3.2), 0.1, -8 - i * 6], [side * (6 + i * 3.2), 0.1, -58], 0.03, { delay: i * 0.05 });
      }
    }
    b.wings(-60, 4.2, 1.2);
  },

  /** A tunnel of triangles. */
  triangle(b) {
    b.frames({ sides: 3, radius: 6.6, count: 13, baseZ: -8, gap: 4.6, twist: 0.0, turn: 1, lit: 0.94, r: 0.045, start: 0 });
    b.frames({ sides: 3, radius: 13, count: 4, baseZ: -20, gap: 11, twist: 0.12, turn: -1, lit: 0.6, r: 0.06, start: Math.PI, body: 0.5 });
    b.lasers({ count: 4, x: 3.9, z: -14, step: 9, lean: 0.12, length: 26 });
    b.fan({ count: 5, tilt: 0.26 });
    b.runway(2.3);
  },

  /** Long light strips over and beside the track with small frames inside. */
  strips(b) {
    b.stage.mirror = 4.6;
    for (const side of [-1, 1]) {
      for (let i = 0; i < 4; i += 1) {
        const angle = 0.35 + i * 0.42;
        const x = side * Math.cos(angle) * 6.2;
        const y = 0.2 + Math.sin(angle) * 5.4;
        for (let k = 0; k < 5; k += 1) {
          const z = -6 - k * 11 - (i % 2) * 5;
          b.tube(side < 0 ? 2 : 3, [x, y, z], [x, y, z - 7.5], 0.04, { delay: k * 0.05 });
          b.beam([x * 1.05, y + 0.12, z + 0.3], [x * 1.05, y + 0.12, z - 7.8], 0.26, 0.14);
        }
      }
    }
    b.frames({ sides: 4, radius: 3.9, count: 9, baseZ: -14, gap: 5, twist: 0.1, lit: 0.3, r: 0.04, start: 0, body: 0.14 });
    b.fan({ count: 6, spread: 3.4, tilt: 0.1 });
    b.wings();
  },

  /** Ribs that rise over the track under the stars. */
  arches(b) {
    b.stage.stars = true;
    b.stage.mirror = 5.5;
    const parts = 9;
    for (let i = 0; i < 12; i += 1) {
      const radius = 5.6 + Math.sin(i * 0.75) * 1.7;
      const z = -7 - i * 4.6;
      const point = (k: number): Vec3 => {
        const angle = (k / parts) * Math.PI;
        return [Math.cos(angle) * radius, -0.6 + Math.sin(angle) * radius * 1.12, z];
      };
      for (let k = 0; k < parts; k += 1) {
        const side = k < parts / 2 - 0.5 ? 3 : k > parts / 2 - 0.5 ? 2 : 1;
        b.beam(point(k), point(k + 1), 0.2, 0.7);
        b.tube(i % 3 === 0 ? 1 : side, lerp3(point(k), point(k + 1), 0.06), lerp3(point(k), point(k + 1), 0.94), 0.035, {
          delay: i * 0.035,
        });
      }
    }
    b.fan({ count: 7, spread: 1.4, tilt: 0.21 });
    b.runway(2.6, 4, -0.3, 1.2, 1.4, 22);
  },

  /** Six-sided tunnel; its lit sides wind around the track. */
  tunnel(b) {
    b.frames({
      sides: 6, radius: 5.4, count: 14, baseZ: -6, gap: 4.2, twist: 0.0, lit: 0.88, r: 0.04, body: 0.3,
      start: 0, skip: (ring, side) => (ring + side) % 3 === 0,
    });
    for (let k = 0; k < 6; k += 1) {
      const angle = (k * Math.PI) / 3;
      const [x, y] = [Math.sin(angle) * 5.5, RING_Y + Math.cos(angle) * 5.5];
      if (y < 0) continue;
      for (let i = 0; i < 6; i += 1) {
        b.tube(x < -0.1 ? 2 : x > 0.1 ? 3 : 4, [x, y, -6 - i * 9], [x, y, -10.5 - i * 9], 0.03, { delay: i * 0.05 });
      }
    }
    b.fan({ count: 6, spread: 1.2, tilt: 0.3 });
    b.runway(2.2);
  },

  /** A pyramid of light on the horizon over a floor of lines. */
  pyramid(b) {
    b.stage.stars = true;
    b.stage.mirror = 26;
    for (let i = 0; i < 9; i += 1) {
      const t = i / 9;
      const half = 17 * (1 - t);
      b.tube(i % 2 ? 1 : 0, [-half, t * 21, -62], [half, t * 21, -62], 0.075, { delay: i * 0.03 });
    }
    b.tube(4, [-18, -0.4, -61.5], [0, 22.5, -61.5], 0.1);
    b.tube(4, [18, -0.4, -61.5], [0, 22.5, -61.5], 0.1);
    for (let i = 0; i < 11; i += 1) {
      const z = -5 - i * 5;
      for (const side of [-1, 1]) {
        b.tube(1, [side * 2.4, 0.02, z], [side * (14 + i), 0.02, z], 0.022, { delay: i * 0.03, gain: 0.8 });
        const x = side * (4.6 + (i % 2) * 2.4);
        b.block([x, 0.6, z - 2.4], [0.9, 1.6, 0.9], 0.78);
        b.tube(side < 0 ? 2 : 3, [x, 1.45, z - 2.4], [x, 2.6 + (i % 3) * 0.9, z - 2.4], 0.05, {
          delay: i * 0.03, move: { kind: "grow", least: 0.3 },
        });
      }
    }
    b.lasers({ count: 3, x: 8, z: -20, step: 13, lean: 0.3, length: 36 });
  },

  /** Columns on both sides; their light edges rise with the music. */
  towers(b) {
    b.stage.mirror = 7;
    for (let i = 0; i < 12; i += 1) {
      for (const side of [-1, 1]) {
        const z = -4.5 - i * 4.8;
        const x = side * (3.9 + (i % 3) * 1.25);
        const h = 3 + b.chance() * 4.4 + i * 0.22;
        const w = 1.05 + b.chance() * 0.5;
        const channel: Channel = i % 3 === 2 ? 1 : side < 0 ? 2 : 3;
        const inner = x - (side * w) / 2 - side * 0.03;
        b.block([x, h / 2 - 0.8, z], [w, h + 1.6, w]);
        for (const edge of [-1, 1]) {
          b.tube(channel, [inner, -0.4, z + (edge * w) / 2], [inner, h, z + (edge * w) / 2], 0.03, {
            delay: i * 0.03, move: { kind: "grow", least: 0.25 },
          });
        }
        b.tube(1, [inner, h + 0.03, z - w / 2], [inner, h + 0.03, z + w / 2], 0.03, { delay: i * 0.03 });
      }
    }
    b.frames({ sides: 4, radius: 10, count: 4, baseZ: -18, gap: 11, twist: 0, turn: 0, lit: 0.7, r: 0.05, body: 0.35 });
    b.fan({ count: 6, spread: 3 });
    b.wings(-58, 5, 1.1);
  },

  /** Two walls woven of crossing beams. */
  curtain(b) {
    b.stage.mirror = 9;
    for (const side of [-1, 1] as const) {
      for (let i = 0; i < 13; i += 1) {
        const z = -5 - i * 4.2;
        const x = side * 5.2;
        b.tube(side < 0 ? 2 : 3, [x, -0.6, z], [x + side * 1.6, 9.5, z - 8.4], 0.032, { delay: i * 0.028 });
        b.tube(i % 2 ? 0 : 1, [x, -0.6, z - 8.4], [x + side * 1.6, 9.5, z], 0.032, { delay: i * 0.028 + 0.03 });
      }
      b.beam([side * 5.2, -0.7, -3], [side * 5.2, -0.7, -62], 0.5, 0.25);
      b.beam([side * 6.9, 9.7, -3], [side * 6.9, 9.7, -66], 0.5, 0.3);
      for (let i = 0; i < 5; i += 1) {
        b.tube(4, [side * 3.4, 9.6, -10 - i * 10], [-side * 1.2, 9.6, -15 - i * 10], 0.035, { delay: i * 0.05 });
      }
    }
    b.fan({ count: 9, spread: 2, tilt: 0.09 });
    b.runway(2.4);
  },

  /** A concert: trusses with fans of searchlights. */
  concert(b) {
    b.stage.mirror = 3.6;
    for (let i = 0; i < 5; i += 1) {
      const z = -9 - i * 10;
      const top = 7.4 + i * 0.5;
      b.beam([-8.5, top, z], [8.5, top, z], 0.45, 0.45);
      for (const side of [-1, 1] as const) {
        b.beam([side * 8.5, -1, z], [side * 8.5, top + 0.2, z], 0.45, 0.45);
        b.tube(1, [side * 1.2, top - 0.3, z], [side * 7.6, top - 0.3, z], 0.035, { delay: i * 0.04 });
        for (const fan of [0, 1, 2]) {
          const lean = 0.16 + fan * 0.3;
          const foot: Vec3 = [side * (5.2 + fan * 0.7), -0.6, z - 3];
          b.tube(side < 0 ? 2 : 3, foot, [foot[0] - side * Math.sin(lean) * 24, foot[1] + Math.cos(lean) * 24, z - 5], 0.034, {
            delay: i * 0.03, move: { kind: "swing", side, index: i * 2 + fan, amount: 0.3 },
          });
        }
        b.block([side * 5.9, -0.85, z - 3], [2.3, 0.5, 0.9]);
      }
    }
    for (let i = 0; i < 9; i += 1) {
      const x = (i - 4) * 3;
      b.block([x, 4.2, -60], [2.6, 7.5 - Math.abs(i - 4) * 0.7, 0.6]);
      b.tube(0, [x, 0.4, -59.4], [x, 7.6 - Math.abs(i - 4) * 0.7, -59.4], 0.1, { delay: Math.abs(i - 4) * 0.035 });
    }
    b.wings(-58.5, 9.6, 0.9);
    b.runway(2.3);
  },

  /** A street of dark houses with lit edges. */
  city(b) {
    b.stage.stars = true;
    b.stage.mirror = 3.4;
    for (let i = 0; i < 11; i += 1) {
      for (const side of [-1, 1]) {
        const z = -5 - i * 5.4;
        const w = 2.6 + b.chance() * 2;
        const h = 3.4 + b.chance() * 6 + i * 0.5;
        const near = 4.1 + b.chance() * 1.1;
        const x = side * (near + w / 2);
        b.block([x, h / 2 - 1.5, z], [w, h + 3, 3.4 + b.chance()]);
        const face = side * (near - 0.03);
        const rows = 2 + Math.floor(b.chance() * 3);
        for (let k = 0; k < rows; k += 1) {
          const y = 0.8 + ((h - 1.4) * (k + b.chance() * 0.6)) / rows;
          b.tube(k % 2 ? 1 : side < 0 ? 2 : 3, [face, y, z - 1.3], [face, y, z + 1.3], 0.03, { delay: i * 0.03 });
        }
        b.tube(side < 0 ? 2 : 3, [face, -0.6, z + 1.75], [face, h, z + 1.75], 0.028, { delay: i * 0.03 });
      }
    }
    for (let i = 0; i < 12; i += 1) {
      const x = (i - 5.5) * 5 + b.chance() * 2;
      const h = 7 + b.chance() * 13;
      b.block([x, h / 2 - 2, -72], [3.6, h + 4, 3]);
      b.tube(0, [x, 0, -70], [x, h - 1, -70], 0.06, { delay: b.chance() * 0.2 });
    }
    b.lasers({ count: 3, x: 3.7, z: -18, step: 14, lean: 0.2, length: 34 });
    b.wings(-64, 7, 1.1);
    b.runway(2.4);
  },

  /** Mountains with a lit ridge. */
  peaks(b) {
    b.stage.stars = true;
    b.stage.mirror = 3.2;
    for (let i = 0; i < 9; i += 1) {
      for (const side of [-1, 1]) {
        const z = -7 - i * 6;
        const x = side * (6.4 + b.chance() * 3 + i * 0.7);
        const h = 3.2 + b.chance() * 4.6 + i * 0.6;
        const w = 3 + b.chance() * 1.6;
        const channel: Channel = i % 3 === 1 ? 1 : side < 0 ? 2 : 3;
        const top: Vec3 = [x, h, z];
        const delay = i * 0.035;
        for (const foot of [[x - side * w, -1, z], [x + side * w, -1, z]] as Vec3[]) {
          b.tube(channel, foot, top, 0.034, { delay });
          b.beam([foot[0], foot[1], z - 0.45], [top[0], top[1], z - 0.45], 0.42, 0.5);
        }
      }
    }
    b.fan({ count: 9, spread: 2.2, tilt: 0.16, length: 38 });
    b.lasers({ count: 4, x: 4, z: -13, step: 9, lean: 0.36, length: 26 });
    b.wings(-58, 5.4, 1.2);
    b.runway(2.4);
  },

  /** A great disc over dark water, with columns of light in front of it. */
  disc(b) {
    b.stage.stars = true;
    b.stage.mirror = 34;
    b.stage.disc = 11;
    for (let i = 0; i < 14; i += 1) {
      const side = i % 2 ? 1 : -1;
      const x = side * (4.6 + b.chance() * 9);
      const z = -8 - i * 3.6;
      const h = 4 + b.chance() * 8;
      b.beam([x, -1, z], [x, h + 0.4, z - 0.15], 0.34, 0.34);
      b.tube(i % 4 === 0 ? 1 : side < 0 ? 2 : 3, [x, 0.1, z + 0.2], [x, h, z + 0.2], 0.045, {
        delay: i * 0.02, move: { kind: "grow", least: 0.35 },
      });
    }
    b.lasers({ count: 3, x: 6.5, z: -22, step: 11, lean: 0.4, length: 34 });
    for (let i = 0; i < 7; i += 1) {
      b.tube(1, [-9 + i * 0.7, 0.03, -26 - i * 4.5], [9 - i * 0.7, 0.03, -26 - i * 4.5], 0.03, { delay: i * 0.05, gain: 0.8 });
    }
  },

  /** Great round frames like a machine around the track. */
  collider(b) {
    b.frames({ sides: 16, radius: 6, count: 8, baseZ: -9, gap: 6.4, twist: 0.1, lit: 0.8, r: 0.04, body: 0.4, skip: (_, side) => side % 4 === 3 });
    b.frames({ sides: 8, radius: 11, count: 4, baseZ: -15, gap: 12, twist: 0.2, turn: -1, lit: 0.5, r: 0.06, body: 0.6 });
    for (let k = 0; k < 5; k += 1) {
      const angle = -1.2 + k * 0.6;
      const [x, y] = [Math.sin(angle) * 7, RING_Y + Math.cos(angle) * 7];
      for (let i = 0; i < 5; i += 1) {
        b.tube(x < -0.1 ? 2 : x > 0.1 ? 3 : 4, [x, y, -7 - i * 11], [x, y, -13 - i * 11], 0.035, { delay: i * 0.05 });
      }
    }
    b.fan({ count: 8, spread: 0.6, tilt: 0.35 });
    b.runway(2.3);
  },
};

const KINDS: Record<StageKind, string> = {
  frames: "Default DefaultEnvironmentV2 Dragons TheSecond",
  mirror: "BigMirror Queen",
  triangle: "Triangle KDA CrabRave",
  strips: "Nice BTS Dragons2",
  arches: "Origins Interscope",
  tunnel: "Kaleidoscope LinkinPark LinkinPark2 Grid Prism",
  pyramid: "DaftPunk",
  towers: "Timbaland Monstercat RockMixtape HipHop Monstercat2 HipHopMixtape2",
  curtain: "Weave Lattice",
  concert: "Panic Panic2 Skrillex TheWeeknd EDM TheRollingStones Lizzo Coldplay Britney Metallica Prodigy RockMixtape2",
  city: "GreenDay Gaga GreenDayGrenade",
  peaks: "Rocket Pyro FitBeat GlassDesert",
  disc: "Billie Halloween Halloween2 Halloween2026",
  collider: "Collider",
};

const BY_ENVIRONMENT = new Map<string, StageKind>(
  Object.entries(KINDS).flatMap(([kind, names]) =>
    names.split(" ").map((name) => [`${name}Environment`, kind as StageKind] as const),
  ),
);

/** The stage for a game background; the first one for a background we do not know. */
export function stageKindOf(environment?: string | null): StageKind {
  return BY_ENVIRONMENT.get(environment ?? "") ?? "frames";
}

export const STAGE_KINDS = Object.keys(BUILD) as StageKind[];

/** Everything around the track for one game background. The same name always gives the same stage. */
export function buildStage(environment?: string | null, kind: StageKind = stageKindOf(environment)): Stage {
  let seed = 0;
  for (const c of environment ?? "") seed = (seed * 31 + c.charCodeAt(0)) % 9973;
  const b = new Builder(kind, seed, environment ?? kind);
  // the edges of the track wear the colours of the hands
  b.tube("left", [-1.36, 0.02, -4.6], [-1.36, 0.02, -78], 0.008, { gain: 0.45 });
  b.tube("right", [1.36, 0.02, -4.6], [1.36, 0.02, -78], 0.008, { gain: 0.45 });
  BUILD[kind](b);
  return b.stage;
}
