import { describe, expect, it } from "vitest";
import { customColors, parseCustom, pickColors, tooAlike } from "./coverColors";

type Part = [count: number, rgb: [number, number, number]];
const fill = (...parts: Part[]) =>
  parts.flatMap(([n, rgb]) => Array.from({ length: n }, () => [...rgb, 255]).flat());
const channels = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

const BLACK: Part = [600, [8, 8, 10]];
const WHITE: Part = [600, [245, 245, 245]];

describe("pickColors", () => {
  it("takes the cover's two colours, the warm one for the left hand", () => {
    const { left, right } = pickColors(fill(BLACK, [200, [30, 70, 210]], [150, [230, 120, 20]]));
    const [l, r] = [channels(left), channels(right)];
    expect(l[0]).toBeGreaterThan(l[2] + 100);
    expect(r[2]).toBeGreaterThan(r[0] + 100);
  });

  it("puts the grey the cover has more of beside a single colour", () => {
    const red: Part = [200, [210, 20, 30]];
    expect(pickColors(fill(BLACK, red)).right).toBe("#1a1a1f");
    expect(pickColors(fill(WHITE, red)).right).toBe("#d1d1d6");
  });

  it("gives white and black to a cover without colours", () => {
    expect(pickColors(fill(BLACK, WHITE))).toEqual({ left: "#d1d1d6", right: "#1a1a1f" });
    expect(pickColors([])).toEqual({ left: "#d1d1d6", right: "#1a1a1f" });
  });

  it("never gives two that are hard to tell apart", () => {
    const hues = Array.from({ length: 24 }, (_, i) => {
      const at = (k: number) => Math.round(110 + 100 * Math.cos((i / 24 - k / 3) * 2 * Math.PI));
      return [at(0), at(1), at(2)] as [number, number, number];
    });
    for (const strength of [0.25, 0.6, 1])
      for (const ground of [BLACK, WHITE])
        for (const a of hues)
          for (const b of hues) {
            const dim = (rgb: typeof a) => rgb.map((v) => v * strength) as typeof a;
            const pair = pickColors(fill([60, ground[1]], [30, dim(a)], [20, dim(b)]));
            expect(tooAlike(pair), `${a} ${b} ${strength} ${JSON.stringify(pair)}`).toBe(false);
          }
  });
});

describe("custom colours", () => {
  it("survive the way to the engine's name and back", () => {
    const pair = { left: "#E07020", right: "#2040d0" };
    expect(customColors(pair)).toBe("custom-e07020-2040d0");
    expect(parseCustom("custom-e07020-2040d0")).toEqual({ left: "#e07020", right: "#2040d0" });
    for (const id of [undefined, "auto", "mono", "custom-red-blue"]) expect(parseCustom(id)).toBeNull();
  });
});
