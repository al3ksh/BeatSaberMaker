import { describe, expect, it } from "vitest";
import { colorOptions, colorsLabel } from "../lib/mapColors";
import { resolveViewerColors } from "./colors";
import { buildLightTimeline, evaluateLightsAtTime } from "./lights";

describe("resolveViewerColors", () => {
  it("keeps the fixed colors for a map without its own", () => {
    const { hands, obstacle } = resolveViewerColors(undefined);
    expect(hands[0].body.getHexString()).toBe("dc142c");
    expect(hands[1].body.getHexString()).toBe("1864f5");
    expect(obstacle).toEqual({ fill: [0.95, 0.09, 0.19], edge: [2.2, 0.25, 0.42] });
  });

  it("flags near-black and near-white notes and keeps their effects visible", () => {
    const { hands } = resolveViewerColors({ left: [1, 1, 1], right: [0.05, 0.05, 0.05] });
    expect(hands[0]).toMatchObject({ bright: true, dark: false });
    expect(hands[1]).toMatchObject({ bright: false, dark: true });
    expect(hands[1].glow.b).toBeGreaterThan(1);
    expect(hands[0].body.r).toBeGreaterThan(1); // the stage light is dim, white must not look grey
    // the arcs of a white and a black hand must not look the same
    expect(hands[1].arc.g).toBeLessThan(hands[0].arc.g / 4);
  });

  it("turns wall and light colors of the map into linear values", () => {
    const { obstacle, lights } = resolveViewerColors({ obstacle: [0.5, 0, 1], envLeft: [0.5, 0, 1] });
    expect(obstacle.fill[0]).toBeCloseTo(0.214, 3);
    expect(lights?.envLeft?.[0]).toBeCloseTo(0.214, 3);
    expect(lights?.envRight).toBeUndefined();
  });

  it("falls back per hand", () => {
    const { hands } = resolveViewerColors({ right: [0, 1, 0] });
    expect(hands[0].body.getHexString()).toBe("dc142c");
    expect(hands[1].body.getHexString()).toBe("00ff00");
  });
});

describe("map light colors", () => {
  const event = (timeS: number, type: number, value: number) => ({
    beat: timeS,
    timeS,
    type,
    value,
    floatValue: 1,
  });
  // value 5 lights color 0 ("red") on group 0; type 5 switches boost colors
  const timeline = buildLightTimeline([event(0, 0, 5), event(2, 5, 1)]);
  const colors = { envLeft: [0, 1, 0], envLeftBoost: [1, 1, 0] } as const;
  const rgbAt = (timeS: number, own?: Parameters<typeof evaluateLightsAtTime>[2]) => {
    const { r, g, b } = evaluateLightsAtTime(timeline, timeS, own).groups[0];
    return [r, g, b];
  };

  it("uses the map's environment colors and boost colors", () => {
    const own = { envLeft: [...colors.envLeft], envLeftBoost: [...colors.envLeftBoost] } as {
      envLeft: [number, number, number];
      envLeftBoost: [number, number, number];
    };
    expect(rgbAt(1, own)).toEqual([0, 1, 0]);
    expect(rgbAt(3, own)).toEqual([1, 1, 0]);
    expect(rgbAt(3)).toEqual([1.0, 0.14, 0.24]);
  });
});

describe("color choices", () => {
  const palettes = [{ id: "mono", label: "White and black", left: "#ffffff", right: "bad" }];

  it("lists Auto and Game default, then engine palettes", () => {
    expect(colorOptions().map((o) => o.value)).toEqual(["auto", "default"]);
    expect(colorOptions(palettes)[2]).toEqual({ value: "mono", label: "White and black" });
  });

  it("labels results, keeping unknown ids readable", () => {
    expect(colorsLabel("default")).toBe("Game default (red / blue)");
    expect(colorsLabel("mono", palettes)).toBe("White and black");
    expect(colorsLabel("gone")).toBe("gone");
  });
});
