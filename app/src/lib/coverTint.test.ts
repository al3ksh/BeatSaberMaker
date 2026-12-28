import { describe, expect, it } from "vitest";
import { mainHue } from "./coverTint";

const fill = (...parts: Array<[count: number, rgb: [number, number, number]]>) =>
  parts.flatMap(([n, rgb]) => Array.from({ length: n }, () => [...rgb, 255]).flat());

describe("mainHue", () => {
  it("takes the colour that covers most, not the grey around it", () => {
    const [hue] = mainHue(fill([700, [20, 20, 20]], [200, [40, 90, 200]], [30, [255, 0, 0]]))!;
    expect(hue).toBeGreaterThan(215);
    expect(hue).toBeLessThan(230);
  });

  it("averages reds on both sides of zero to red", () => {
    const [hue] = mainHue(fill([100, [220, 10, 20]], [100, [220, 20, 10]]))!;
    expect(Math.min(hue, 360 - hue)).toBeLessThan(6);
  });

  it("finds nothing in a black and white picture", () => {
    expect(mainHue(fill([500, [0, 0, 0]], [500, [250, 250, 250]]))).toBeNull();
  });
});
