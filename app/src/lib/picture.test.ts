import { describe, expect, it } from "vitest";
import { blackBars, sharpCover } from "./picture";

/** A picture of 4 x 40 pixels whose rows have these brightnesses. */
const rows = (light: (row: number) => number) =>
  Array.from({ length: 40 }, (_, y) => Array.from({ length: 4 }, () => [light(y), light(y), light(y), 255])).flat(2);

describe("blackBars", () => {
  it("finds equal bars and ignores a picture that is simply dark or dark on one side", () => {
    expect(blackBars(rows((y) => (y < 5 || y > 34 ? 2 : 120)), 4, 40)).toBeCloseTo(0.125);
    expect(blackBars(rows(() => 3), 4, 40)).toBe(0);
    expect(blackBars(rows((y) => (y < 5 ? 2 : 120)), 4, 40)).toBe(0);
  });
});

describe("sharpCover", () => {
  it("leaves pictures that are not YouTube thumbnails alone", async () => {
    expect(await sharpCover("data:image/png;base64,abc")).toBe("data:image/png;base64,abc");
  });
});
