import { describe, expect, it } from "vitest";
import { parseDifficultyData, querySpanWindow } from "./parser";
import { buildTempoMap, computeJumpMetrics } from "./timing";
import { createWallPose, parseWallArt, prepareWalls, sampleTrack, wallPose } from "./walls";
import type { ViewerObstacle, WallArt } from "./types";

const BPM = 120;
const NJS = 16;
const HJD = computeJumpMetrics(BPM, NJS).halfJumpDurationSec;

function wall(art?: WallArt, over: Partial<ViewerObstacle> = {}): ViewerObstacle {
  return {
    beat: 20, timeS: 10, durationBeats: 2, durationS: 1, endTimeS: 11,
    x: 0, y: 0, w: 1, h: 5, art, ...over,
  };
}

function pose(o: ViewerObstacle, t: number) {
  const out = createWallPose();
  const [item] = prepareWalls([o], NJS, HJD).items;
  return wallPose(item, t, out) ? out : null;
}

describe("parseWallArt", () => {
  it("reads the modded fields and leaves plain walls alone", () => {
    expect(parseWallArt(undefined, BPM)).toBeUndefined();
    expect(parseWallArt({}, BPM)).toBeUndefined();
    const art = parseWallArt(
      {
        coordinates: [2, 1],
        size: [0.5, 3],
        localRotation: [0, 0, 45],
        color: [1, 0, 2, 0.5],
        uninteractable: true,
        noteJumpMovementSpeed: 17,
        noteJumpStartBeatOffset: -1,
        animation: {
          dissolve: [[1, 1], [0, 0, "easeOutQuad"]],
          scale: [[1, 1, 1, 0], [2, 2, 2, 1, "easeOutBack"]],
          definitePosition: [[0, 0, 5, 0]],
        },
      },
      BPM,
    )!;
    expect(art.coordinates).toEqual([2, 1]);
    expect(art.length).toBeUndefined();
    expect(art.color![0]).toBe(1);
    expect(art.color![2]).toBeGreaterThan(1);
    expect(art.color![3]).toBe(0.5);
    expect(art.dissolve!.map((f) => f.t)).toEqual([0, 1]);
    expect(art.scale![1].back).toBe(true);
    expect(art.position).toBeUndefined();
  });

  it("ignores point definition names and malformed values", () => {
    const art = parseWallArt(
      {
        coordinates: "x",
        size: [1],
        color: [1, null, 1],
        localRotation: {},
        animation: { dissolve: "fadeIn", scale: [[1, 1, 0]], offsetPosition: [null] },
      },
      BPM,
    );
    expect(art).toBeUndefined();
    expect(parseWallArt({ animation: 3 }, BPM)).toBeUndefined();
  });

  it("comes through the parser with the integer fields kept", () => {
    const data = parseDifficultyData(
      { obstacles: [{ b: 1, d: 1, x: 2, y: 0, w: 1, h: 5, customData: { size: [1, 2, 3] } }] },
      buildTempoMap(BPM),
    );
    expect(data.obstacles[0]).toMatchObject({ x: 2, w: 1, h: 5, art: { size: [1, 2], length: 3 } });
  });
});

describe("sampleTrack", () => {
  const frames = [
    { t: 0.2, v: [0], back: false },
    { t: 0.6, v: [1], back: false },
    { t: 1, v: [0], back: true },
  ];
  it("interpolates, holds the ends and overshoots with easeOutBack", () => {
    expect(sampleTrack(frames, 0, [0])[0]).toBe(0);
    expect(sampleTrack(frames, 0.4, [0])[0]).toBeCloseTo(0.5);
    expect(sampleTrack(frames, 0.8, [0])[0]).toBeLessThan(0);
    expect(sampleTrack(frames, 2, [0])[0]).toBeCloseTo(0);
  });
});

describe("wall poses", () => {
  it("keeps a plain wall as it was", () => {
    const p = pose(wall(), 10)!;
    expect(p.position.x).toBeCloseTo(-0.9);
    expect(p.scale.z).toBeCloseTo(NJS);
    expect(p.position.z).toBeCloseTo(-NJS / 2);
    expect(p.alpha).toBe(1);
    expect(pose(wall(), 11)).toBeNull();
  });

  it("places coordinates by the left and lower edge", () => {
    const p = pose(wall({ bpm: BPM, coordinates: [1, 0], size: [2, 1] }), 9.9)!;
    expect(p.position.x).toBeCloseTo(0.6 + 0.6);
    expect(p.position.y - p.scale.y / 2).toBeCloseTo(0.525);
    expect(p.scale.x).toBeCloseTo(1.2);
  });

  it("turns counter-clockwise about the middle of the bottom edge", () => {
    const p = pose(wall({ bpm: BPM, coordinates: [0, 0], size: [1, 2], rotation: [0, 0, 90] }), 9.9)!;
    // upright it would sit above the pivot; turned by 90 it lies to the player's left
    expect(p.position.x).toBeCloseTo(0.3 - 0.6);
    expect(p.position.y).toBeCloseTo(0.525);
  });

  it("uses its own length for depth and end", () => {
    const o = wall({ bpm: BPM, length: 2 }, { durationS: 29, endTimeS: 39 });
    const p = pose(o, 9.8)!;
    expect(p.scale.z).toBeCloseTo(1.2);
    expect(pose(o, 10 + 1.2 / NJS + 0.001)).toBeNull();
  });

  it("applies dissolve, scale and offset over the jump", () => {
    const art = parseWallArt(
      {
        size: [1, 1, 1],
        animation: {
          dissolve: [[0, 0], [1, 0.5]],
          scale: [[2, 1, 1, 0]],
          offsetPosition: [[1, 0, 0, 0]],
        },
      },
      BPM,
    )!;
    const p = pose(wall(art), 10 - HJD / 2)!;
    expect(p.alpha).toBeCloseTo(0.5);
    expect(p.scale.x).toBeCloseTo(1.2);
    expect(p.position.x).toBeCloseTo(-0.9 + 0.6);
    expect(pose(wall(art), 10 - HJD)).toBeNull();
  });

  it("shows a wall with its own jump settings earlier", () => {
    const slow = prepareWalls([wall({ bpm: BPM, offset: 2 })], NJS, HJD);
    expect(slow.items[0].halfJumpS).toBeCloseTo(HJD + 1);
    expect(slow.maxLead).toBeCloseTo(HJD + 1.45);
    // only the speed changes: the map's offset (0 here) stays
    const fast = prepareWalls([wall({ bpm: BPM, njs: NJS })], NJS, HJD);
    expect(fast.items[0].halfJumpS).toBeCloseTo(HJD);
  });
});

describe("querySpanWindow", () => {
  it("returns what a scan from the start would", () => {
    const items = Array.from({ length: 500 }, (_, i) => ({
      timeS: i * 0.1,
      end: i * 0.1 + (i % 97 === 0 ? 20 : (i % 5) * 0.07),
    }));
    for (let lo = -1; lo < 52; lo += 0.73) {
      const expected = items.filter((w) => w.timeS <= lo + 2 && w.end >= lo);
      expect(querySpanWindow(items, (w) => w.end, lo, lo + 2)).toEqual(expected);
    }
  });
});
