import { describe, expect, it } from "vitest";
import { approachZ, jumpProgress, jumpStartLayers, jumpY, turnProgress, JUMP_FLOOR_Y } from "./motion";

describe("viewer motion", () => {
  it("moves at NJS inside the jump and much faster before it, without a jump in position", () => {
    expect(approachZ(0, 1, 16)).toBeCloseTo(0, 6);
    expect(approachZ(0.5, 1, 16)).toBeCloseTo(-8, 6);
    expect(approachZ(1, 1, 16)).toBeCloseTo(-16, 6);
    expect(approachZ(1.0001, 1, 16)).toBeCloseTo(-16, 1);
    expect(approachZ(1.2, 1, 16)).toBeLessThan(-16 - 0.2 * 16 * 2);
  });

  it("jumps from the floor line and arrives level in its row", () => {
    expect(jumpY(1.9, jumpProgress(1, 1))).toBeCloseTo(JUMP_FLOOR_Y, 6);
    expect(jumpY(1.9, jumpProgress(0, 1))).toBeCloseTo(1.9, 6);
    // most of the climb happens in the first half
    expect(jumpY(1.9, jumpProgress(0.5, 1))).toBeGreaterThan((JUMP_FLOOR_Y + 1.9) / 2);
    // bottom-row notes rise too
    expect(jumpY(0.8, 0)).toBeLessThan(0.8);
  });

  it("finishes turning while the note is still far away", () => {
    expect(turnProgress(0)).toBe(0);
    expect(turnProgress(0.09)).toBeCloseTo(0.5, 6);
    expect(turnProgress(0.2)).toBe(1);
  });

  it("starts stacked notes on top of each other", () => {
    const low = { timeS: 2, x: 1, y: 0 };
    const high = { timeS: 2, x: 1, y: 2 };
    const other = { timeS: 2, x: 2, y: 2 };
    const layers = jumpStartLayers([high, low, other]);
    expect([layers.get(low), layers.get(high), layers.get(other)]).toEqual([0, 1, 0]);
  });
});
