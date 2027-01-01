import { describe, expect, it } from "vitest";
import type { GameInfo } from "../types";
import { newerGame } from "./games";

const game = (over: Partial<GameInfo>): GameInfo => ({
  customLevels: "C:\\A\\CustomLevels",
  name: "A",
  version: "1.37.1",
  environments: null,
  noodle: true,
  lastPlayed: 1,
  ...over,
});

describe("newerGame", () => {
  const current = game({});
  const other = game({ customLevels: "C:\\B\\CustomLevels", version: "1.40.8", lastPlayed: 2 });

  it("finds the copy that was played last", () => {
    expect(newerGame({ current, games: [current, other] })).toBe(other);
    expect(newerGame({ current: other, games: [current, other] })).toBeNull();
    expect(newerGame({ current: null, games: [other] })).toBeNull();
  });

  it("says nothing when both share one folder, as the maps reach both", () => {
    const linked = { ...other, realFolder: current.customLevels.toUpperCase() };
    expect(newerGame({ current, games: [current, linked] })).toBeNull();
  });
});
