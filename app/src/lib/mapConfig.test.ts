import { describe, expect, it } from "vitest";
import { PACK_DEFAULT_CONFIG, finalizeConfig } from "./mapConfig";

describe("finalizeConfig", () => {
  it("sends pack only while everything is at its default", () => {
    expect(finalizeConfig(PACK_DEFAULT_CONFIG).mode).toBe("pack");
    expect(finalizeConfig({ ...PACK_DEFAULT_CONFIG, mode: "custom", seed: 7 }).mode).toBe("pack");
    for (const change of [
      { levels: ["Easy", "Hard", "Expert", "ExpertPlus"] },
      { nps: 4 },
      { ornaments: 0 },
      { lights: 3 },
      { environment: "NiceEnvironment" },
      { colors: "mono" },
    ]) {
      expect(finalizeConfig({ ...PACK_DEFAULT_CONFIG, ...change }).mode).toBe("custom");
    }
  });

  it("gives a map that was saved with the old plain lights the full ones", () => {
    expect(finalizeConfig({ ...PACK_DEFAULT_CONFIG, lightsRules: true })).toMatchObject({ lightsRules: false, mode: "pack" });
  });

  it("drops saved styles and never sends levels together with a single density", () => {
    const sent = finalizeConfig({ ...PACK_DEFAULT_CONFIG, styles: ["tech"], nps: 4.5 });
    expect(sent.styles).toEqual([]);
    expect(sent.levels).toBeNull();
  });
});
