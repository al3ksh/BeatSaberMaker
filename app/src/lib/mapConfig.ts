import type { MapGenerationConfig } from "../types";

export const DEFAULT_LEVELS = ["Hard", "Expert", "ExpertPlus"];

export const PACK_DEFAULT_CONFIG: MapGenerationConfig = {
  mode: "pack",
  levels: DEFAULT_LEVELS,
  nps: null,
  styles: [],
  ornaments: null,
  lights: 2,
  environment: "auto",
  colors: "auto",
  seed: 0,
  lightsRules: false,
  wallArt: false,
};

/** What is sent to the queue: "pack" while everything is at its default, and never a style or the old plain lights. */
export function finalizeConfig(config: MapGenerationConfig): MapGenerationConfig {
  const levels = config.nps === null ? (config.levels ?? DEFAULT_LEVELS) : null;
  const isDefault =
    config.nps === null &&
    levels?.join() === DEFAULT_LEVELS.join() &&
    config.ornaments === null &&
    config.lights === 2 &&
    config.environment === "auto" &&
    (config.colors ?? "auto") === "auto" &&
    !config.wallArt;
  return { ...config, levels, styles: [], lightsRules: false, mode: isDefault ? "pack" : "custom" };
}
