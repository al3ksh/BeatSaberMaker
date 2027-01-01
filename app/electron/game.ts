import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import type { GameInfo, MapGenerationConfig } from "./types";

export type { GameInfo };

/** The backgrounds the app names; the same list as ENVIRONMENT_LABELS_EN without "auto". */
export const ENVIRONMENT_IDS = [
  "DefaultEnvironment",
  "BigMirrorEnvironment",
  "NiceEnvironment",
  "TriangleEnvironment",
  "PanicEnvironment",
  "OriginsEnvironment",
  "DragonsEnvironment",
  "TimbalandEnvironment",
  "BTSEnvironment",
  "KaleidoscopeEnvironment",
  "FitBeatEnvironment",
  "BillieEnvironment",
  "GagaEnvironment",
  "LinkinParkEnvironment",
  "GreenDayEnvironment",
  "GreenDayGrenadeEnvironment",
  "KDAEnvironment",
  "MonstercatEnvironment",
  "SkrillexEnvironment",
  "CrabRaveEnvironment",
  "HalloweenEnvironment",
  "Halloween2Environment",
  "RocketEnvironment",
  "InterscopeEnvironment",
  "GlassDesertEnvironment",
  "WeaveEnvironment",
  "PyroEnvironment",
  "EDMEnvironment",
  "TheSecondEnvironment",
  "LizzoEnvironment",
  "TheWeekndEnvironment",
  "RockMixtapeEnvironment",
  "Dragons2Environment",
  "Panic2Environment",
  "QueenEnvironment",
  "LinkinPark2Environment",
  "TheRollingStonesEnvironment",
  "LatticeEnvironment",
  "DaftPunkEnvironment",
  "HipHopEnvironment",
  "ColliderEnvironment",
  "BritneyEnvironment",
  "Monstercat2Environment",
  "MetallicaEnvironment",
  "GridEnvironment",
  "ColdplayEnvironment",
  "ProdigyEnvironment",
  "HipHopMixtape2Environment",
  "Halloween2026Environment",
  "PrismEnvironment",
  "RockMixtape2Environment",
];

/** Scene names that differ from the id a map uses. */
const SCENE_IDS: Record<string, string> = {
  thefirstenvironment: "defaultenvironment",
  ladygagaenvironment: "gagaenvironment",
  rocketleagueenvironment: "rocketenvironment",
};

/** Backgrounds without a scene of their own: they live in another one's. */
const SHARED_SCENES: Record<string, string> = {
  greendaygrenadeenvironment: "greendayenvironment",
};

/** The version that brought a background: newer games' scene names are not known to us. */
const SINCE: Record<string, string> = {
  halloween2environment: "1.40.13",
  gridenvironment: "1.41.1",
  coldplayenvironment: "1.42.0",
  prodigyenvironment: "1.43.0",
  hiphopmixtape2environment: "1.45.0",
  halloween2026environment: "1.45.3",
  prismenvironment: "1.46.0",
  rockmixtape2environment: "1.47.0",
};

const NOODLE_PLUGINS = ["NoodleExtensions", "CustomJSONData"];

/** The game folder of a CustomLevels path, taken from its text: the folder itself may be a junction. */
function gameRoot(customLevels: string): string | null {
  if (!customLevels) return null;
  const folder = path.resolve(customLevels);
  const data = path.dirname(folder);
  if (path.basename(folder).toLowerCase() !== "customlevels") return null;
  if (path.basename(data).toLowerCase() !== "beat saber_data") return null;
  return path.dirname(data);
}

async function statOf(target: string) {
  try {
    return await fsp.stat(target);
  } catch {
    return null;
  }
}

async function isDirectory(target: string): Promise<boolean> {
  return Boolean((await statOf(target))?.isDirectory());
}

async function readText(file: string, encoding: BufferEncoding = "utf8"): Promise<string | null> {
  try {
    return await fsp.readFile(file, encoding);
  } catch {
    return null;
  }
}

async function readVersion(root: string): Promise<string | null> {
  const managers = await readText(
    path.join(root, "Beat Saber_Data", "globalgamemanagers"),
    "latin1",
  );
  const built = managers && /\b(\d+\.\d+\.\d+)_\d+/.exec(managers);
  if (built) return built[1];
  const noted = await readText(path.join(root, "BeatSaberVersion.txt"));
  return (noted && /(\d+\.\d+\.\d+)/.exec(noted)?.[1]) || null;
}

/** Lower-case ids of the backgrounds the game ships; null when they cannot be told. */
async function readEnvironments(root: string, version: string | null): Promise<string[] | null> {
  let files: string[];
  try {
    files = await fsp.readdir(
      path.join(root, "Beat Saber_Data", "StreamingAssets", "aa", "StandaloneWindows64"),
    );
  } catch {
    return null;
  }
  const scenes = new Set<string>();
  for (const file of files) {
    const scene = /^(.+?)_scenes_.*\.bundle$/i.exec(file)?.[1].toLowerCase();
    if (scene) scenes.add(scene);
  }
  // Every game has the first one: without it these are not the files we know.
  if (!scenes.has("thefirstenvironment")) return null;
  const ids = new Set([...scenes].map((scene) => SCENE_IDS[scene] ?? scene));
  for (const [id, scene] of Object.entries(SHARED_SCENES)) {
    if (scenes.has(scene)) ids.add(id);
  }
  for (const [id, since] of Object.entries(SINCE)) {
    if (version && version.localeCompare(since, undefined, { numeric: true }) >= 0) ids.add(id);
  }
  return [...ids];
}

async function readDisabledMods(root: string): Promise<string[]> {
  const text = await readText(path.join(root, "UserData", "Disabled Mods.json"));
  if (!text) return [];
  try {
    const ids = JSON.parse(text.replace(/^\uFEFF/, ""))?.DisabledModIds;
    return Array.isArray(ids) ? ids : [];
  } catch {
    return [];
  }
}

/** Whether Noodle Extensions loads: the mod loader, both plugins, neither switched off. */
async function hasNoodle(root: string): Promise<boolean> {
  if (!(await statOf(path.join(root, "winhttp.dll")))) return false;
  if (!(await isDirectory(path.join(root, "IPA")))) return false;
  const disabled = await readDisabledMods(root);
  for (const plugin of NOODLE_PLUGINS) {
    if (disabled.includes(plugin)) return false;
    const file = `${plugin}.dll`;
    const installed =
      (await statOf(path.join(root, "Plugins", file))) ||
      (await statOf(path.join(root, "IPA", "Pending", "Plugins", file)));
    if (!installed) return false;
  }
  return true;
}

export async function inspectGame(customLevels: string): Promise<GameInfo | null> {
  const root = gameRoot(customLevels);
  if (!root || !(await isDirectory(path.join(root, "Beat Saber_Data")))) return null;
  const version = await readVersion(root);
  const steam = customLevels.toLowerCase().includes("steamapps");
  return {
    customLevels,
    name: version ? (steam ? `${version} (Steam)` : version) : path.basename(root),
    version,
    environments: await readEnvironments(root, version),
    noodle: await hasNoodle(root),
    lastPlayed: (await statOf(path.join(root, "Logs", "_latest.log")))?.mtimeMs ?? null,
  };
}

/** Where BSManager keeps its copies of the game. */
export async function bsManagerInstancesDir(
  env: NodeJS.ProcessEnv = process.env,
  home: string = os.homedir(),
): Promise<string> {
  if (env.BSM_BSMANAGER_INSTANCES) return env.BSM_BSMANAGER_INSTANCES;
  let installation = home;
  if (env.APPDATA) {
    const text = await readText(path.join(env.APPDATA, "bs-manager", "config.json"));
    try {
      const chosen = text && JSON.parse(text.replace(/^\uFEFF/, ""))["installation-folder"];
      if (typeof chosen === "string" && chosen) installation = chosen;
    } catch {
      // A broken config: BSManager's own default.
    }
  }
  return path.join(installation, "BSManager", "BSInstances");
}

async function realFolder(folder: string): Promise<string> {
  try {
    return await fsp.realpath(folder);
  } catch {
    return path.resolve(folder); // Not made yet.
  }
}

/** Every copy of the game: the given CustomLevels folders first, then BSManager's. */
export async function findGames(
  candidates: string[],
  bsManagerInstances?: string,
): Promise<GameInfo[]> {
  const folders = [...candidates];
  if (bsManagerInstances) {
    try {
      for (const name of (await fsp.readdir(bsManagerInstances)).sort()) {
        folders.push(path.join(bsManagerInstances, name, "Beat Saber_Data", "CustomLevels"));
      }
    } catch {
      // No BSManager here.
    }
  }
  const games: GameInfo[] = [];
  const seen = new Set<string>();
  for (const folder of folders) {
    const found = await inspectGame(folder);
    if (!found) continue;
    const game = { ...found, realFolder: await realFolder(folder) };
    const key = `${game.realFolder.toLowerCase()}|${game.version ?? ""}`;
    if (seen.has(key)) continue;
    seen.add(key);
    games.push(game);
  }
  return games.map((game) => {
    const folder = path.basename(gameRoot(game.customLevels)!);
    const shared = games.some((other) => other !== game && other.name === game.name);
    return shared && folder !== game.name ? { ...game, name: `${game.name} (${folder})` } : game;
  });
}

/** The backgrounds the game has, by the ids maps use; undefined when that is not known. */
export function gameEnvironmentIds(game: GameInfo | null): string[] | undefined {
  const known = game?.environments;
  return known ? ENVIRONMENT_IDS.filter((id) => known.includes(id.toLowerCase())) : undefined;
}

/** The config without what this game cannot do. */
export function fitToGame(
  config: MapGenerationConfig,
  game: GameInfo | null,
): MapGenerationConfig {
  if (!game) return config;
  const fitted = { ...config };
  const { environment } = config;
  if (
    environment !== "auto" &&
    game.environments &&
    !game.environments.includes(environment.toLowerCase())
  ) {
    fitted.environment = "auto";
  }
  if (!game.noodle && config.wallArt) fitted.wallArt = false;
  return fitted;
}
