import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { bsManagerInstancesDir, findGames, fitToGame, gameEnvironmentIds, inspectGame } from "./game";
import type { MapGenerationConfig } from "./types";

let tmp: string;
beforeEach(async () => {
  tmp = await fs.mkdtemp(path.join(os.tmpdir(), "bsm-game-"));
});
afterEach(async () => {
  await fs.rm(tmp, { recursive: true, force: true });
});

async function put(root: string, file: string, content = ""): Promise<string> {
  const target = path.join(root, file);
  await fs.mkdir(path.dirname(target), { recursive: true });
  await fs.writeFile(target, content);
  return target;
}

const customLevels = (root: string) => path.join(root, "Beat Saber_Data", "CustomLevels");

async function makeGame(root: string, version?: string): Promise<string> {
  await fs.mkdir(customLevels(root), { recursive: true });
  if (version) {
    await put(root, "Beat Saber_Data/globalgamemanagers", `\0\x012021.3\0${version}_7379\0`);
  }
  return customLevels(root);
}

async function scenes(root: string, names: string[]): Promise<void> {
  for (const name of names) {
    await put(root, `Beat Saber_Data/StreamingAssets/aa/StandaloneWindows64/${name}_scenes_all_ab12.bundle`);
  }
}

async function addNoodle(root: string, plugins = "Plugins"): Promise<void> {
  await put(root, "winhttp.dll");
  await fs.mkdir(path.join(root, "IPA"), { recursive: true });
  await put(root, `${plugins}/NoodleExtensions.dll`);
  await put(root, `${plugins}/CustomJSONData.dll`);
}

const CONFIG: MapGenerationConfig = {
  mode: "pack",
  levels: ["Expert"],
  nps: null,
  styles: [],
  ornaments: null,
  lights: 2,
  environment: "GagaEnvironment",
  seed: 1,
  lightsRules: false,
  wallArt: true,
};

describe("inspectGame", () => {
  it("is null outside a game folder", async () => {
    await fs.mkdir(path.join(tmp, "CustomLevels"));
    expect(await inspectGame(path.join(tmp, "CustomLevels"))).toBeNull();
    expect(await inspectGame(customLevels(path.join(tmp, "gone")))).toBeNull();
    expect(await inspectGame("")).toBeNull();
  });

  it("reads the version from the game's data, then from the version file", async () => {
    const folder = await makeGame(tmp, "1.40.8");
    await put(tmp, "BeatSaberVersion.txt", "1.0.0");
    expect((await inspectGame(folder))?.version).toBe("1.40.8");
    await fs.rm(path.join(tmp, "Beat Saber_Data", "globalgamemanagers"));
    await put(tmp, "BeatSaberVersion.txt", "1.37.1_9767668645");
    expect((await inspectGame(folder))?.version).toBe("1.37.1");
  });

  it("knows nothing about an empty game folder", async () => {
    const folder = await makeGame(tmp);
    expect(await inspectGame(folder)).toEqual({
      customLevels: folder,
      name: path.basename(tmp),
      version: null,
      environments: null,
      noodle: false,
      lastPlayed: null,
    });
  });

  it("names the backgrounds after the ids maps use", async () => {
    const folder = await makeGame(tmp);
    await scenes(tmp, ["thefirstenvironment", "ladygagaenvironment", "rocketleagueenvironment"]);
    await scenes(tmp, ["linkinpark2environment"]);
    expect((await inspectGame(folder))?.environments?.sort()).toEqual([
      "defaultenvironment",
      "gagaenvironment",
      "linkinpark2environment",
      "rocketenvironment",
    ]);
    expect(gameEnvironmentIds(await inspectGame(folder))).toEqual([
      "DefaultEnvironment",
      "GagaEnvironment",
      "RocketEnvironment",
      "LinkinPark2Environment",
    ]);
  });

  it("has the grenade wherever Green Day's scene is", async () => {
    const folder = await makeGame(tmp);
    await scenes(tmp, ["thefirstenvironment", "greendayenvironment"]);
    expect(gameEnvironmentIds(await inspectGame(folder))).toEqual([
      "DefaultEnvironment",
      "GreenDayEnvironment",
      "GreenDayGrenadeEnvironment",
    ]);
  });

  it.each([
    ["1.40.8", []],
    ["1.40.13", ["Halloween2"]],
    ["1.41.0", ["Halloween2"]],
    ["1.41.1", ["Halloween2", "Grid"]],
    ["1.42.0", ["Halloween2", "Grid", "Coldplay"]],
    ["1.43.0", ["Halloween2", "Grid", "Coldplay", "Prodigy"]],
    ["1.47.0", ["Halloween2", "Grid", "Coldplay", "Prodigy", "HipHopMixtape2", "Halloween2026", "Prism", "RockMixtape2"]],
  ])("adds by version what %s has, whatever its scenes are called", async (version, added) => {
    const folder = await makeGame(tmp, version);
    await scenes(tmp, ["thefirstenvironment"]);
    expect(gameEnvironmentIds(await inspectGame(folder))).toEqual(
      ["Default", ...added].map((name) => `${name}Environment`),
    );
  });

  it("adds nothing by version when the scenes cannot be read", async () => {
    const folder = await makeGame(tmp, "1.43.0");
    expect((await inspectGame(folder))?.environments).toBeNull();
  });

  it("does not trust backgrounds without the first one", async () => {
    const folder = await makeGame(tmp);
    await scenes(tmp, ["colliderenvironment"]);
    expect((await inspectGame(folder))?.environments).toBeNull();
  });

  it("finds Noodle Extensions, installed or pending, with its dependency and switched on", async () => {
    const folder = await makeGame(tmp);
    const noodle = async () => (await inspectGame(folder))?.noodle;
    await addNoodle(tmp);
    expect(await noodle()).toBe(true);

    await put(tmp, "UserData/Disabled Mods.json", "not json");
    expect(await noodle()).toBe(true);
    await put(tmp, "UserData/Disabled Mods.json", '{"DisabledModIds":["CustomJSONData"]}');
    expect(await noodle()).toBe(false);
    await fs.rm(path.join(tmp, "UserData"), { recursive: true });

    await fs.rm(path.join(tmp, "Plugins", "CustomJSONData.dll"));
    expect(await noodle()).toBe(false);
    await put(tmp, "IPA/Pending/Plugins/CustomJSONData.dll");
    expect(await noodle()).toBe(true);
    await fs.rm(path.join(tmp, "winhttp.dll"));
    expect(await noodle()).toBe(false);
  });

  it("takes the time of the last game from the log", async () => {
    const folder = await makeGame(tmp);
    const log = await put(tmp, "Logs/_latest.log");
    await fs.utimes(log, new Date(5_000_000), new Date(5_000_000));
    expect((await inspectGame(folder))?.lastPlayed).toBe(5_000_000);
  });
});

describe("findGames", () => {
  it("lists the candidates and BSManager's copies once, with names that tell them apart", async () => {
    const steam = await makeGame(path.join(tmp, "steamapps", "Beat Saber"), "1.37.1");
    const instances = path.join(tmp, "BSInstances");
    await makeGame(path.join(instances, "1.40.8"), "1.40.8");
    await makeGame(path.join(instances, "1.40.8 (1)"), "1.40.8");
    await makeGame(path.join(instances, "Old"));
    await fs.mkdir(path.join(instances, "not a game"));

    const games = await findGames([steam, steam.toUpperCase(), path.join(tmp, "x")], instances);
    expect(games.map((g) => g.name)).toEqual([
      "1.37.1 (Steam)",
      "1.40.8",
      "1.40.8 (1.40.8 (1))",
      "Old",
    ]);
    expect(games[0].customLevels).toBe(steam);
  });

  it("keeps two versions that share one CustomLevels folder", async () => {
    const shared = path.join(tmp, "shared");
    await fs.mkdir(shared);
    const folders: string[] = [];
    for (const [name, version] of [["a", "1.37.1"], ["b", "1.40.8"], ["c", "1.40.8"]]) {
      const folder = await makeGame(path.join(tmp, name), version);
      await fs.rmdir(folder);
      await fs.symlink(shared, folder, "junction");
      folders.push(folder);
    }
    const games = await findGames(folders, path.join(tmp, "no-bsmanager"));
    expect(games.map((g) => g.customLevels)).toEqual(folders.slice(0, 2));
  });

  it("looks for BSManager where its config says, unless told otherwise", async () => {
    const appData = path.join(tmp, "appdata");
    const env = { APPDATA: appData };
    const inHome = path.join(tmp, "BSManager", "BSInstances");
    expect(await bsManagerInstancesDir(env, tmp)).toBe(inHome);
    const chosen = path.join(tmp, "chosen");
    await put(appData, "bs-manager/config.json", JSON.stringify({ "installation-folder": chosen }));
    expect(await bsManagerInstancesDir(env, tmp)).toBe(path.join(chosen, "BSManager", "BSInstances"));
    expect(await bsManagerInstancesDir({ ...env, BSM_BSMANAGER_INSTANCES: inHome }, tmp)).toBe(inHome);
  });
});

describe("fitToGame", () => {
  const game = {
    customLevels: "",
    name: "1.37.1",
    version: "1.37.1",
    environments: ["defaultenvironment"],
    noodle: false,
    lastPlayed: null,
  };

  it("leaves out what the game cannot do", () => {
    expect(fitToGame(CONFIG, game)).toMatchObject({ environment: "auto", wallArt: false });
    expect(CONFIG.environment).toBe("GagaEnvironment");
  });

  it("changes nothing it does not know about", () => {
    expect(fitToGame(CONFIG, null)).toBe(CONFIG);
    expect(fitToGame(CONFIG, { ...game, environments: null, noodle: true })).toEqual(CONFIG);
    const has = { ...game, environments: ["gagaenvironment"], noodle: true };
    expect(fitToGame(CONFIG, has)).toEqual(CONFIG);
  });
});
