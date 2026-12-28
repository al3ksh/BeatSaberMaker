import fsp from "node:fs/promises";
import path from "node:path";
import type { MapColors, MapRgb, ViewerDifficultyRaw, ViewerMapPackage } from "./types";

function isPlainFilename(name: unknown): name is string {
  return (
    typeof name === "string" &&
    name.length > 0 &&
    name !== "." &&
    name !== ".." &&
    !/[/\\:\0]/.test(name)
  );
}

export async function findCaseInsensitiveFile(folder: string, name: unknown): Promise<string | null> {
  if (!isPlainFilename(name)) return null;
  const exact = path.join(folder, name);
  try {
    const st = await fsp.stat(exact);
    if (st.isFile()) return exact;
  } catch {
    // Fall back to case-insensitive scan.
  }
  const lower = name.toLowerCase();
  const entries = await fsp.readdir(folder, { withFileTypes: true });
  for (const ent of entries) {
    if (ent.isFile() && ent.name.toLowerCase() === lower) {
      return path.join(folder, ent.name);
    }
  }
  return null;
}

export async function readJsonFile(filePath: string): Promise<Record<string, unknown>> {
  const raw = await fsp.readFile(filePath, "utf8");
  const cleaned = raw.replace(/^\uFEFF/, "");
  const parsed: unknown = JSON.parse(cleaned);
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`Invalid JSON object in ${path.basename(filePath)}`);
  }
  return parsed as Record<string, unknown>;
}

function mimeForImageExt(ext: string): string | null {
  switch (ext.toLowerCase()) {
    case ".jpg":
    case ".jpeg":
      return "image/jpeg";
    case ".png":
      return "image/png";
    case ".webp":
      return "image/webp";
    default:
      return null;
  }
}

/** [result field, colorScheme key, difficulty _customData key] */
const COLOR_KEYS: Array<[keyof MapColors, string, string]> = [
  ["left", "saberAColor", "_colorLeft"],
  ["right", "saberBColor", "_colorRight"],
  ["envLeft", "environmentColor0", "_envColorLeft"],
  ["envRight", "environmentColor1", "_envColorRight"],
  ["obstacle", "obstaclesColor", "_obstacleColor"],
  ["envLeftBoost", "environmentColor0Boost", "_envColorLeftBoost"],
  ["envRightBoost", "environmentColor1Boost", "_envColorRightBoost"],
];

export function asObject(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

export function parseRgb(value: unknown): MapRgb | null {
  const obj = asObject(value);
  if (!obj) return null;
  const channels = [obj.r, obj.g, obj.b];
  if (!channels.every((c): c is number => typeof c === "number" && Number.isFinite(c))) return null;
  return channels.map((c) => Math.max(0, Math.min(1, c as number))) as MapRgb;
}

/** Map colours of one v2 difficulty: the overriding colour scheme first, then its _customData. */
function readColors(
  info: Record<string, unknown>,
  db: Record<string, unknown>,
): MapColors | undefined {
  const idx = db._beatmapColorSchemeIdx;
  const schemes = info._colorSchemes;
  const entry =
    Array.isArray(schemes) && typeof idx === "number" && Number.isInteger(idx) && idx >= 0
      ? asObject(schemes[idx])
      : null;
  const scheme = entry?.useOverride === true ? asObject(entry.colorScheme) : null;
  const custom = asObject(db._customData);

  const colors: MapColors = {};
  for (const [field, schemeKey, customKey] of COLOR_KEYS) {
    const rgb = parseRgb(scheme?.[schemeKey]) ?? parseRgb(custom?.[customKey]);
    if (rgb) colors[field] = rgb;
  }
  return Object.keys(colors).length > 0 ? colors : undefined;
}

export const RANK_ORDER: Record<string, number> = {
  Easy: 1,
  Normal: 3,
  Hard: 5,
  Expert: 7,
  ExpertPlus: 9,
};

/** Read a Beat Saber map folder strictly read-only for the 3D viewer. */
export async function readMapFolderForViewer(folderPath: string): Promise<ViewerMapPackage> {
  const folder = path.resolve(folderPath);
  const stat = await fsp.stat(folder);
  if (!stat.isDirectory()) {
    throw new Error("Map path is not a directory");
  }

  const infoPath = await findCaseInsensitiveFile(folder, "Info.dat");
  if (!infoPath) {
    throw new Error("Info.dat not found in folder");
  }

  const info = await readJsonFile(infoPath);

  let title = "";
  let artist = "";
  let mapper = "";
  let bpm = 0;
  let songTimeOffset = 0;
  let environment = "DefaultEnvironment";
  let audioFilename: unknown = null;
  let coverFilename: unknown = null;

  interface DiffSpec {
    characteristic: string;
    rank: string;
    difficultyRank: number;
    filename: unknown;
    njs: number;
    njsOffset: number;
    colors?: MapColors;
  }
  const specs: DiffSpec[] = [];

  if ("_difficultyBeatmapSets" in info || "_songName" in info) {
    title = typeof info._songName === "string" ? info._songName : "";
    artist = typeof info._songAuthorName === "string" ? info._songAuthorName : "";
    mapper = typeof info._levelAuthorName === "string" ? info._levelAuthorName : "";
    bpm = Number(info._beatsPerMinute) || 0;
    songTimeOffset = Number(info._songTimeOffset) || 0;
    if (typeof info._environmentName === "string" && info._environmentName) {
      environment = info._environmentName;
    }
    audioFilename = info._songFilename;
    coverFilename = info._coverImageFilename;

    const sets = Array.isArray(info._difficultyBeatmapSets) ? info._difficultyBeatmapSets : [];
    for (const rawSet of sets) {
      if (!rawSet || typeof rawSet !== "object") continue;
      const setObj = rawSet as Record<string, unknown>;
      const characteristic =
        typeof setObj._beatmapCharacteristicName === "string"
          ? setObj._beatmapCharacteristicName
          : "Standard";
      const dbs = Array.isArray(setObj._difficultyBeatmaps) ? setObj._difficultyBeatmaps : [];
      for (const rawDb of dbs) {
        if (!rawDb || typeof rawDb !== "object") continue;
        const db = rawDb as Record<string, unknown>;
        const rank = typeof db._difficulty === "string" ? db._difficulty : "Expert";
        specs.push({
          characteristic,
          rank,
          difficultyRank: Number(db._difficultyRank) || RANK_ORDER[rank] || 5,
          filename: db._beatmapFilename,
          njs: Number(db._noteJumpMovementSpeed) || 0,
          njsOffset: Number(db._noteJumpStartBeatOffset) || 0,
          colors: readColors(info, db),
        });
      }
    }
  } else {
    // v4 Info.dat support
    const song = (info.song && typeof info.song === "object"
      ? info.song
      : {}) as Record<string, unknown>;
    const audio = (info.audio && typeof info.audio === "object"
      ? info.audio
      : {}) as Record<string, unknown>;
    title = typeof song.title === "string" ? song.title : "";
    artist = typeof song.author === "string" ? song.author : "";
    bpm = Number(audio.bpm) || 0;
    audioFilename = audio.songFilename;
    coverFilename = info.coverImageFilename;
    const envs = Array.isArray(info.environmentNames) ? info.environmentNames : [];
    if (typeof envs[0] === "string" && envs[0]) {
      environment = envs[0];
    }
    const dbs = Array.isArray(info.difficultyBeatmaps) ? info.difficultyBeatmaps : [];
    for (const rawDb of dbs) {
      if (!rawDb || typeof rawDb !== "object") continue;
      const db = rawDb as Record<string, unknown>;
      const rank = typeof db.difficulty === "string" ? db.difficulty : "Expert";
      specs.push({
        characteristic: typeof db.characteristic === "string" ? db.characteristic : "Standard",
        rank,
        difficultyRank: RANK_ORDER[rank] || 5,
        filename: db.beatmapDataFilename,
        njs: Number(db.noteJumpMovementSpeed) || 0,
        njsOffset: Number(db.noteJumpStartBeatOffset) || 0,
      });
    }
  }

  const difficulties: ViewerDifficultyRaw[] = [];
  for (const spec of specs) {
    const diffPath = await findCaseInsensitiveFile(folder, spec.filename);
    if (!diffPath) continue;
    try {
      const raw = await readJsonFile(diffPath);
      difficulties.push({
        characteristic: spec.characteristic,
        rank: spec.rank,
        difficultyRank: spec.difficultyRank,
        filename: path.basename(diffPath),
        njs: spec.njs,
        njsOffset: spec.njsOffset,
        raw,
        ...(spec.colors ? { colors: spec.colors } : {}),
      });
    } catch {
      // Skip unreadable difficulty files.
    }
  }

  let audioBytes: Uint8Array | null = null;
  const audioPath =
    (await findCaseInsensitiveFile(folder, audioFilename)) ??
    (await findCaseInsensitiveFile(folder, "song.egg")) ??
    (await findCaseInsensitiveFile(folder, "audio.ogg"));
  if (audioPath) {
    const buf = await fsp.readFile(audioPath);
    audioBytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }

  let coverDataUrl: string | null = null;
  const coverPath = await findCaseInsensitiveFile(folder, coverFilename);
  if (coverPath) {
    const mime = mimeForImageExt(path.extname(coverPath));
    if (mime) {
      const buf = await fsp.readFile(coverPath);
      coverDataUrl = `data:${mime};base64,${buf.toString("base64")}`;
    }
  }

  return {
    folder,
    title: title || path.basename(folder),
    artist: artist || "Unknown Artist",
    mapper,
    bpm: bpm > 0 ? bpm : 120,
    songTimeOffset,
    environment,
    coverDataUrl,
    audioBytes,
    difficulties,
  };
}
