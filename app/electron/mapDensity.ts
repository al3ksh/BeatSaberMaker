import fsp from "node:fs/promises";
import path from "node:path";
import {
  asObject,
  findCaseInsensitiveFile,
  parseRgb,
  RANK_ORDER,
  readJsonFile,
} from "./mapReader";
import type { MapDensity, MapRgb, MapSample } from "./types";

const SLICES = 120;
const SAMPLE_S = 32;
/** The track shows the hardest level that is still easy to follow. */
const SAMPLE_NPS = 4.5;
const CACHE_LIMIT = 100;
const cache = new Map<string, { stamp: string; density: MapDensity }>();

function objects(value: unknown): Record<string, unknown>[] {
  return Array.isArray(value)
    ? value.map(asObject).filter((v): v is Record<string, unknown> => v !== null)
    : [];
}

/** Beat to song seconds, through the v3 bpmEvents (same rules as the viewer's tempo map). */
function tempoMap(baseBpm: number, offset: number, events: unknown): (beat: number) => number {
  const points = [{ beat: 0, bpm: baseBpm, time: offset }];
  const sorted = objects(events)
    .map((e) => ({ beat: Number(e.b ?? 0), bpm: Number(e.m) }))
    .filter((e) => Number.isFinite(e.beat) && e.bpm > 0)
    .sort((a, b) => a.beat - b.beat);
  for (const ev of sorted) {
    const prev = points[points.length - 1];
    if (ev.beat <= 0) {
      prev.bpm = ev.bpm;
      continue;
    }
    const time = prev.time + ((ev.beat - prev.beat) * 60) / prev.bpm;
    points.push({ beat: ev.beat, bpm: ev.bpm, time });
  }
  return (beat) => {
    let i = points.length - 1;
    while (i > 0 && points[i].beat > beat) i--;
    const p = points[i];
    return p.time + ((beat - p.beat) * 60) / p.bpm;
  };
}

interface Note {
  time: number;
  hand: 0 | 1;
  /** Lane, row and cut direction. */
  place: [number, number, number];
}

/** The colour notes; bombs are not notes. */
function readNotes(
  raw: Record<string, unknown>,
  toSeconds: (beat: number) => number,
): Note[] {
  const v2 = isV2(raw);
  const v4Data = objects(raw.colorNotesData);
  const out: Note[] = [];
  for (const n of objects(v2 ? raw._notes : raw.colorNotes)) {
    const data = v2
      ? { c: n._type, x: n._lineIndex, y: n._lineLayer, d: n._cutDirection }
      : { ...v4Data[Number(n.i ?? 0)], ...n };
    const color = Number(data.c ?? 0);
    const time = toSeconds(Number((v2 ? n._time : n.b) ?? 0));
    if ((color !== 0 && color !== 1) || !Number.isFinite(time)) continue;
    const place: Note["place"] = [Number(data.x ?? 0), Number(data.y ?? 0), Number(data.d ?? 0)];
    out.push({ time, hand: color, place });
  }
  return out;
}

const isV2 = (raw: Record<string, unknown>) => "_notes" in raw && !("colorNotes" in raw);

/** The walls of a v3 map as [start, duration, x, y, width, height]. */
function readWalls(raw: Record<string, unknown>, toSeconds: (beat: number) => number): number[][] {
  return objects(raw.obstacles)
    .map((o) => {
      const [b, d, x, y, w, h] = [o.b, o.d, o.x, o.y, o.w, o.h].map((v) => Number(v ?? 0));
      const start = toSeconds(b);
      return [start, toSeconds(b + d) - start, x, y, w, h];
    })
    .filter((wall) => wall.every(Number.isFinite) && wall[1] > 0);
}

/** The stretch of a level with the most notes and walls, moved to start at zero. */
function sampleOf(notes: Note[], walls: number[][]): MapSample | null {
  if (!notes.length) return null;
  const sorted = [...notes].sort((a, b) => a.time - b.time);
  const starts = walls.map((w) => w[0]).sort((a, b) => a - b);
  let from = sorted[0].time;
  let most = 0;
  for (const { time } of sorted) {
    const inside = (t: number) => t >= time && t < time + SAMPLE_S;
    const n = sorted.filter((o) => inside(o.time)).length + starts.filter(inside).length;
    if (n > most) [most, from] = [n, time];
  }
  const round = (v: number) => Math.round(v * 1000) / 1000;
  const inside = (t: number) => t >= from && t < from + SAMPLE_S;
  return {
    // A breath before it starts over.
    seconds: SAMPLE_S + 1,
    notes: sorted
      .filter((n) => inside(n.time) && n.place[0] >= 0 && n.place[0] <= 3)
      .map((n) => [round(n.time - from), n.hand, ...n.place]),
    walls: walls
      .filter((w) => inside(w[0]))
      .map(([t, d, ...box]) => [round(t - from), round(Math.min(d, SAMPLE_S)), ...box]),
  };
}

/** Length of an Ogg file from the granule position of its last page, or null. */
async function oggDurationS(filePath: string): Promise<number | null> {
  const file = await fsp.open(filePath, "r");
  try {
    const { size } = await file.stat();
    const read = async (position: number, length: number): Promise<Buffer> => {
      const buf = Buffer.alloc(length);
      const { bytesRead } = await file.read(buf, 0, length, position);
      return buf.subarray(0, bytesRead);
    };

    const head = await read(0, Math.min(size, 4096));
    if (head.toString("latin1", 0, 4) !== "OggS") return null;
    let rate = 0;
    let skip = 0;
    const vorbis = head.indexOf("\x01vorbis", 0, "latin1");
    const opus = head.indexOf("OpusHead", 0, "latin1");
    if (vorbis >= 0 && vorbis + 16 <= head.length) {
      rate = head.readUInt32LE(vorbis + 12);
    } else if (opus >= 0 && opus + 12 <= head.length) {
      rate = 48000;
      skip = head.readUInt16LE(opus + 10);
    }
    if (!rate) return null;

    // A page is at most about 64 KB, so the last header is within this tail.
    const tailSize = Math.min(size, 66000);
    const tail = await read(size - tailSize, tailSize);
    const last = tail.lastIndexOf("OggS", tail.length, "latin1");
    if (last < 0 || last + 14 > tail.length) return null;
    const seconds = (Number(tail.readBigInt64LE(last + 6)) - skip) / rate;
    return seconds > 0 ? seconds : null;
  } finally {
    await file.close();
  }
}

function hex(rgb: MapRgb): string {
  return "#" + rgb.map((c) => Math.round(c * 255).toString(16).padStart(2, "0")).join("");
}

/** Saber colours of the first colour scheme in use by these difficulties. */
function schemeColors(
  info: Record<string, unknown>,
  beatmaps: Record<string, unknown>[],
): MapDensity["colors"] {
  const schemes = Array.isArray(info._colorSchemes) ? info._colorSchemes : [];
  for (const db of beatmaps) {
    const entry = asObject(schemes[Number(db._beatmapColorSchemeIdx ?? -1)]);
    const scheme = entry?.useOverride === true ? asObject(entry.colorScheme) : null;
    const left = parseRgb(scheme?.saberAColor);
    const right = parseRgb(scheme?.saberBColor);
    if (left && right) return { left: hex(left), right: hex(right) };
  }
  return null;
}

async function computeDensity(folder: string): Promise<MapDensity> {
  const infoPath = await findCaseInsensitiveFile(folder, "Info.dat");
  if (!infoPath) {
    throw new Error("Info.dat not found in folder");
  }
  const info = await readJsonFile(infoPath);
  const v2 = "_difficultyBeatmapSets" in info || "_songName" in info;
  const song = asObject(info.audio);
  const bpm = Number(v2 ? info._beatsPerMinute : song?.bpm) || 120;
  const offset = Number(info._songTimeOffset) || 0;

  const all = v2
    ? objects(info._difficultyBeatmapSets).flatMap((set) =>
        objects(set._difficultyBeatmaps).map((db) => ({
          db,
          characteristic: String(set._beatmapCharacteristicName ?? "Standard"),
          rank: String(db._difficulty ?? "Expert"),
          filename: db._beatmapFilename,
        })),
      )
    : objects(info.difficultyBeatmaps).map((db) => ({
        db,
        characteristic: String(db.characteristic ?? "Standard"),
        rank: String(db.difficulty ?? "Expert"),
        filename: db.beatmapDataFilename,
      }));
  // One characteristic only, so that each rank appears once.
  const main = all.some((s) => s.characteristic === "Standard")
    ? "Standard"
    : all[0]?.characteristic;
  const specs = all
    .filter((s) => s.characteristic === main)
    .sort((a, b) => (RANK_ORDER[a.rank] ?? 99) - (RANK_ORDER[b.rank] ?? 99));

  const parsed: Array<{ rank: string; notes: Note[]; walls: number[][] }> = [];
  for (const spec of specs) {
    const diffPath = await findCaseInsensitiveFile(folder, spec.filename);
    if (!diffPath) continue;
    try {
      const raw = await readJsonFile(diffPath);
      const toSeconds = tempoMap(bpm, offset, isV2(raw) ? [] : raw.bpmEvents);
      parsed.push({
        rank: spec.rank,
        notes: readNotes(raw, toSeconds),
        walls: readWalls(raw, toSeconds),
      });
    } catch {
      // Skip unreadable difficulty files.
    }
  }

  const audioPath =
    (await findCaseInsensitiveFile(folder, v2 ? info._songFilename : song?.songFilename)) ??
    (await findCaseInsensitiveFile(folder, "song.egg")) ??
    (await findCaseInsensitiveFile(folder, "audio.ogg"));
  let durationS = audioPath ? await oggDurationS(audioPath) : null;
  if (durationS === null) {
    let lastNote = 0;
    for (const level of parsed) {
      for (const n of level.notes) lastNote = Math.max(lastNote, n.time);
    }
    durationS = lastNote + 2;
  }

  const levels = parsed.map(({ rank, notes }) => {
    const hands = [new Array<number>(SLICES).fill(0), new Array<number>(SLICES).fill(0)];
    for (const n of notes) {
      const slice = Math.floor((n.time / durationS) * SLICES);
      hands[n.hand][Math.max(0, Math.min(SLICES - 1, slice))] += 1;
    }
    return { rank, nNotes: notes.length, left: hands[0], right: hands[1] };
  });

  const shown =
    parsed.filter((l) => l.notes.length / durationS <= SAMPLE_NPS).pop() ?? parsed[0];
  return {
    durationS,
    levels,
    colors: schemeColors(info, specs.map((s) => s.db)),
    sample: shown ? sampleOf(shown.notes, shown.walls) : null,
  };
}

/** Changes whenever a file of the map is added, removed or rewritten. */
async function folderStamp(folder: string): Promise<string> {
  const parts: string[] = [];
  for (const ent of await fsp.readdir(folder, { withFileTypes: true })) {
    if (!ent.isFile()) continue;
    const st = await fsp.stat(path.join(folder, ent.name));
    parts.push(`${ent.name}:${st.mtimeMs}:${st.size}`);
  }
  return parts.sort().join("|");
}

/** Notes over time of a map folder, read-only and cached until its files change. */
export async function readMapDensity(folderPath: string): Promise<MapDensity> {
  const folder = path.resolve(folderPath);
  const stamp = await folderStamp(folder);
  const hit = cache.get(folder);
  cache.delete(folder);
  const density = hit?.stamp === stamp ? hit.density : await computeDensity(folder);
  cache.set(folder, { stamp, density });
  if (cache.size > CACHE_LIMIT) {
    cache.delete(cache.keys().next().value as string);
  }
  return density;
}
