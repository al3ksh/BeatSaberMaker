import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { readMapDensity } from "./mapDensity";

const dirs: string[] = [];

afterEach(async () => {
  for (const d of dirs.splice(0)) {
    await fsp.rm(d, { recursive: true, force: true });
  }
});

async function makeMap(files: Record<string, unknown>): Promise<string> {
  const dir = await fsp.mkdtemp(path.join(os.tmpdir(), "bsm-density-"));
  dirs.push(dir);
  for (const [name, content] of Object.entries(files)) {
    await fsp.writeFile(
      path.join(dir, name),
      Buffer.isBuffer(content) ? content : JSON.stringify(content),
    );
  }
  return dir;
}

/** The parts of an Ogg Vorbis file that give its length. */
function fakeOgg(seconds: number, rate = 44100): Buffer {
  const head = Buffer.alloc(64);
  head.write("OggS", 0, "latin1");
  head.write("\x01vorbis", 28, "latin1");
  head.writeUInt32LE(rate, 40);
  const last = Buffer.alloc(27);
  last.write("OggS", 0, "latin1");
  last.writeBigInt64LE(BigInt(seconds * rate), 6);
  return Buffer.concat([head, Buffer.alloc(100000), last]);
}

function beatmap(rank: string, filename: string, extra: Record<string, unknown> = {}) {
  return { _difficulty: rank, _beatmapFilename: filename, ...extra };
}

function info(beatmaps: unknown[], extra: Record<string, unknown> = {}) {
  return {
    _songName: "Test",
    _beatsPerMinute: 60,
    _songTimeOffset: 0,
    _songFilename: "song.egg",
    _difficultyBeatmapSets: [
      { _beatmapCharacteristicName: "Standard", _difficultyBeatmaps: beatmaps },
    ],
    ...extra,
  };
}

/** Slices that hold a note, as {slice: count}. */
const filled = (counts: number[]) =>
  Object.fromEntries(counts.flatMap((n, i) => (n ? [[i, n]] : [])));

describe("readMapDensity", () => {
  it("counts each hand in real seconds through bpmEvents and the offset", async () => {
    const dir = await makeMap({
      "Info.dat": info(
        [beatmap("ExpertPlus", "xp.dat"), beatmap("Easy", "easy.dat", { _beatmapColorSchemeIdx: 0 })],
        {
          _songTimeOffset: 2,
          _colorSchemes: [
            {
              useOverride: true,
              colorScheme: {
                saberAColor: { r: 1, g: 0, b: 0.5 },
                saberBColor: { r: 0, g: 1, b: 0 },
              },
            },
          ],
        },
      ),
      // 60 BPM up to beat 10 (12 s with the offset), then 120 BPM.
      "xp.dat": {
        version: "3.3.0",
        bpmEvents: [{ b: 10, m: 120 }],
        colorNotes: [
          { b: 1, c: 0 },
          { b: 30, c: 1 },
          { b: 30, c: 1 },
        ],
        bombNotes: [{ b: 5 }],
      },
      "easy.dat": {
        _notes: [
          { _time: 1, _type: 1 },
          { _time: 2, _type: 3 },
        ],
      },
      "song.egg": fakeOgg(120),
    });

    const density = await readMapDensity(dir);

    expect(density.durationS).toBeCloseTo(120);
    expect(density.levels.map((l) => [l.rank, l.nNotes])).toEqual([
      ["Easy", 1],
      ["ExpertPlus", 3],
    ]);
    const [easy, plus] = density.levels;
    expect(plus.left).toHaveLength(120);
    expect(filled(plus.left)).toEqual({ 3: 1 });
    expect(filled(plus.right)).toEqual({ 22: 2 });
    expect(filled(easy.right)).toEqual({ 3: 1 });
    expect(filled(easy.left)).toEqual({});
    expect(density.colors).toEqual({ left: "#ff0080", right: "#00ff00" });
  });

  it("ends 2 s after the last note without readable audio, and has no colours", async () => {
    const dir = await makeMap({
      "Info.dat": info([beatmap("Hard", "hard.dat")]),
      "hard.dat": { version: "3.3.0", colorNotes: [{ b: 58, c: 1 }] },
      "song.egg": Buffer.from("not an ogg"),
    });

    const density = await readMapDensity(dir);

    expect(density.durationS).toBe(60);
    expect(filled(density.levels[0].right)).toEqual({ 116: 1 });
    expect(density.colors).toBeNull();
  });

  it("samples the busiest stretch of the hardest level that is easy to follow", async () => {
    const wild = Array.from({ length: 600 }, (_, i) => ({ b: i / 10, c: 0 }));
    const dir = await makeMap({
      "Info.dat": info([beatmap("Hard", "hard.dat"), beatmap("ExpertPlus", "xp.dat")]),
      "hard.dat": {
        version: "3.3.0",
        colorNotes: [
          { b: 5, c: 0 },
          { b: 50, c: 1, x: 3, y: 2, d: 6 },
          { b: 52, c: 0, x: 1, y: 0, d: 1 },
        ],
        obstacles: [
          { b: 51, d: 2, x: 4, y: 0, w: 1, h: 5 },
          { b: 10, d: 1, x: 0, y: 0, w: 1, h: 5 },
        ],
      },
      "xp.dat": { version: "3.3.0", colorNotes: wild },
    });

    expect((await readMapDensity(dir)).sample).toEqual({
      seconds: 33,
      notes: [
        [0, 1, 3, 2, 6],
        [2, 0, 1, 0, 1],
      ],
      walls: [[1, 2, 4, 0, 1, 5]],
    });
  });

  it("caches until a file of the map changes", async () => {
    const dir = await makeMap({
      "Info.dat": info([beatmap("Hard", "hard.dat")]),
      "hard.dat": { version: "3.3.0", colorNotes: [{ b: 1, c: 0 }] },
    });
    const first = await readMapDensity(dir);
    expect(await readMapDensity(dir)).toBe(first);

    await fsp.writeFile(
      path.join(dir, "hard.dat"),
      JSON.stringify({ version: "3.3.0", colorNotes: [{ b: 1, c: 0 }, { b: 2, c: 0 }] }),
    );
    expect((await readMapDensity(dir)).levels[0].nNotes).toBe(2);
  });

  it("does not follow a difficulty filename out of the folder", async () => {
    const outside = await makeMap({ "x.dat": { colorNotes: [{ b: 1 }] } });
    const dir = await makeMap({
      "Info.dat": info([beatmap("Hard", `../${path.basename(outside)}/x.dat`)]),
    });
    expect((await readMapDensity(dir)).levels).toEqual([]);
  });
});
