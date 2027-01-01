import { describe, expect, it } from "vitest";
import { buildLightTimeline, evaluateLightsAtTime } from "../lights";
import { placeEnds } from "./moves";
import { STAGE_KINDS, buildStage, stageKindOf } from "./stages";

const ENVIRONMENTS =
  "Default BigMirror Nice Panic BTS Origins Triangle Dragons Kaleidoscope Timbaland FitBeat Billie GreenDay KDA Interscope Monstercat Skrillex Rocket LinkinPark Halloween Gaga CrabRave Weave Pyro TheWeeknd TheSecond RockMixtape Lizzo Panic2 Dragons2 Collider EDM TheRollingStones Lattice DaftPunk Queen LinkinPark2 HipHop GreenDayGrenade GlassDesert Halloween2 Britney Monstercat2 Metallica Grid Coldplay Prodigy HipHopMixtape2 Halloween2026 Prism RockMixtape2";

describe("stages of the preview", () => {
  it("knows every background the generator uses, and falls back to the first one", () => {
    const kinds = new Set(ENVIRONMENTS.split(" ").map((name) => stageKindOf(`${name}Environment`)));
    expect([...kinds].sort()).toEqual([...STAGE_KINDS].sort());
    expect(stageKindOf("SomethingNewEnvironment")).toBe("frames");
    expect(stageKindOf(undefined)).toBe("frames");
  });

  it("is the same every time, and moderate in size", () => {
    for (const kind of STAGE_KINDS) {
      const stage = buildStage("XEnvironment", kind);
      expect(buildStage("XEnvironment", kind)).toEqual(stage);
      expect(stage.tubes.length).toBeLessThan(320);
      expect(stage.beams.length + stage.blocks.length).toBeLessThan(320);
    }
  });

  it("keeps the way of the notes free, however the frames and beams move", () => {
    const event = (type: number, value: number, timeS: number) => ({ beat: timeS, timeS, type, value, floatValue: 1 });
    const events = [event(12, 9, 0), event(13, 7, 0)];
    for (let i = 0; i < 12; i += 1) events.push(event(8, 0, i), event(9, 0, i));
    events.sort((a, b) => a.timeS - b.timeS);
    const timeline = buildLightTimeline(events);
    const ends = new Float32Array(6);
    for (const kind of STAGE_KINDS) {
      const stage = buildStage(null, kind);
      for (const timeS of [0, 3.4, 7.9, 12]) {
        const lights = evaluateLightsAtTime(timeline, timeS);
        for (const part of [...stage.tubes, ...stage.beams]) {
          placeEnds(part.a, part.b, part.move, lights, 1, ends);
          for (let k = 0; k <= 8; k += 1) {
            const [x, y, z] = [0, 1, 2].map((c) => ends[c] + ((ends[c + 3] - ends[c]) * k) / 8);
            const inWay = Math.abs(x) < 1.3 && y > 0.4 && y < 2.6 && z > -24;
            expect(inWay, `${kind} at ${x.toFixed(1)} ${y.toFixed(1)} ${z.toFixed(1)}`).toBe(false);
          }
        }
      }
    }
  });
});
