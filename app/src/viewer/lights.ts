import type { MapColors } from "../types";
import type { ViewerLightEvent } from "./types";

export type LightColorKind = "off" | "blue" | "red" | "white";
export type LightGroupId = 0 | 1 | 2 | 3 | 4;

export interface LightChannelState {
  color: LightColorKind;
  intensity: number;
  r: number;
  g: number;
  b: number;
}

export interface LightsState {
  groups: Record<LightGroupId, LightChannelState>;
  ringRotation: number;
  ringSpacing: number;
  leftLaserPhase: number;
  rightLaserPhase: number;
}

interface LaserSpeedKeyframe {
  timeS: number;
  speed: number;
  basePhase: number;
}

interface RingEventKeyframe {
  timeS: number;
  targetValue: number;
  prevValue: number;
}

export interface LightTimeline {
  channels: Record<LightGroupId, ViewerLightEvent[]>;
  ringSpins: RingEventKeyframe[];
  ringZooms: RingEventKeyframe[];
  leftLaserSpeeds: LaserSpeedKeyframe[];
  rightLaserSpeeds: LaserSpeedKeyframe[];
  boosts: ViewerLightEvent[];
}

export type LightPalette = Record<LightColorKind, [number, number, number]>;

const RGB_MAP: LightPalette = {
  off: [0, 0, 0],
  blue: [0.16, 0.56, 1.0],
  red: [1.0, 0.14, 0.24],
  white: [0.95, 0.98, 1.0],
};

/** Fixed stage colours with the map's own ones applied; "red" is colour 0, "blue" is colour 1. */
export function lightPalette(colors: MapColors | undefined, boost: boolean): LightPalette {
  return {
    ...RGB_MAP,
    red: (boost ? colors?.envLeftBoost : undefined) ?? colors?.envLeft ?? RGB_MAP.red,
    blue: (boost ? colors?.envRightBoost : undefined) ?? colors?.envRight ?? RGB_MAP.blue,
  };
}

function decodeValue(value: number): {
  color: LightColorKind;
  mode: "off" | "on" | "flash" | "fade" | "transition";
} {
  if (value <= 0) return { color: "off", mode: "off" };
  let color: LightColorKind = "white";
  if (value <= 4) color = "blue";
  else if (value <= 8) color = "red";
  else if (value <= 12) color = "white";
  else return { color: "off", mode: "off" };

  const sub = (value - 1) % 4;
  if (sub === 0) return { color, mode: "on" };
  if (sub === 1) return { color, mode: "flash" };
  if (sub === 2) return { color, mode: "fade" };
  return { color, mode: "transition" };
}

function lastIndexAtOrBefore<T extends { timeS: number }>(arr: readonly T[], timeS: number): number {
  if (arr.length === 0 || timeS < arr[0].timeS) return -1;
  let lo = 0;
  let hi = arr.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (arr[mid].timeS <= timeS) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function makeState(
  color: LightColorKind,
  intensity: number,
  palette: LightPalette,
): LightChannelState {
  const [r, g, b] = palette[color];
  return { color, intensity, r, g, b };
}

/** How an event looks `dt` seconds after it, before any transition toward the next one. */
function ownState(ev: ViewerLightEvent, dt: number, palette: LightPalette): LightChannelState {
  const f = Math.max(0, Math.min(2, ev.floatValue));
  const { color, mode } = decodeValue(ev.value);

  if (mode === "off") return makeState("off", 0, palette);
  if (mode === "flash") {
    const boost = Math.max(0, 1 - dt / 0.6);
    return makeState(color, f * (1 + 0.6 * boost * boost), palette);
  }
  if (mode === "fade") {
    const decay = Math.max(0, 1 - dt / 1.5);
    return decay <= 0
      ? makeState("off", 0, palette)
      : makeState(color, f * 1.45 * decay * decay, palette);
  }
  return makeState(color, f, palette);
}

/** A "transition" event is where the light arrives: the one before it blends toward it. */
function evalChannelAt(
  events: readonly ViewerLightEvent[],
  timeS: number,
  palette: LightPalette,
): LightChannelState {
  const idx = lastIndexAtOrBefore(events, timeS);
  if (idx < 0) return makeState("off", 0, palette);

  const ev = events[idx];
  const state = ownState(ev, Math.max(0, timeS - ev.timeS), palette);
  const next = events[idx + 1];
  if (!next || next.timeS <= ev.timeS) return state;
  const target = decodeValue(next.value);
  if (target.mode !== "transition") return state;

  const alpha = Math.min(1, (timeS - ev.timeS) / (next.timeS - ev.timeS));
  const [tr, tg, tb] = palette[target.color];
  const goal = Math.max(0, Math.min(2, next.floatValue));
  // from darkness, only the brightness fades in: the colour is already the target's
  const from = state.color === "off" ? { r: tr, g: tg, b: tb } : state;
  return {
    color: target.color,
    intensity: state.intensity + (goal - state.intensity) * alpha,
    r: from.r + (tr - from.r) * alpha,
    g: from.g + (tg - from.g) * alpha,
    b: from.b + (tb - from.b) * alpha,
  };
}

function buildLaserKeyframes(events: readonly ViewerLightEvent[]): LaserSpeedKeyframe[] {
  const out: LaserSpeedKeyframe[] = [];
  let basePhase = 0;
  let lastTime = 0;
  let lastSpeed = 0;
  for (const e of events) {
    basePhase = lastSpeed === 0 ? 0 : basePhase + (e.timeS - lastTime) * lastSpeed;
    const speed = Math.max(0, e.value) * 0.35;
    out.push({ timeS: e.timeS, speed, basePhase });
    lastTime = e.timeS;
    lastSpeed = speed;
  }
  return out;
}

function evalLaserPhase(frames: readonly LaserSpeedKeyframe[], timeS: number): number {
  const idx = lastIndexAtOrBefore(frames, timeS);
  if (idx < 0) return 0;
  const f = frames[idx];
  if (f.speed === 0) return 0;
  return f.basePhase + (timeS - f.timeS) * f.speed;
}

/** Pre-index sorted basicBeatmapEvents for O(log N) evaluation at any playback time. */
export function buildLightTimeline(events: readonly ViewerLightEvent[]): LightTimeline {
  const channels: Record<LightGroupId, ViewerLightEvent[]> = {
    0: [],
    1: [],
    2: [],
    3: [],
    4: [],
  };
  const ringSpins: RingEventKeyframe[] = [];
  const ringZooms: RingEventKeyframe[] = [];
  const leftRaw: ViewerLightEvent[] = [];
  const rightRaw: ViewerLightEvent[] = [];
  const boosts: ViewerLightEvent[] = [];

  let currentRot = 0;
  let zoomToggle = false;
  let currentSpacing = 6.0;

  for (const ev of events) {
    if (ev.type >= 0 && ev.type <= 4) {
      channels[ev.type as LightGroupId].push(ev);
    } else if (ev.type === 5) {
      boosts.push(ev);
    } else if (ev.type === 8) {
      // start from wherever the last move has got to, so quick repeats do not snap
      const prev = evalRingValue(ringSpins, ev.timeS, 0);
      currentRot += Math.PI / 6;
      ringSpins.push({ timeS: ev.timeS, prevValue: prev, targetValue: currentRot });
    } else if (ev.type === 9) {
      const prev = evalRingValue(ringZooms, ev.timeS, 6.0);
      zoomToggle = !zoomToggle;
      currentSpacing = zoomToggle ? 3.8 : 6.0;
      ringZooms.push({ timeS: ev.timeS, prevValue: prev, targetValue: currentSpacing });
    } else if (ev.type === 12) {
      leftRaw.push(ev);
    } else if (ev.type === 13) {
      rightRaw.push(ev);
    }
  }

  return {
    channels,
    ringSpins,
    ringZooms,
    leftLaserSpeeds: buildLaserKeyframes(leftRaw),
    rightLaserSpeeds: buildLaserKeyframes(rightRaw),
    boosts,
  };
}

function evalRingValue(
  frames: readonly RingEventKeyframe[],
  timeS: number,
  defaultVal: number,
): number {
  const idx = lastIndexAtOrBefore(frames, timeS);
  if (idx < 0) return defaultVal;
  const f = frames[idx];
  const alpha = Math.min(1, Math.max(0, (timeS - f.timeS) / 0.7));
  const smooth = alpha * alpha * (3 - 2 * alpha);
  return f.prevValue + (f.targetValue - f.prevValue) * smooth;
}

/** One light group at `timeS`; for lights that run a little behind the others. */
export function channelAt(
  timeline: LightTimeline,
  group: LightGroupId,
  timeS: number,
  colors?: MapColors,
): LightChannelState {
  const boostIdx = lastIndexAtOrBefore(timeline.boosts, timeS);
  const palette = lightPalette(colors, boostIdx >= 0 && timeline.boosts[boostIdx].value > 0);
  return evalChannelAt(timeline.channels[group], timeS, palette);
}

/** Evaluate full DefaultEnvironment lighting state at `timeS` deterministically. */
export function evaluateLightsAtTime(
  timeline: LightTimeline,
  timeS: number,
  colors?: MapColors,
): LightsState {
  const boostIdx = lastIndexAtOrBefore(timeline.boosts, timeS);
  const palette = lightPalette(colors, boostIdx >= 0 && timeline.boosts[boostIdx].value > 0);
  return {
    groups: {
      0: evalChannelAt(timeline.channels[0], timeS, palette),
      1: evalChannelAt(timeline.channels[1], timeS, palette),
      2: evalChannelAt(timeline.channels[2], timeS, palette),
      3: evalChannelAt(timeline.channels[3], timeS, palette),
      4: evalChannelAt(timeline.channels[4], timeS, palette),
    },
    ringRotation: evalRingValue(timeline.ringSpins, timeS, 0),
    ringSpacing: evalRingValue(timeline.ringZooms, timeS, 6.0),
    leftLaserPhase: evalLaserPhase(timeline.leftLaserSpeeds, timeS),
    rightLaserPhase: evalLaserPhase(timeline.rightLaserSpeeds, timeS),
  };
}
