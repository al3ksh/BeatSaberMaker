import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowLeft,
  Camera,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Disc3,
  EyeOff,
  FolderOpen,
  Keyboard,
  Maximize,
  Pause,
  Play,
  Repeat,
  Sparkles,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { EN, RANK_LABELS_EN } from "../../i18n/en";
import type { MapColors, ViewerMapPackage } from "../../types";
import { cn } from "../../components/ui/primitives";
import {
  PLAYBACK_RATES,
  ViewerAudioPlayer,
  type PlaybackRate,
} from "../audioPlayer";
import {
  clampVolumePercent,
  sliderToHitsoundGain,
  sliderToMusicGain,
} from "../audioVolume";
import type { CameraPreset } from "../geometry";
import { extractHitsoundTimes } from "../hitsound";
import { computeLocalNps, parseDifficultyData } from "../parser";
import {
  SEEK_OVERLAY_DURATION_MS,
  SEEK_STEP_SEC,
  accumulateSeekOverlay,
  formatSeekOverlayText,
  type SeekOverlayState,
} from "../seekOverlay";
import { densityBins, stepBeatTime, withLoopEdge, type LoopRange } from "../playback";
import { VIEWER_TEXT } from "../strings";
import { Control, PANEL, VIEWER_FONT } from "./controls";
import { buildTempoMap, computeJumpMetrics, secondsToBeat } from "../timing";
import type { JumpMetrics, ParsedDifficultyData } from "../types";
import {
  loadViewerPrefs,
  saveHitsoundEnabled,
  saveHitsoundVolumePercent,
  saveMusicVolumePercent,
  saveQualityMode,
  type ViewerQualityMode,
} from "../viewerPrefs";
import { TimelineScrubber } from "./TimelineScrubber";
import { ViewerScene } from "./ViewerScene";

const MemoViewerScene = React.memo(ViewerScene);

interface ParsedDiffEntry {
  colors?: MapColors;
  key: string;
  characteristic: string;
  rank: string;
  data: ParsedDifficultyData;
  jump: JumpMetrics;
}

interface PlayFlashState {
  icon: "play" | "pause";
  seq: number;
}

function formatTimeSec(sec: number, showDecimal = false): string {
  const safe = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  if (showDecimal) {
    const whole = Math.floor(rem);
    const tenths = Math.floor((rem - whole) * 10);
    return `${mins}:${String(whole).padStart(2, "0")}.${tenths}`;
  }
  const whole = Math.floor(rem);
  return `${mins}:${String(whole).padStart(2, "0")}`;
}

function computeFallbackDuration(data: ParsedDifficultyData): number {
  let maxT = 10;
  for (const n of data.notes) if (n.timeS > maxT) maxT = n.timeS;
  for (const b of data.bombs) if (b.timeS > maxT) maxT = b.timeS;
  for (const o of data.obstacles) if (o.endTimeS > maxT) maxT = o.endTimeS;
  for (const a of data.arcs) if (a.tailTimeS > maxT) maxT = a.tailTimeS;
  for (const c of data.chains) if (c.tailTimeS > maxT) maxT = c.tailTimeS;
  for (const e of data.lightEvents) if (e.timeS > maxT) maxT = e.timeS;
  return maxT + 3;
}

class SceneErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { error: boolean }
> {
  state = { error: false };
  static getDerivedStateFromError() {
    return { error: true };
  }
  render() {
    if (this.state.error) {
      return (
        <div className="h-full w-full flex items-center justify-center text-sm text-zinc-400">
          WebGL 3D context could not be initialized.
        </div>
      );
    }
    return this.props.children;
  }
}

export interface MapViewerProps {
  folder: string;
  onClose: () => void;
  onSwitchFolder: (nextFolder: string) => void;
}

export function MapViewer({ folder, onClose, onSwitchFolder }: MapViewerProps) {
  const initialPrefs = useMemo(() => loadViewerPrefs(), []);

  const [pkg, setPkg] = useState<ViewerMapPackage | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selectedDiffKey, setSelectedDiffKey] = useState<string>("");
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("player");
  const [cameraReset, setCameraReset] = useState(0);
  const [loop, setLoop] = useState<LoopRange | null>(null);
  const [hudHidden, setHudHidden] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [qualityMode, setQualityMode] = useState<ViewerQualityMode>(initialPrefs.qualityMode);

  const [isPlaying, setIsPlaying] = useState(false);
  const [duration, setDuration] = useState(1);
  const [audioDecoded, setAudioDecoded] = useState(true);
  const [playbackRate, setPlaybackRate] = useState<PlaybackRate>(1);
  const [musicVolumePercent, setMusicVolumePercent] = useState(initialPrefs.musicVolumePercent);
  const [muted, setMuted] = useState(false);
  const [hitsoundEnabled, setHitsoundEnabled] = useState(initialPrefs.hitsoundEnabled);
  const [hitsoundVolumePercent, setHitsoundVolumePercent] = useState(
    initialPrefs.hitsoundVolumePercent,
  );

  const [hudTime, setHudTime] = useState(0);
  const [seekOverlay, setSeekOverlay] = useState<SeekOverlayState | null>(null);
  const [playFlash, setPlayFlash] = useState<PlayFlashState | null>(null);

  const rootRef = useRef<HTMLDivElement>(null);
  const loopRef = useRef<LoopRange | null>(null);
  loopRef.current = loop;
  const playerRef = useRef<ViewerAudioPlayer | null>(null);
  const seekTimerRef = useRef<number | null>(null);
  const playFlashTimerRef = useRef<number | null>(null);

  if (!playerRef.current) {
    playerRef.current = new ViewerAudioPlayer();
    playerRef.current.setVolume(sliderToMusicGain(initialPrefs.musicVolumePercent));
    playerRef.current.setHitsoundEnabled(initialPrefs.hitsoundEnabled);
    playerRef.current.setHitsoundVolume(sliderToHitsoundGain(initialPrefs.hitsoundVolumePercent));
  }

  const parsedDiffs = useMemo<ParsedDiffEntry[]>(() => {
    if (!pkg) return [];
    const baseTempo = buildTempoMap(pkg.bpm, pkg.songTimeOffset, []);
    return pkg.difficulties.map((d, idx) => {
      const data = parseDifficultyData(d.raw, baseTempo);
      const jump = computeJumpMetrics(pkg.bpm, d.njs, d.njsOffset, d.rank);
      return {
        key: `${d.characteristic}:${d.rank}:${idx}`,
        characteristic: d.characteristic,
        rank: d.rank,
        colors: d.colors,
        data,
        jump,
      };
    });
  }, [pkg]);

  const activeDiff = useMemo(() => {
    if (parsedDiffs.length === 0) return null;
    return parsedDiffs.find((d) => d.key === selectedDiffKey) ?? parsedDiffs[0];
  }, [parsedDiffs, selectedDiffKey]);

  const density = useMemo(
    () => densityBins(activeDiff?.data.notes ?? [], duration, 240),
    [activeDiff, duration],
  );

  useEffect(() => {
    const player = playerRef.current;
    if (!player) return;
    const hitTimes = activeDiff ? extractHitsoundTimes(activeDiff.data.notes) : [];
    player.setNoteHitTimes(hitTimes);
  }, [activeDiff]);

  useEffect(() => {
    let active = true;
    const player = playerRef.current!;
    setLoading(true);
    setLoadError(null);
    setIsPlaying(false);
    setHudTime(0);
    setLoop(null);

    window.bsm
      .readMapForViewer(folder)
      .then(async (loaded) => {
        if (!active) return;
        setPkg(loaded);

        const baseTempo = buildTempoMap(loaded.bpm, loaded.songTimeOffset, []);
        const firstRaw = loaded.difficulties[0];
        const fallbackDur = firstRaw
          ? computeFallbackDuration(parseDifficultyData(firstRaw.raw, baseTempo))
          : 60;

        if (loaded.difficulties.length > 0) {
          let pickIdx = 0;
          let bestScore = -1;
          loaded.difficulties.forEach((d, idx) => {
            const score = (d.characteristic === "Standard" ? 100 : 0) + d.difficultyRank;
            if (score > bestScore) {
              bestScore = score;
              pickIdx = idx;
            }
          });
          const picked = loaded.difficulties[pickIdx];
          setSelectedDiffKey(`${picked.characteristic}:${picked.rank}:${pickIdx}`);
        }

        const ok = await player.load(loaded.audioBytes, fallbackDur);
        if (!active) return;
        setAudioDecoded(ok);
        setDuration(player.duration);
        setHudTime(0);
        setLoading(false);
      })
      .catch(() => {
        if (!active) return;
        setLoadError(EN.viewer.loadError);
        setLoading(false);
      });

    return () => {
      active = false;
      player.pause();
    };
  }, [folder]);

  useEffect(() => {
    const player = playerRef.current!;
    player.onEnded(() => {
      setIsPlaying(false);
      setHudTime(player.duration);
    });
    return () => {
      if (seekTimerRef.current !== null) window.clearTimeout(seekTimerRef.current);
      if (playFlashTimerRef.current !== null) window.clearTimeout(playFlashTimerRef.current);
      void player.dispose();
    };
  }, []);

  useEffect(() => {
    let rafId = 0;
    let lastUiUpdate = 0;
    const tick = (now: number) => {
      const player = playerRef.current;
      if (player) {
        const range = loopRef.current;
        if (range && player.isPlaying && player.getCurrentTime() >= range.end) {
          void player.seek(range.start);
        }
        player.tickHitsounds();
        if (now - lastUiUpdate >= 45) {
          lastUiUpdate = now;
          const t = player.getCurrentTime();
          setHudTime(t);
          if (player.isPlaying !== isPlaying) {
            setIsPlaying(player.isPlaying);
          }
        }
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying]);

  const getTimeS = useCallback(() => playerRef.current?.getCurrentTime() ?? 0, []);

  const triggerPlayFlash = useCallback((nextPlaying: boolean) => {
    setPlayFlash((prev) => ({
      icon: nextPlaying ? "play" : "pause",
      seq: (prev?.seq ?? 0) + 1,
    }));
    if (playFlashTimerRef.current !== null) {
      window.clearTimeout(playFlashTimerRef.current);
    }
    playFlashTimerRef.current = window.setTimeout(() => {
      setPlayFlash(null);
    }, 480);
  }, []);

  const togglePlay = useCallback(
    async (withFlash = false) => {
      const player = playerRef.current;
      if (!player || loading || loadError) return;
      if (player.isPlaying) {
        player.pause();
        setIsPlaying(false);
        setHudTime(player.getCurrentTime());
        if (withFlash) triggerPlayFlash(false);
      } else {
        await player.play();
        setIsPlaying(player.isPlaying);
        if (withFlash) triggerPlayFlash(true);
      }
    },
    [loading, loadError, triggerPlayFlash],
  );

  const seekTo = useCallback(async (nextSec: number) => {
    const player = playerRef.current;
    if (!player) return;
    await player.seek(nextSec);
    setHudTime(player.getCurrentTime());
  }, []);

  const stepSeekWithOverlay = useCallback(
    (direction: -1 | 1) => {
      const player = playerRef.current;
      if (!player || loading || loadError) return;
      const cur = player.getCurrentTime();
      void seekTo(cur + direction * SEEK_STEP_SEC);

      const now = performance.now();
      setSeekOverlay((prev) => accumulateSeekOverlay(prev, direction, now));
      if (seekTimerRef.current !== null) {
        window.clearTimeout(seekTimerRef.current);
      }
      seekTimerRef.current = window.setTimeout(() => {
        setSeekOverlay(null);
      }, SEEK_OVERLAY_DURATION_MS);
    },
    [loading, loadError, seekTo],
  );

  const changeRate = useCallback((rate: PlaybackRate) => {
    setPlaybackRate(rate);
    playerRef.current?.setPlaybackRate(rate);
  }, []);

  const changeVolume = useCallback((percent: number) => {
    const clamped = clampVolumePercent(percent);
    setMusicVolumePercent(clamped);
    setMuted(clamped === 0);
    saveMusicVolumePercent(clamped);
    playerRef.current?.setVolume(sliderToMusicGain(clamped));
  }, []);

  const toggleMute = useCallback(() => {
    const nextMuted = !muted;
    setMuted(nextMuted);
    playerRef.current?.setVolume(nextMuted ? 0 : sliderToMusicGain(musicVolumePercent));
  }, [muted, musicVolumePercent]);

  const toggleHitsound = useCallback(() => {
    const next = !hitsoundEnabled;
    setHitsoundEnabled(next);
    saveHitsoundEnabled(next);
    playerRef.current?.setHitsoundEnabled(next);
  }, [hitsoundEnabled]);

  const changeHitsoundVolume = useCallback(
    (percent: number) => {
      const clamped = clampVolumePercent(percent);
      setHitsoundVolumePercent(clamped);
      saveHitsoundVolumePercent(clamped);
      if (clamped > 0 && !hitsoundEnabled) {
        setHitsoundEnabled(true);
        saveHitsoundEnabled(true);
        playerRef.current?.setHitsoundEnabled(true);
      }
      playerRef.current?.setHitsoundVolume(sliderToHitsoundGain(clamped));
    },
    [hitsoundEnabled],
  );

  const toggleQualityMode = useCallback(() => {
    setQualityMode((prev) => {
      const next: ViewerQualityMode = prev === "high" ? "fast" : "high";
      saveQualityMode(next);
      return next;
    });
  }, []);

  const stepBeat = useCallback(
    (direction: -1 | 1) => {
      const player = playerRef.current;
      if (!player || !activeDiff) return;
      void seekTo(stepBeatTime(player.getCurrentTime(), activeDiff.data.tempo, direction));
    },
    [activeDiff, seekTo],
  );

  const stepRate = useCallback(
    (direction: -1 | 1) => {
      const next = PLAYBACK_RATES[PLAYBACK_RATES.indexOf(playbackRate) + direction];
      if (next !== undefined) changeRate(next);
    },
    [playbackRate, changeRate],
  );

  const setLoopEdge = useCallback((edge: "start" | "end") => {
    const player = playerRef.current;
    if (!player) return;
    setLoop((prev) => withLoopEdge(prev, edge, player.getCurrentTime(), player.duration));
  }, []);

  const toggleLoop = useCallback(() => {
    const player = playerRef.current;
    if (!player || !activeDiff) return;
    const start = player.getCurrentTime();
    let end = start;
    for (let i = 0; i < 4; i += 1) end = stepBeatTime(end, activeDiff.data.tempo, 1);
    setLoop((prev) => (prev ? null : { start, end: Math.min(end, player.duration) }));
  }, [activeDiff]);

  const toggleFullscreen = useCallback(() => {
    if (document.fullscreenElement) void document.exitFullscreen?.();
    else void rootRef.current?.requestFullscreen?.();
  }, []);

  const pickCamera = useCallback((preset: CameraPreset) => {
    setCameraPreset(preset);
    setCameraReset((n) => n + 1);
  }, []);

  useEffect(() => {
    function onKeyDown(ev: KeyboardEvent) {
      const tag = (ev.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" && (ev.target as HTMLInputElement).type !== "range") return;
      if (tag === "TEXTAREA" || tag === "SELECT") return;
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;

      const actions: Record<string, () => void> = {
        Escape: () => {
          if (helpOpen) setHelpOpen(false);
          else if (document.fullscreenElement) void document.exitFullscreen?.();
          else onClose();
        },
        Space: () => {
          if (!ev.repeat) void togglePlay(true);
        },
        ArrowLeft: () => stepSeekWithOverlay(-1),
        ArrowRight: () => stepSeekWithOverlay(1),
        ArrowUp: () => stepRate(1),
        ArrowDown: () => stepRate(-1),
        Comma: () => stepBeat(-1),
        Period: () => stepBeat(1),
        BracketLeft: () => setLoopEdge("start"),
        BracketRight: () => setLoopEdge("end"),
        KeyL: toggleLoop,
        KeyH: () => setHudHidden((v) => !v),
        KeyF: toggleFullscreen,
        KeyV: () => pickCamera("player"),
        Slash: () => setHelpOpen((v) => !v),
        F1: () => setHelpOpen((v) => !v),
      };
      const action = actions[ev.code];
      if (!action) return;
      ev.preventDefault();
      action();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    helpOpen,
    onClose,
    togglePlay,
    stepSeekWithOverlay,
    stepRate,
    stepBeat,
    setLoopEdge,
    toggleLoop,
    toggleFullscreen,
    pickCamera,
  ]);

  async function handlePickFolder() {
    const picked = await window.bsm.pickFolder(EN.viewer.openMapFolder);
    if (picked) {
      onSwitchFolder(picked);
    }
  }

  const currentBeat = activeDiff ? secondsToBeat(hudTime, activeDiff.data.tempo) : 0;
  const localNps = activeDiff ? computeLocalNps(activeDiff.data.notes, hudTime) : 0;

  return (
    <div
      ref={rootRef}
      data-testid="map-viewer"
      style={VIEWER_FONT}
      className="fixed inset-0 z-50 flex select-none flex-col bg-[#1c1a22] text-[#f3f1f7]"
    >
      {/* Top Bar */}
      <header
        className={cn(
          "flex shrink-0 flex-wrap items-center justify-between gap-2.5 border-b border-[#3d3a47] px-4 py-2",
          hudHidden && "hidden",
        )}
      >
        <div className="flex min-w-0 items-center gap-3">
          <Control onClick={onClose}>
            <ArrowLeft className="h-3.5 w-3.5" />
            {EN.viewer.back}
          </Control>

          {pkg?.coverDataUrl ? (
            <img
              src={pkg.coverDataUrl}
              alt={pkg.title}
              className="h-8 w-8 shrink-0 rounded border border-[#3d3a47] object-cover"
            />
          ) : (
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded border border-[#3d3a47] bg-[#25232c]">
              <Disc3 className="h-4 w-4 text-[#aca7b9]" />
            </div>
          )}

          <div className="min-w-0">
            <div className="truncate text-sm font-semibold">{pkg?.title ?? EN.viewer.title}</div>
            <div className="flex items-center gap-2 truncate text-[11px] text-[#aca7b9]">
              <span>{pkg?.artist ?? ""}</span>
              {pkg && <span>{Math.round(pkg.bpm)} BPM</span>}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {parsedDiffs.length > 0 && (
            <div className="flex items-center gap-1">
              {parsedDiffs.map((d) => {
                const label =
                  d.characteristic !== "Standard"
                    ? `${d.characteristic} ${RANK_LABELS_EN[d.rank] ?? d.rank}`
                    : (RANK_LABELS_EN[d.rank] ?? d.rank);
                return (
                  <Control
                    key={d.key}
                    active={d.key === activeDiff?.key}
                    onClick={() => setSelectedDiffKey(d.key)}
                  >
                    {label}
                  </Control>
                );
              })}
            </div>
          )}

          <div className="flex items-center gap-1 border-l border-[#3d3a47] pl-2">
            {(["player", "side", "top"] as const).map((preset) => (
              <Control
                key={preset}
                active={cameraPreset === preset}
                onClick={() => pickCamera(preset)}
              >
                {preset === "player" && <Camera className="h-3 w-3" />}
                {EN.viewer.cameras[preset]}
              </Control>
            ))}
          </div>

          <Control
            data-testid="viewer-quality-toggle"
            active={qualityMode === "high"}
            onClick={toggleQualityMode}
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>
              {EN.viewer.qualityLabel}:{" "}
              {qualityMode === "high" ? EN.viewer.qualityHigh : EN.viewer.qualityFast}
            </span>
          </Control>

          <Control onClick={handlePickFolder}>
            <FolderOpen className="h-3.5 w-3.5" />
            {EN.viewer.openMapFolder}
          </Control>
        </div>
      </header>

      {/* Main 3D Canvas + HUD */}
      <div className="relative flex-1 min-h-0 overflow-hidden bg-[#03040a]">
        {loading ? (
          <div className="h-full w-full flex flex-col items-center justify-center gap-3 text-sm text-zinc-400">
            <Disc3 className="h-8 w-8 text-[#3f9ce2] animate-spin" />
            <span>{EN.viewer.loadingMap}</span>
          </div>
        ) : loadError ? (
          <div className="h-full w-full flex flex-col items-center justify-center gap-3 text-sm text-red-300 px-6 text-center">
            <p>{loadError}</p>
            <Control onClick={handlePickFolder}>
              <FolderOpen className="h-4 w-4" />
              {EN.viewer.openMapFolder}
            </Control>
          </div>
        ) : !activeDiff ? (
          <div className="h-full w-full flex items-center justify-center text-sm text-zinc-400">
            {EN.viewer.noDifficulties}
          </div>
        ) : (
          <>
            <SceneErrorBoundary>
              <MemoViewerScene
                difficulty={activeDiff.data}
                colors={activeDiff.colors}
                environment={pkg?.environment}
                njs={activeDiff.jump.njs}
                halfJumpDurationSec={activeDiff.jump.halfJumpDurationSec}
                cameraPreset={cameraPreset}
                cameraReset={cameraReset}
                qualityMode={qualityMode}
                getTimeS={getTimeS}
              />
            </SceneErrorBoundary>

            {/* Top-left HUD: time, beat, local NPS */}
            <div
              className={cn(
                PANEL,
                "pointer-events-none absolute left-3 top-3 flex items-center gap-3 px-2.5 py-1.5 text-xs tabular-nums",
                hudHidden && "hidden",
              )}
            >
              <div data-testid="viewer-time" className="font-semibold">
                {formatTimeSec(hudTime, true)} / {formatTimeSec(duration, false)}
              </div>
              <div data-testid="viewer-beat" className="text-[#aca7b9]">
                {EN.viewer.stats.beat} {currentBeat.toFixed(1)}
              </div>
              <div data-testid="viewer-nps" className="text-[#aca7b9]">
                {localNps} {EN.viewer.stats.nps}
              </div>
            </div>

            {/* Top-right HUD: map numbers */}
            <div
              className={cn(
                PANEL,
                "pointer-events-none absolute right-3 top-3 flex flex-wrap items-center gap-3 px-2.5 py-1.5 text-xs tabular-nums text-[#aca7b9]",
                hudHidden && "hidden",
              )}
            >
              <span className="font-semibold text-[#f3f1f7]">
                {RANK_LABELS_EN[activeDiff.rank] ?? activeDiff.rank}
              </span>
              <span>
                NJS {activeDiff.jump.njs.toFixed(1)} · HJD {activeDiff.jump.hjdBeats.toFixed(2)}b
              </span>
              <span>
                {EN.viewer.stats.notes}: {activeDiff.data.notes.length}
              </span>
              {(
                [
                  ["arcs", activeDiff.data.arcs.length],
                  ["chains", activeDiff.data.chains.length],
                  ["walls", activeDiff.data.obstacles.length],
                  ["bombs", activeDiff.data.bombs.length],
                  ["lights", activeDiff.data.lightEvents.length],
                ] as const
              ).map(
                ([key, count]) =>
                  count > 0 && (
                    <span key={key}>
                      {EN.viewer.stats[key]}: {count}
                    </span>
                  ),
              )}
            </div>

            {hudHidden && (
              <div
                className={cn(
                  PANEL,
                  "pointer-events-none absolute bottom-3 right-3 px-2 py-1 text-[11px] text-[#aca7b9] opacity-70",
                )}
              >
                {VIEWER_TEXT.hudHidden}
              </div>
            )}

            {helpOpen && (
              <div
                data-testid="viewer-help-panel"
                className={cn(PANEL, "absolute bottom-3 right-3 z-10 w-72 p-3 text-xs")}
              >
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-semibold">{VIEWER_TEXT.help}</span>
                  <button
                    type="button"
                    aria-label="Close help"
                    className="cursor-pointer text-[#aca7b9] hover:text-[#f3f1f7]"
                    onClick={() => setHelpOpen(false)}
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
                {VIEWER_TEXT.keys.map(([key, what]) => (
                  <div key={key} className="flex justify-between gap-3 py-0.5">
                    <span className="whitespace-pre text-[#f3f1f7]">{key}</span>
                    <span className="text-right text-[#aca7b9]">{what}</span>
                  </div>
                ))}
              </div>
            )}

            {/* YouTube-style ±5s Seek Ripple Overlay */}
            {seekOverlay && (
              <div
                data-testid="viewer-seek-overlay"
                className={cn(
                  "pointer-events-none absolute top-1/2 -translate-y-1/2 h-28 w-28 flex items-center justify-center",
                  seekOverlay.direction < 0 ? "left-10" : "right-10",
                )}
              >
                <motion.div
                  key={seekOverlay.seq}
                  initial={{ opacity: 0.96, scale: 0.92 }}
                  animate={{ opacity: 0, scale: 1.05 }}
                  transition={{ duration: SEEK_OVERLAY_DURATION_MS / 1000, ease: "easeOut" }}
                  className="relative h-full w-full rounded-full bg-black/55 border border-white/15 flex items-center justify-center"
                >
                  <motion.div
                    initial={{ opacity: 0.5, scale: 0.72 }}
                    animate={{ opacity: 0, scale: 1.45 }}
                    transition={{ duration: SEEK_OVERLAY_DURATION_MS / 1000, ease: "easeOut" }}
                    className="absolute inset-0 rounded-full border border-white/30"
                  />
                  <span className="relative text-xs font-semibold text-white tracking-wide text-center px-2">
                    {formatSeekOverlayText(seekOverlay.direction, seekOverlay.amountSec)}
                  </span>
                </motion.div>
              </div>
            )}

            {/* YouTube-style Space Play/Pause Centered Flash */}
            <AnimatePresence>
              {playFlash && (
                // Centering lives on the wrapper: framer-motion's `scale` writes `transform` and
                // would wipe out Tailwind's translate-based centering on the scaled element.
                <motion.div
                  key={playFlash.seq}
                  exit={{ opacity: 0 }}
                  className="pointer-events-none absolute inset-0 flex items-center justify-center"
                >
                  <motion.div
                    data-testid="viewer-play-flash"
                    initial={{ opacity: 0.95, scale: 0.85 }}
                    animate={{ opacity: 0, scale: 1.3 }}
                    transition={{ duration: 0.45, ease: "easeOut" }}
                    className="h-16 w-16 rounded-full bg-black/60 border border-white/20 flex items-center justify-center text-white"
                  >
                    {playFlash.icon === "play" ? (
                      <Play className="h-7 w-7 fill-white translate-x-0.5" />
                    ) : (
                      <Pause className="h-7 w-7 fill-white" />
                    )}
                  </motion.div>
                </motion.div>
              )}
            </AnimatePresence>

            {/* Notices (no audio / variable BPM) */}
            {(!audioDecoded || activeDiff.data.hasBpmChanges) && (
              <div className="pointer-events-none absolute bottom-3 left-3 flex flex-col gap-1 rounded border border-[#3d3a47] bg-[#1c1a22] px-2.5 py-1 text-[11px] text-[#e2b145]">
                {!audioDecoded && <span>{EN.viewer.noAudioNotice}</span>}
                {activeDiff.data.hasBpmChanges && <span>{EN.viewer.bpmChangesNotice}</span>}
              </div>
            )}
          </>
        )}
      </div>

      {/* Bottom Transport Controls */}
      <footer
        className={cn(
          "flex shrink-0 flex-col gap-2 border-t border-[#3d3a47] px-4 py-2",
          hudHidden && "hidden",
        )}
      >
        <TimelineScrubber
          currentTime={hudTime}
          duration={duration}
          disabled={loading || Boolean(loadError)}
          density={density}
          loop={loop}
          onSeek={(sec) => void seekTo(sec)}
        />

        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <div className="flex items-center gap-1">
            <Control
              primary
              onClick={() => void togglePlay(false)}
              aria-label={isPlaying ? EN.viewer.pause : EN.viewer.play}
              disabled={loading || Boolean(loadError)}
              className="min-w-20"
            >
              {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {isPlaying ? EN.viewer.pause : EN.viewer.play}
            </Control>
            <Control
              data-testid="viewer-step-back"
              title={`${VIEWER_TEXT.stepBack} (,)`}
              aria-label={VIEWER_TEXT.stepBack}
              onClick={() => stepBeat(-1)}
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </Control>
            <Control
              data-testid="viewer-step-forward"
              title={`${VIEWER_TEXT.stepForward} (.)`}
              aria-label={VIEWER_TEXT.stepForward}
              onClick={() => stepBeat(1)}
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </Control>
          </div>

          <div className="flex items-center gap-0.5">
            {PLAYBACK_RATES.map((r) => (
              <Control
                key={r}
                active={playbackRate === r}
                onClick={() => changeRate(r)}
                className="px-1.5 text-[11px] tabular-nums"
              >
                {r}x
              </Control>
            ))}
          </div>

          <div className="flex items-center gap-1">
            <Control
              data-testid="viewer-loop-start"
              title={`${VIEWER_TEXT.loopStart} ([)`}
              onClick={() => setLoopEdge("start")}
            >
              [
            </Control>
            <Control
              data-testid="viewer-loop-toggle"
              title={loop ? VIEWER_TEXT.loopClear : "Loop 4 beats (L)"}
              aria-pressed={Boolean(loop)}
              active={Boolean(loop)}
              onClick={toggleLoop}
            >
              <Repeat className="h-3.5 w-3.5" />
            </Control>
            <Control
              data-testid="viewer-loop-end"
              title={`${VIEWER_TEXT.loopEnd} (])`}
              onClick={() => setLoopEdge("end")}
            >
              ]
            </Control>
          </div>

          {/* Music Volume */}
          <div className="ml-auto flex shrink-0 items-center gap-1.5" title={EN.viewer.volumeLabel}>
            <button
              type="button"
              onClick={toggleMute}
              aria-label={EN.viewer.volumeLabel}
              className="shrink-0 cursor-pointer p-1 text-[#aca7b9] hover:text-[#f3f1f7]"
            >
              {muted || musicVolumePercent === 0 ? (
                <VolumeX className="h-4 w-4" />
              ) : (
                <Volume2 className="h-4 w-4" />
              )}
            </button>
            <input
              data-testid="viewer-volume-slider"
              type="range"
              aria-label={EN.viewer.volumeLabel}
              min={0}
              max={100}
              step={1}
              value={muted ? 0 : musicVolumePercent}
              onInput={(e) => changeVolume(Number((e.target as HTMLInputElement).value))}
              onChange={(e) => changeVolume(Number(e.target.value))}
              className="w-20 cursor-pointer accent-[#f3f1f7]"
            />
            <span
              data-testid="viewer-volume-percent"
              className="w-9 shrink-0 text-right text-[11px] tabular-nums text-[#aca7b9]"
            >
              {muted ? 0 : musicVolumePercent}%
            </span>
          </div>

          {/* Hitsound Toggle + Separate Volume Slider */}
          <div className="flex shrink-0 items-center gap-1.5" title={EN.viewer.hitsoundLabel}>
            <Control
              data-testid="viewer-hitsound-toggle"
              active={hitsoundEnabled}
              onClick={toggleHitsound}
              aria-pressed={hitsoundEnabled}
              aria-label={EN.viewer.hitsoundLabel}
            >
              <Crosshair className="h-3 w-3" />
              <span>Hit</span>
            </Control>
            <input
              data-testid="viewer-hitsound-volume"
              type="range"
              aria-label={EN.viewer.hitsoundVolumeLabel}
              min={0}
              max={100}
              step={1}
              value={hitsoundEnabled ? hitsoundVolumePercent : 0}
              onInput={(e) => changeHitsoundVolume(Number((e.target as HTMLInputElement).value))}
              onChange={(e) => changeHitsoundVolume(Number(e.target.value))}
              className="w-20 cursor-pointer accent-[#f3f1f7]"
            />
            <span
              data-testid="viewer-hitsound-percent"
              className="w-9 shrink-0 text-right text-[11px] tabular-nums text-[#aca7b9]"
            >
              {hitsoundEnabled ? hitsoundVolumePercent : 0}%
            </span>
          </div>

          <div className="flex items-center gap-1">
            <Control
              data-testid="viewer-hide-hud"
              title={`${VIEWER_TEXT.hideHud} (H)`}
              aria-label={VIEWER_TEXT.hideHud}
              onClick={() => setHudHidden(true)}
            >
              <EyeOff className="h-3.5 w-3.5" />
            </Control>
            <Control
              data-testid="viewer-fullscreen"
              title={`${VIEWER_TEXT.fullscreen} (F)`}
              aria-label={VIEWER_TEXT.fullscreen}
              onClick={toggleFullscreen}
            >
              <Maximize className="h-3.5 w-3.5" />
            </Control>
            <Control
              data-testid="viewer-help"
              title={`${VIEWER_TEXT.help} (?)`}
              aria-label={VIEWER_TEXT.help}
              active={helpOpen}
              onClick={() => setHelpOpen((v) => !v)}
            >
              <Keyboard className="h-3.5 w-3.5" />
            </Control>
          </div>
        </div>
      </footer>
    </div>
  );
}
