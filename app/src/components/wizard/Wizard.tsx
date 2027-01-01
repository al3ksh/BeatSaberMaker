import { Activity, Mountain, Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type React from "react";
import {
  EN,
  ENVIRONMENT_LABELS_EN,
  environmentLabel,
  extractErrorCode,
  formatErrorEn,
} from "../../i18n/en";
import { type HandColors, coverColors, customColors } from "../../lib/coverColors";
import { EXAMPLE_TRACK } from "../../lib/exampleTrack";
import { PACK_DEFAULT_CONFIG, finalizeConfig } from "../../lib/mapConfig";
import { CUT, calm } from "../../lib/motion";
import { stageOf } from "../../scene/stages";
import type { ColorPalette, Games, LibraryEntry, MapGenerationConfig } from "../../types";
import { type BackdropState, useBackdrop } from "../Backdrop";
import { NoteIcon } from "../icons";
import { type SetupState, SetupStage, SetupStrip } from "../Setup";
import { Facts, Screen, mapColors, titleSize, useDensity } from "../layout";
import { StepMap } from "./StepMap";
import { EMPTY_SONG, type SongDraft, StepSong, type StepSongProps, fromFile } from "./StepSong";

const SEED_MAX = 2_000_000_000;
const S = EN.wizard.song;
/** The time the button and the cover need before the queue opens. */
const LEAVE_MS = 430;

export interface WizardProps {
  /** What this PC still needs before a map can be made. */
  setup?: SetupState | null;
  regenerateTarget: LibraryEntry | null;
  /** Data URL of the target's cover. */
  regenerateCover?: string | null;
  environments?: string[];
  palettes?: ColorPalette[];
  games?: Games;
  onUseGame?: (customLevels: string) => void;
  /** Kept mounted while another tab is shown, so the search and the choices stay. */
  hidden?: boolean;
  /** The saved maps, newest first; undefined until they are read. */
  library?: LibraryEntry[];
  covers?: Record<string, string>;
  /** Maps in the queue now. */
  queued?: number;
  onOpenMap?: (entry: LibraryEntry) => void;
  onClearRegenerate: () => void;
  onGoToQueue?: () => void;
  onMapMenu?: StepSongProps["onMapMenu"];
  onSongMenu?: StepSongProps["onSongMenu"];
}

/** The chosen song's cover flies from the list to the Queue tab. */
function flyToQueue(root: HTMLElement | null) {
  const from = root?.querySelector<HTMLImageElement>('.row[aria-pressed="true"] img');
  const to = document.querySelector('[data-tab="queue"]')?.getBoundingClientRect();
  if (!from || !to || calm()) return;
  const r = from.getBoundingClientRect();
  const cover = from.cloneNode() as HTMLElement;
  cover.className = "fly";
  Object.assign(cover.style, {
    left: `${r.left}px`,
    top: `${r.top}px`,
    width: `${r.width}px`,
    height: `${r.height}px`,
  });
  document.body.append(cover);
  cover.animate(
    [
      { transform: "none" },
      { transform: `translate(${to.left - r.left}px,${to.top - r.top + 14}px) scale(.25)`, opacity: 0.6 },
    ],
    { duration: LEAVE_MS, easing: CUT },
  ).onfinish = () => cover.remove();
}

function LatestMap({ entry, onOpen }: { entry: LibraryEntry; onOpen?: (entry: LibraryEntry) => void }) {
  const notes = entry.levels[entry.levels.length - 1]?.nNotes;
  return (
    <>
      <p className="over">
        <i className="dot" />
        {S.latestMap}
      </p>
      <h2 style={{ fontSize: titleSize(entry.title) }}>{entry.title}</h2>
      <Facts>
        <span>
          <Activity />
          {Math.round(entry.bpm)} BPM
        </span>
        {notes !== undefined && (
          <span>
            <NoteIcon />
            {notes} {EN.library.stats.notes}
          </span>
        )}
        <span>
          <Mountain />
          {ENVIRONMENT_LABELS_EN[entry.environment] ?? environmentLabel(entry.environment)}
        </span>
      </Facts>
      {onOpen && (
        <div className="go">
          <button type="button" className="btn" onClick={() => onOpen(entry)}>
            <Play />
            {EN.library.openMap}
          </button>
        </div>
      )}
    </>
  );
}

export function Wizard({
  setup,
  regenerateTarget,
  regenerateCover,
  environments,
  palettes,
  games,
  onUseGame,
  hidden,
  library,
  covers,
  queued,
  onOpenMap,
  onClearRegenerate,
  onGoToQueue,
  onMapMenu,
  onSongMenu,
}: WizardProps) {
  const [song, setSong] = useState<SongDraft>(EMPTY_SONG);
  const [config, setConfig] = useState<MapGenerationConfig>(PACK_DEFAULT_CONFIG);
  const [submitting, setSubmitting] = useState(false);
  const [enqueueError, setEnqueueError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!regenerateTarget) return;
    setSong({
      sourceType: "cached",
      sourcePathOrUrl: regenerateTarget.audioCachePath,
      title: regenerateTarget.title,
      artist: regenerateTarget.artist,
      coverPath: regenerateTarget.coverCachePath,
      thumbnailUrl: regenerateCover ?? null,
    });
    setConfig({ ...regenerateTarget.config, styles: [] });
    setEnqueueError(null);
  }, [regenerateTarget]);

  const picked = Boolean(song.sourcePathOrUrl);

  /** The song on the page now, for work that started with another one. */
  const current = useRef(song.sourcePathOrUrl);
  current.current = song.sourcePathOrUrl;

  const [fromCover, setFromCover] = useState<HandColors | null>(null);
  useEffect(() => {
    let active = true;
    setFromCover(null);
    void coverColors(song.thumbnailUrl).then((found) => active && setFromCover(found));
    return () => {
      active = false;
    };
  }, [song.thumbnailUrl]);
  const latest = library?.[0];
  const density = useDensity(picked ? null : latest?.folder);

  let backdrop: BackdropState = {};
  if (picked) {
    const auto = fromCover && (config.colors ?? "auto") === "auto";
    backdrop = {
      cover: song.thumbnailUrl,
      colors: mapColors(null, auto ? customColors(fromCover) : config.colors, palettes),
    };
  } else if (latest && density?.sample) {
    backdrop = {
      cover: covers?.[latest.id],
      colors: mapColors(density, latest.colors, palettes),
      track: { sample: density.sample, bpm: latest.bpm, stage: stageOf(latest.environment) },
    };
  } else if (library && !latest) {
    // An example, until there is a map of one's own.
    backdrop = { track: { sample: EXAMPLE_TRACK, bpm: 87, stage: "rings" } };
  } else if (latest) {
    backdrop = { cover: covers?.[latest.id], dark: 0.4 };
  }
  useBackdrop(!hidden && library !== undefined, backdrop);

  /** Another song: what was set for the map being made again does not belong to it. */
  function pickSong(next: SongDraft) {
    if (regenerateTarget) {
      onClearRegenerate();
      setConfig(PACK_DEFAULT_CONFIG);
    }
    setEnqueueError(null);
    setSong(next);
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    const path = file && window.bsm.getDroppedFilePath(file);
    if (!path || !/\.(mp3|wav|ogg|flac|m4a|aac|opus|webm)$/i.test(path)) return;
    pickSong(fromFile(path));
  }

  async function handleEnqueue() {
    if (submitting) return;
    const sent = finalizeConfig(config);
    if (sent.seed <= 0) sent.seed = Math.floor(Math.random() * SEED_MAX) + 1;

    setSubmitting(true);
    setEnqueueError(null);
    // Another song can be picked meanwhile: then this page is its page.
    const stillHere = () => current.current === song.sourcePathOrUrl;
    const left = new Promise((resolve) => setTimeout(resolve, calm() ? 0 : LEAVE_MS));

    try {
      if ((sent.colors ?? "auto") === "auto") {
        const found = await coverColors(song.thumbnailUrl);
        if (found) sent.colors = customColors(found);
      }
      await window.bsm.enqueueGeneration({
        sourceType: song.sourceType,
        sourcePathOrUrl: song.sourcePathOrUrl,
        title: song.title,
        artist: song.artist || "Unknown",
        coverPath: song.coverPath,
        thumbnailUrl: song.thumbnailUrl,
        config: sent,
        regenerateId: regenerateTarget?.id,
      });
      if (stillHere()) flyToQueue(root.current);
      await left;
      if (!stillHere()) return;
      onClearRegenerate();
      setSong(EMPTY_SONG);
      setConfig(PACK_DEFAULT_CONFIG);
      onGoToQueue?.();
    } catch (err) {
      if (stillHere()) setEnqueueError(formatErrorEn(extractErrorCode(err)));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      ref={root}
      hidden={hidden}
      className={dragging ? "dropping" : undefined}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
      }}
      onDrop={handleDrop}
    >
      <Screen
        panel={
          <StepSong
            searchable={setup?.step !== "engine"}
            song={song}
            // The newest one is on the right, unless something else is there.
            recent={setup ? library : latest && library?.slice(1)}
            covers={covers}
            onOpenMap={onOpenMap}
            onChange={pickSong}
            onMapMenu={onMapMenu}
            onSongMenu={onSongMenu}
          />
        }
      >
        {picked ? (
          <StepMap
            key={song.sourcePathOrUrl}
            config={config}
            environments={environments}
            palettes={palettes}
            games={games}
            onUseGame={onUseGame}
            fromCover={fromCover}
            song={song}
            queued={queued}
            waitsFor={setup && EN.setup[setup.step === "engine" ? "startsWhenReady" : "startsWithFolder"]}
            error={enqueueError}
            isRegenerate={Boolean(regenerateTarget)}
            isSubmitting={submitting}
            onChange={setConfig}
            onSongChange={setSong}
            onGenerate={() => void handleEnqueue()}
          />
        ) : setup ? (
          library && <SetupStage key={setup.step} setup={setup} />
        ) : latest ? (
          <LatestMap key={latest.id} entry={latest} onOpen={onOpenMap} />
        ) : (
          library && <h2 style={{ fontSize: titleSize(S.first) }}>{S.first}</h2>
        )}
      </Screen>
      {setup && picked && <SetupStrip setup={setup} />}
      <div className="dropover" aria-hidden="true">
        <span>{S.dropHere}</span>
      </div>
    </div>
  );
}
