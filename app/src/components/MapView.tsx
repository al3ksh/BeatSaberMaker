import {
  Activity,
  ArrowLeft,
  Clock,
  Download,
  ExternalLink,
  FolderOpen,
  Mountain,
  Palette,
  Play,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type React from "react";
import { EN, ENVIRONMENT_LABELS_EN, RANK_LABELS_EN, environmentLabel } from "../i18n/en";
import { calm } from "../lib/motion";
import { stageOf } from "../scene/stages";
import type { ColorPalette, LibraryEntry, MapDensity } from "../types";
import { type BackdropState, useBackdrop } from "./Backdrop";
import { ArcIcon, BombIcon, NoteIcon, WallIcon } from "./icons";
import {
  Facts,
  type SaberColors,
  Screen,
  Strip,
  formatDuration,
  mapColors,
  titleSize,
  useDensity,
} from "./layout";

const L = EN.library;

export interface MapActionsProps {
  folder: string;
  title: string;
  onPreview?: (folder: string) => void;
  onRegenerate?: (immediate: boolean) => void;
  onDelete?: () => void;
  /** Puts the two main buttons side by side. */
  wide?: boolean;
}

/** What can be done with a finished map. Give it `key={folder}` so its messages belong to one map. */
export function MapActions({ folder, title, onPreview, onRegenerate, onDelete, wide }: MapActionsProps) {
  const [confirming, setConfirming] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function exportZip() {
    setNote(null);
    try {
      await window.bsm.exportMapZip(folder, title);
      setNote(L.exportedSuccess);
    } catch {
      // Cancelled save dialog.
    }
  }

  async function openInArcViewer() {
    setError(null);
    setNote(null);
    try {
      await window.bsm.openInArcViewer(folder);
      // The browser may ask once before the page can reach this PC.
      setNote(L.arcViewerOpened);
    } catch {
      setError(L.arcViewerFailed);
    }
  }

  return (
    <div className="acts">
      {note && <p role="status">{note}</p>}
      {error && <p className="error" role="alert">{error}</p>}
      <div className={wide ? "pair" : "acts"}>
        {onPreview && (
          <button type="button" className="btn pri" onClick={() => onPreview(folder)}>
            <Play />
            {L.preview}
          </button>
        )}
        <button type="button" className="btn" onClick={openInArcViewer}>
          <ExternalLink />
          {L.openInArcViewer}
        </button>
      </div>
      {confirming ? (
        <div className="pair">
          <button type="button" autoFocus className="btn" onClick={() => setConfirming(false)}>
            {EN.common.cancel}
          </button>
          <button
            type="button"
            className="btn danger"
            onClick={() => {
              setConfirming(false);
              onDelete?.();
            }}
          >
            {L.confirmDelete}
          </button>
        </div>
      ) : (
        <div className="tools">
          {onRegenerate && (
            <button
              type="button"
              className="tool redo"
              title={L.regenerateHint}
              onClick={(e) => onRegenerate(e.shiftKey)}
            >
              <RefreshCw />
              <small>{L.regenerate}</small>
            </button>
          )}
          <button type="button" className="tool" onClick={exportZip}>
            <Download />
            <small>{L.exportZip}</small>
          </button>
          <button
            type="button"
            className="tool"
            aria-label={L.openFolder}
            title={L.openFolder}
            onClick={() => window.bsm.openPath(folder)}
          >
            <FolderOpen />
            <small>{L.folder}</small>
          </button>
          {onDelete && (
            <button
              type="button"
              className="tool"
              title={`${L.delete} (${L.deleteHint})`}
              onClick={(e) => {
                if (e.shiftKey) onDelete();
                else setConfirming(true);
              }}
            >
              <Trash2 />
              <small>{L.delete}</small>
            </button>
          )}
        </div>
      )}
    </div>
  );
}

/** A number that runs to its new value. */
function Count({ to }: { to: number }) {
  const [shown, setShown] = useState(to);
  const from = useRef(0);
  useEffect(() => {
    const start = performance.now();
    const first = from.current;
    let frame = 0;
    const step = (now: number) => {
      const p = calm() ? 1 : Math.max(0, Math.min(1, (now - start) / 380));
      from.current = Math.round(first + (to - first) * (1 - (1 - p) ** 3));
      setShown(from.current);
      if (p < 1) frame = requestAnimationFrame(step);
    };
    step(start);
    return () => cancelAnimationFrame(frame);
  }, [to]);
  return <b>{shown}</b>;
}

export function MapFacts({
  bpm,
  environment,
  colors,
  colorsText,
  density,
}: {
  bpm: number;
  environment: string;
  colors: SaberColors;
  colorsText?: string;
  density: MapDensity | null;
}) {
  return (
    <Facts>
      {density && (
        <span>
          <Clock />
          {formatDuration(density.durationS)}
        </span>
      )}
      <span>
        <Activity />
        {Math.round(bpm)} BPM
      </span>
      <span title={EN.wizard.map.environmentLabel}>
        <Mountain />
        {ENVIRONMENT_LABELS_EN[environment] ?? environmentLabel(environment)}
      </span>
      <span title={EN.wizard.map.colorsLabel}>
        <Palette />
        <i className="two">
          <i style={{ background: colors.left }} />
          <i style={{ background: colors.right }} />
        </i>
        {colorsText}
      </span>
    </Facts>
  );
}

/** A finished map behind the page: played on the track, or its cover when its notes cannot be read. */
export function playedMap(
  density: MapDensity | null,
  colors: SaberColors,
  bpm: number,
  environment: string,
  cover?: string | null,
): BackdropState {
  return density?.sample
    ? { cover, colors, track: { sample: density.sample, bpm, stage: stageOf(environment) } }
    : { cover, colors, dark: 0.4 };
}

export interface MapViewProps {
  entry: LibraryEntry;
  cover?: string;
  palettes?: ColorPalette[];
  onBack: () => void;
  onPreview?: (folder: string) => void;
  onRegenerate: (entry: LibraryEntry, immediate?: boolean) => void;
  onDelete: (entry: LibraryEntry) => void;
}

/** One map of My Maps: played behind the page, with its levels and what can be done with it. */
export function MapView({
  entry,
  cover,
  palettes,
  onBack,
  onPreview,
  onRegenerate,
  onDelete,
}: MapViewProps) {
  const { levels, folder } = entry;
  const density = useDensity(folder);
  const colors = mapColors(density, entry.colors, palettes);
  const [picked, setPicked] = useState<string | null>(null);
  const level = levels.find((l) => l.rank === picked) ?? levels[levels.length - 1];
  useBackdrop(true, playedMap(density, colors, entry.bpm, entry.environment, cover));

  const stats: Array<[React.ReactNode, string, number]> = level
    ? [
        [<NoteIcon key="i" />, L.stats.notes, level.nNotes],
        [<WallIcon key="i" />, L.stats.walls, level.nWalls ?? entry.nWalls],
        [<ArcIcon key="i" />, L.stats.arcs, level.nArcs],
        [<BombIcon key="i" />, L.stats.bombs, level.nBombs ?? entry.nBombs],
      ]
    : [];

  return (
    <Screen
      data-testid="map-view"
      panel={
        <>
          <button type="button" className="back" onClick={onBack}>
            <ArrowLeft />
            {L.allMaps}
          </button>
          <div
            className={levels.length > 3 ? "lv many" : "lv"}
            role="group"
            aria-label={L.levelLabel}
          >
            {levels.map((l) => (
              <button
                key={l.rank}
                type="button"
                aria-pressed={l === level}
                onClick={() => setPicked(l.rank)}
              >
                <b>{RANK_LABELS_EN[l.rank] ?? l.rank}</b>
                <small>{EN.wizard.map.perSecond(l.nps)}</small>
              </button>
            ))}
          </div>
          <Strip density={density} rank={level?.rank} colors={colors} label={L.densityLabel} />
          <div className="stats">
            {stats.map(([icon, name, value]) => (
              <span key={name}>
                {icon}
                <Count to={value} />
                <small>{name}</small>
              </span>
            ))}
          </div>
          <MapActions
            folder={folder}
            title={entry.title}
            onPreview={onPreview}
            onRegenerate={(immediate) =>
              immediate ? onRegenerate(entry, true) : onRegenerate(entry)
            }
            onDelete={() => onDelete(entry)}
          />
        </>
      }
    >
      <p className="over">{entry.artist}</p>
      <h2 style={{ fontSize: titleSize(entry.title) }}>{entry.title}</h2>
      <MapFacts
        bpm={entry.bpm}
        environment={entry.environment}
        colors={colors}
        density={density}
      />
    </Screen>
  );
}
