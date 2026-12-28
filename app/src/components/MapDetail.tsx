import { useState } from "react";
import type React from "react";
import { EN, RANK_LABELS_EN } from "../i18n/en";
import type { ColorPalette } from "../types";
import { Cover, Strip, formatDuration, mapColors, useDensity } from "./layout";

export interface MapDetailProps {
  folder: string;
  title: string;
  artist: string;
  bpm: number;
  levels: Array<{ rank: string; nps: number }>;
  cover: string | null | undefined;
  paletteId?: string;
  palettes?: ColorPalette[];
  onPreview?: (folder: string) => void;
  onRegenerate?: (immediate: boolean) => void;
  onDelete?: () => void;
  /** Shown beside "Open in ArcViewer". */
  extraLink?: React.ReactNode;
  children?: React.ReactNode;
}

/** The right panel for a finished map. Give it `key={folder}` so its state belongs to one map. */
export function MapDetail({
  folder,
  title,
  artist,
  bpm,
  levels,
  cover,
  paletteId,
  palettes,
  onPreview,
  onRegenerate,
  onDelete,
  extraLink,
  children,
}: MapDetailProps) {
  const density = useDensity(folder);
  const colors = mapColors(density, paletteId, palettes);
  const [picked, setPicked] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const rank = levels.find((l) => l.rank === picked)?.rank ?? levels[levels.length - 1]?.rank;

  async function exportZip() {
    setNote(null);
    try {
      await window.bsm.exportMapZip(folder, title);
      setNote(EN.library.exportedSuccess);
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
      setNote(EN.library.arcViewerOpened);
    } catch {
      setError(EN.library.arcViewerFailed);
    }
  }

  return (
    <>
      <Cover
        src={cover}
        colors={colors}
        fit
        // Room for the notice above the buttons.
        style={{ "--extra": note || error ? "44px" : "0px" } as React.CSSProperties}
      />
      <span className="t title">{title}</span>
      <span className="d meta">
        <span>{artist}</span>
        {density && <span>{formatDuration(density.durationS)}</span>}
        <span>{Math.round(bpm)} BPM</span>
      </span>
      <div className="lvls" role="group" aria-label={EN.library.levelLabel}>
        {levels.map((l) => (
          <button
            key={l.rank}
            type="button"
            aria-pressed={l.rank === rank}
            onClick={() => setPicked(l.rank)}
          >
            {RANK_LABELS_EN[l.rank] ?? l.rank}
            <small>{l.nps.toFixed(1)}/s</small>
          </button>
        ))}
      </div>
      <Strip
        density={density}
        rank={rank}
        height={64}
        colors={colors}
        label={EN.library.densityLabel}
      />
      {children}
      <div className="end stack">
        {note && <p className="d wrap" role="status">{note}</p>}
        {error && <p className="error" role="alert">{error}</p>}
        {onPreview && (
          <button type="button" className="btn pri" onClick={() => onPreview(folder)}>
            {EN.library.preview}
          </button>
        )}
        {confirming ? (
          <div className="flex gap-2">
            <button type="button" autoFocus className="btn grow" onClick={() => setConfirming(false)}>
              {EN.common.cancel}
            </button>
            <button
              type="button"
              className="btn danger grow"
              onClick={() => {
                setConfirming(false);
                onDelete?.();
              }}
            >
              {EN.library.confirmDelete}
            </button>
          </div>
        ) : (
          <div>
            <div className="links">
              <button type="button" className="link" onClick={openInArcViewer}>
                {EN.library.openInArcViewer}
              </button>
              {extraLink}
            </div>
            <div className="links">
              {onRegenerate && (
                <button
                  type="button"
                  className="link"
                  title={EN.library.regenerateHint}
                  onClick={(e) => onRegenerate(e.shiftKey)}
                >
                  {EN.library.regenerate}
                </button>
              )}
              <button type="button" className="link" onClick={exportZip}>
                {EN.library.exportZip}
              </button>
              <button
                type="button"
                className="link"
                aria-label={EN.library.openFolder}
                title={EN.library.openFolder}
                onClick={() => window.bsm.openPath(folder)}
              >
                {EN.library.folder}
              </button>
              {onDelete && (
                <button
                  type="button"
                  className="link"
                  title={`${EN.library.delete} (${EN.library.deleteHint})`}
                  onClick={(e) => {
                    if (e.shiftKey) onDelete();
                    else setConfirming(true);
                  }}
                >
                  {EN.library.delete}
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </>
  );
}
