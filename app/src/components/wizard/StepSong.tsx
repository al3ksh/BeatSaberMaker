import { useState } from "react";
import type React from "react";
import { formatErrorEn, EN, extractErrorCode } from "../../i18n/en";
import { EXAMPLE_TRACK } from "../../lib/exampleTrack";
import type { LibraryEntry, YouTubeItem } from "../../types";
import { Playfield } from "../Playfield";
import { Cover, Screen, formatDuration, mapColors, useDensity } from "../layout";

export interface SongDraft {
  sourceType: "youtube" | "file" | "cached";
  sourcePathOrUrl: string;
  title: string;
  artist: string;
  coverPath: string | null;
  thumbnailUrl: string | null;
}

export const EMPTY_SONG: SongDraft = {
  sourceType: "youtube",
  sourcePathOrUrl: "",
  title: "",
  artist: "",
  coverPath: null,
  thumbnailUrl: null,
};

export interface StepSongProps {
  song: SongDraft;
  hidden?: boolean;
  /** The newest map: its notes run under the empty search. Null: there are none yet. */
  latest?: LibraryEntry | null;
  onPreview?: (folder: string) => void;
  onChange: (next: SongDraft) => void;
  onNext: () => void;
}

const S = EN.wizard.song;

function LatestMap({ entry, onPreview }: { entry: LibraryEntry | null; onPreview?: (folder: string) => void }) {
  const density = useDensity(entry?.folder);
  const own = entry && density?.sample ? entry : null;
  // Until the map is read there is nothing to show; an example is for a library without maps.
  if (entry && !density) return null;
  return (
    <div className="stage">
      <Playfield sample={(own && density?.sample) || EXAMPLE_TRACK} colors={mapColors(own ? density : null)} />
      {own && (
        <div className="now">
          <span className="min-w-0">
            <span className="d">{S.latestMap}</span>
            <span className="t">{own.title}</span>
          </span>
          {onPreview && (
            <button type="button" className="btn small" onClick={() => onPreview(own.folder)}>
              {EN.library.preview}
            </button>
          )}
        </div>
      )}
    </div>
  );
}

function isLikelyYouTubeUrl(text: string): boolean {
  return /^https?:\/\/(?:www\.|m\.|music\.)?(?:youtube\.com|youtu\.be)\//i.test(text.trim());
}

function stemFromPath(filePath: string): string {
  const base = filePath.split(/[/\\]/).pop() ?? "";
  return base.replace(/\.[^.]+$/, "") || "untitled";
}

function fromItem(item: YouTubeItem): SongDraft {
  return {
    sourceType: "youtube",
    sourcePathOrUrl: item.url,
    title: item.track_title || item.title,
    artist: item.artist || "Unknown",
    coverPath: null,
    thumbnailUrl: item.thumbnail_url,
  };
}

function fromFile(path: string): SongDraft {
  return {
    ...EMPTY_SONG,
    sourceType: "file",
    sourcePathOrUrl: path,
    title: stemFromPath(path),
    artist: "Unknown",
  };
}

export function StepSong({ song, hidden, latest, onPreview, onChange, onNext }: StepSongProps) {
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [results, setResults] = useState<YouTubeItem[]>([]);
  const [hasSearched, setHasSearched] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  async function runSearch(e: React.FormEvent) {
    e.preventDefault();
    const q = query.trim();
    if (!q || busy) return;
    const isUrl = isLikelyYouTubeUrl(q);
    setBusy(isUrl ? S.resolving : S.searching);
    setErrorMsg(null);
    try {
      if (isUrl) {
        const item = await window.bsm.resolveYouTube(q);
        setResults([item]);
        onChange(fromItem(item));
      } else {
        setResults(await window.bsm.searchYouTube(q));
      }
      setHasSearched(true);
    } catch (err) {
      setErrorMsg(formatErrorEn(extractErrorCode(err)));
    } finally {
      setBusy(null);
    }
  }

  async function pickAudioFile() {
    setErrorMsg(null);
    const picked = await window.bsm.pickAudioFile();
    if (picked) onChange(fromFile(picked));
  }

  async function pickCover() {
    const picked = await window.bsm.pickCoverImage?.();
    if (picked) onChange({ ...song, coverPath: picked.path, thumbnailUrl: picked.dataUrl });
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    const path = file && window.bsm.getDroppedFilePath(file);
    if (!path || !/\.(mp3|wav|ogg|flac|m4a|aac|opus|webm)$/i.test(path)) return;
    setErrorMsg(null);
    onChange(fromFile(path));
  }

  const picked = Boolean(song.sourcePathOrUrl);
  const idle = !picked && !busy && !errorMsg && !hasSearched;
  const canProceed = picked && Boolean(song.title.trim());

  return (
    <Screen
      hidden={hidden}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
      }}
      onDrop={handleDrop}
      aside={
        <>
          {picked ? (
            <>
              <button
                type="button"
                className="cover-pick"
                onClick={pickCover}
                aria-label={S.coverLabel}
                title={S.pickCoverHint}
              >
                <Cover src={song.thumbnailUrl} alt={song.title} />
                <span aria-hidden="true">{S.pickCoverHint}</span>
              </button>
              {song.coverPath && (
                <button
                  type="button"
                  className="link"
                  onClick={() => onChange({ ...song, coverPath: null, thumbnailUrl: null })}
                >
                  {S.clearCoverLabel}
                </button>
              )}
              <label className="lab" htmlFor="bsm-title">
                {S.titleLabel}
              </label>
              <input
                id="bsm-title"
                className="field"
                value={song.title}
                onChange={(e) => onChange({ ...song, title: e.target.value })}
              />
              <label className="lab" htmlFor="bsm-artist">
                {S.artistLabel}
              </label>
              <input
                id="bsm-artist"
                className="field"
                value={song.artist}
                onChange={(e) => onChange({ ...song, artist: e.target.value })}
              />
            </>
          ) : (
            <button
              type="button"
              className={dragging ? "drop over" : "drop"}
              onClick={pickAudioFile}
              title={S.dropzoneHint}
            >
              <span className="text-[17px] text-[color:var(--fg)]">{S.dropzoneTitle}</span>
              <span className="mt-1 text-sm">{S.dropzoneBrowse}</span>
            </button>
          )}
          <div className="end">
            <button type="button" className="btn pri" disabled={!canProceed} onClick={onNext}>
              {EN.common.next}
            </button>
          </div>
        </>
      }
    >
      <h1>{S.heading}</h1>
      <form role="search" onSubmit={runSearch}>
        <input
          className="field big"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={S.searchPlaceholder}
          aria-label={S.searchLabel}
        />
      </form>
      <div className="mt-4">
        {busy && <p className="d" role="status">{busy}</p>}
        {errorMsg && <p className="error" role="alert">{errorMsg}</p>}
        {song.sourceType === "file" && picked && (
          <button
            type="button"
            className="row grid-cols-[64px_minmax(0,1fr)]"
            aria-pressed="true"
            onClick={() => onChange(EMPTY_SONG)}
          >
            <Cover src={song.thumbnailUrl} />
            <span>
              <span className="t">{stemFromPath(song.sourcePathOrUrl)}</span>
              <span className="d">{song.sourcePathOrUrl}</span>
            </span>
          </button>
        )}
        {results.map((item) => {
          const selected = song.sourcePathOrUrl === item.url;
          return (
            <button
              key={item.id || item.url}
              type="button"
              className="row grid-cols-[64px_minmax(0,1fr)_auto]"
              aria-pressed={selected}
              // Picking the chosen song again lets go of it, which brings the file drop back.
              onClick={() => onChange(selected ? EMPTY_SONG : fromItem(item))}
            >
              <Cover src={item.thumbnail_url} />
              <span>
                <span className="t">{item.title}</span>
                <span className="d">{item.artist || item.channel}</span>
              </span>
              <span className="d">{formatDuration(item.duration_s)}</span>
            </button>
          );
        })}
        {!busy && hasSearched && results.length === 0 && <p className="d">{S.noResults}</p>}
      </div>
      {idle && latest !== undefined && <LatestMap entry={latest} onPreview={onPreview} />}
    </Screen>
  );
}
