import { ArrowRight, Check, FileAudio, Play, Search } from "lucide-react";
import { useRef, useState } from "react";
import type React from "react";
import { formatErrorEn, EN, extractErrorCode } from "../../i18n/en";
import type { LibraryEntry, YouTubeItem } from "../../types";
import { Cover, Thumb, formatDuration } from "../layout";

export interface SongDraft {
  sourceType: "youtube" | "file" | "cached";
  sourcePathOrUrl: string;
  title: string;
  artist: string;
  coverPath: string | null;
  thumbnailUrl: string | null;
  durationS?: number | null;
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
  /** Searching is the engine's work: without it only a file can be picked. */
  searchable?: boolean;
  song: SongDraft;
  /** The newest maps, shown until there is something to show for a search. */
  recent?: LibraryEntry[];
  covers?: Record<string, string>;
  onOpenMap?: (entry: LibraryEntry) => void;
  onChange: (next: SongDraft) => void;
  onMapMenu?: (e: React.MouseEvent, entry: LibraryEntry) => void;
  onSongMenu?: (e: React.MouseEvent, item: YouTubeItem, pick: () => void) => void;
}

const S = EN.wizard.song;
const RECENT = 3;

function isLikelyYouTubeUrl(text: string): boolean {
  return /^https?:\/\/(?:www\.|m\.|music\.)?(?:youtube\.com|youtu\.be)\//i.test(text.trim());
}

function isSpotifyLink(text: string): boolean {
  return /^(?:https?:\/\/(?:open\.spotify\.com|spotify\.link|spotify\.app\.link)\/|spotify:)/i.test(text.trim());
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
    durationS: item.duration_s,
  };
}

export function fromFile(path: string): SongDraft {
  return {
    ...EMPTY_SONG,
    sourceType: "file",
    sourcePathOrUrl: path,
    title: stemFromPath(path),
    artist: "Unknown",
  };
}

/** The left panel of New Map: find a song on YouTube or on this PC. */
export function StepSong({
  searchable = true,
  song,
  recent = [],
  covers,
  onOpenMap,
  onChange,
  onMapMenu,
  onSongMenu,
}: StepSongProps) {
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [results, setResults] = useState<YouTubeItem[]>([]);
  const [hasSearched, setHasSearched] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const field = useRef<HTMLInputElement>(null);

  async function runSearch(e: React.FormEvent) {
    e.preventDefault();
    const q = query.trim();
    if (!q || busy) return;
    const isUrl = isLikelyYouTubeUrl(q);
    const isSpotify = isSpotifyLink(q);
    setBusy(isUrl ? S.resolving : isSpotify ? S.matching : S.searching);
    setErrorMsg(null);
    try {
      if (isUrl) {
        const item = await window.bsm.resolveYouTube(q);
        setResults([item]);
        onChange(fromItem(item));
      } else {
        const found = await window.bsm.searchYouTube(q);
        setResults(found);
        // The link names one song; the others stay in the list in case the match is wrong.
        if (isSpotify && found[0]) onChange(fromItem(found[0]));
      }
      setHasSearched(true);
      field.current?.blur();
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

  const picked = Boolean(song.sourcePathOrUrl);
  const local = picked && song.sourceType !== "youtube";
  const idle = !busy && !errorMsg && !hasSearched && !local;

  return (
    <>
      <h1>{S.heading}</h1>
      <form role="search" className="search" onSubmit={runSearch}>
        <Search />
        <input
          ref={field}
          className="field"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          disabled={!searchable}
          placeholder={searchable ? S.searchPlaceholder : EN.setup.searchLater}
          aria-label={S.searchLabel}
        />
        <button type="submit" className="send" aria-label={S.searchLabel} disabled={!query.trim() || Boolean(busy)}>
          <ArrowRight />
        </button>
      </form>
      <button
        type="button"
        className={idle ? "drop" : "drop slim"}
        onClick={pickAudioFile}
        title={S.dropzoneHint}
      >
        <FileAudio />
        <span>
          {S.dropzoneTitle} <small>{S.dropzoneBrowse}</small>
        </span>
      </button>

      <div className="found">
        {busy && (
          <p className="busy" role="status">
            <span className="eq" aria-hidden="true">
              <i />
              <i />
              <i />
              <i />
            </span>
            {busy}
          </p>
        )}
        {errorMsg && <p className="error" role="alert">{errorMsg}</p>}
        <div className="list">
          {local && (
            <button
              type="button"
              className="row"
              aria-pressed="true"
              title={S.letGo}
              onClick={() => onChange(EMPTY_SONG)}
            >
              <Thumb src={song.thumbnailUrl} over={<Check />} />
              <span>
                <b>{song.sourceType === "file" ? stemFromPath(song.sourcePathOrUrl) : song.title}</b>
                <small>{song.sourceType === "file" ? song.sourcePathOrUrl : S.regenerating}</small>
              </span>
            </button>
          )}
          {results.map((item) => {
            const selected = song.sourcePathOrUrl === item.url;
            return (
              <button
                key={item.id || item.url}
                type="button"
                className="row"
                aria-pressed={selected}
                // Picking the chosen song again lets go of it.
                onClick={() => onChange(selected ? EMPTY_SONG : fromItem(item))}
                onContextMenu={(e) => onSongMenu?.(e, item, () => onChange(fromItem(item)))}
              >
                <Thumb src={item.thumbnail_url} over={<Check />} />
                <span>
                  <b title={item.title}>{item.title}</b>
                  <small>{item.artist || item.channel}</small>
                </span>
                <small>{formatDuration(item.duration_s)}</small>
              </button>
            );
          })}
        </div>
        {!busy && hasSearched && results.length === 0 && <p className="dim">{S.noResults}</p>}
      </div>

      {idle && recent.length > 0 && (
        <div className="recent">
          <h2>{S.recentMaps}</h2>
          <div className="list">
            {recent.slice(0, RECENT).map((entry) => (
              <button
                key={entry.id}
                type="button"
                className="row"
                onClick={() => onOpenMap?.(entry)}
                onContextMenu={(e) => onMapMenu?.(e, entry)}
              >
                <span className="th">
                  <Cover src={covers?.[entry.id]} />
                  <em>
                    <Play />
                  </em>
                </span>
                <span>
                  <b>{entry.title}</b>
                  <small>{entry.artist}</small>
                </span>
                <small>{Math.round(entry.bpm)} BPM</small>
              </button>
            ))}
          </div>
        </div>
      )}
    </>
  );
}
