import { Activity, FolderOpen, Play, Search } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { EN, RANK_LABELS_EN } from "../i18n/en";
import { CUT, calm, move } from "../lib/motion";
import type { ColorPalette, LibraryEntry } from "../types";
import { useBackdrop } from "./Backdrop";
import { NoteIcon } from "./icons";
import { Cover, Screen, Strip, mapColors, titleSize, useDensity } from "./layout";

const L = EN.library;
type Sort = keyof typeof L.sort;

const ORDER: Record<Sort, ((a: LibraryEntry, b: LibraryEntry) => number) | null> = {
  newest: null, // As they come.
  title: (a, b) => a.title.localeCompare(b.title),
  fastest: (a, b) => b.bpm - a.bpm,
};

export interface LibraryViewProps {
  entries: LibraryEntry[];
  covers: Record<string, string>;
  loaded: boolean;
  /** Ids of maps made since the app started that nobody has opened yet. */
  fresh?: ReadonlySet<string>;
  palettes?: ColorPalette[];
  onOpen: (entry: LibraryEntry) => void;
  onPreview?: (folder: string) => void;
  onGoToCreate?: () => void;
}

/** The card's picture grows until it fills the window, then the map opens under it. */
function growInto(pic: Element | null, open: () => void) {
  const src = pic?.querySelector("img")?.src;
  const shell = pic?.closest(".shell");
  if (!pic || !src || !shell || calm()) return open();
  const r = pic.getBoundingClientRect();
  const box = document.createElement("div");
  box.className = "grow";
  const art = document.createElement("div");
  art.className = "art";
  art.style.backgroundImage = `url("${src}")`;
  box.append(art);
  shell.append(box);
  const inset = `inset(${r.top}px ${window.innerWidth - r.right}px ${window.innerHeight - r.bottom}px ${r.left}px round 9px)`;
  art.animate([{ clipPath: inset }, { clipPath: "inset(0 0 0 0 round 0)" }], {
    duration: 360,
    easing: CUT,
    fill: "forwards",
  }).onfinish = () => {
    open();
    const fade = box.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 260, delay: 120, fill: "both" });
    fade.onfinish = () => box.remove();
  };
}

function MapCard({
  entry,
  cover,
  palettes,
  fresh,
  onOpen,
}: {
  entry: LibraryEntry;
  cover: string | undefined;
  palettes?: ColorPalette[];
  fresh: boolean;
  onOpen: () => void;
}) {
  const ref = useRef<HTMLButtonElement>(null);
  const [seen, setSeen] = useState(typeof IntersectionObserver === "undefined");
  // A map is read from the disk only when its card comes into view.
  useEffect(() => {
    if (seen || !ref.current) return;
    const watch = new IntersectionObserver(
      (cards) => cards.some((card) => card.isIntersecting) && setSeen(true),
      { rootMargin: "200px" },
    );
    watch.observe(ref.current);
    return () => watch.disconnect();
  }, [seen]);
  const density = useDensity(seen ? entry.folder : null);
  const colors = mapColors(density, entry.colors, palettes);

  return (
    <button
      ref={ref}
      type="button"
      className="card"
      data-id={entry.id}
      onClick={(e) => growInto(e.currentTarget.querySelector(".pic"), onOpen)}
    >
      <span className="pic">
        <Cover src={cover} colors={colors} sample={density?.sample} />
        <span className="has" aria-hidden="true">
          {entry.levels.map((l) => (
            <i key={l.rank}>{L.badges[l.rank] ?? l.rank}</i>
          ))}
        </span>
        {fresh && <mark>{L.fresh}</mark>}
        <em aria-hidden="true">
          <Play />
        </em>
      </span>
      <Strip density={density} colors={colors} />
      <span className="cap">
        <span>
          <b>{entry.title}</b>
          <small>{entry.artist}</small>
        </span>
        <small title="BPM">
          <Activity />
          {Math.round(entry.bpm)}
        </small>
      </span>
    </button>
  );
}

/** My Maps: a wall of covers. */
export function LibraryView({
  entries,
  covers,
  loaded,
  fresh,
  palettes,
  onOpen,
  onPreview,
  onGoToCreate,
}: LibraryViewProps) {
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<Sort>("newest");
  const grid = useRef<HTMLDivElement>(null);
  const places = useRef(new Map<string, [number, number]>());
  useBackdrop(true, entries.length > 0 ? "paused" : "same");

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    const found = entries.filter(
      (entry) =>
        !q ||
        entry.title.toLowerCase().includes(q) ||
        entry.artist.toLowerCase().includes(q) ||
        entry.levels.some((lv) => (RANK_LABELS_EN[lv.rank] ?? lv.rank).toLowerCase().includes(q)),
    );
    const order = ORDER[sort];
    return order ? [...found].sort(order) : found;
  }, [entries, query, sort]);

  // Cards slide from their old place to the new one.
  useLayoutEffect(() => {
    const now = new Map<string, [number, number]>();
    grid.current?.querySelectorAll<HTMLElement>(".card").forEach((card) => {
      const id = card.dataset.id!;
      const [x, y] = [card.offsetLeft, card.offsetTop];
      const old = places.current.get(id);
      if (old && (old[0] !== x || old[1] !== y)) {
        move(
          card,
          [{ transform: `translate(${old[0] - x}px,${old[1] - y}px)` }, { transform: "none" }],
          380,
          { easing: CUT },
        );
      }
      now.set(id, [x, y]);
    });
    places.current = now;
  }, [shown]);

  async function openOther() {
    const picked = await window.bsm.pickFolder(L.openMapFolder);
    if (picked) onPreview?.(picked);
  }

  if (entries.length === 0) {
    return (
      <Screen
        panel={
          <>
            <h1>{L.title}</h1>
            <p className="dim">{loaded ? L.empty : EN.common.loading}</p>
            {onPreview && (
              <button type="button" className="drop" onClick={openOther}>
                <FolderOpen />
                {L.openMapFolder}
              </button>
            )}
          </>
        }
      >
        {loaded && (
          <>
            <h2 style={{ fontSize: titleSize(L.none) }}>{L.none}</h2>
            {onGoToCreate && (
              <div className="go">
                <button type="button" className="btn pri" onClick={onGoToCreate}>
                  <NoteIcon />
                  {L.createFirst}
                </button>
              </div>
            )}
          </>
        )}
      </Screen>
    );
  }

  return (
    <main className="wall">
      <div className="head">
        <h1>
          {L.title}
          <small>{L.count(entries.length)}</small>
        </h1>
        <label className="search">
          <Search />
          <input
            className="field"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={L.searchPlaceholder}
            aria-label={L.searchLabel}
          />
        </label>
        <div className="pick" role="group" aria-label={L.sortLabel}>
          {(Object.keys(L.sort) as Sort[]).map((key) => (
            <button key={key} type="button" aria-pressed={key === sort} onClick={() => setSort(key)}>
              {L.sort[key]}
            </button>
          ))}
        </div>
        {onPreview && (
          <button
            type="button"
            className="mini big"
            aria-label={L.openMapFolder}
            title={L.openMapFolder}
            onClick={openOther}
          >
            <FolderOpen />
          </button>
        )}
      </div>

      <div className="grid-wall" data-testid="library-list" ref={grid}>
        {shown.map((entry) => (
          <MapCard
            key={entry.id}
            entry={entry}
            cover={covers[entry.id]}
            palettes={palettes}
            fresh={fresh?.has(entry.id) ?? false}
            onOpen={() => onOpen(entry)}
          />
        ))}
      </div>
      {shown.length === 0 && <p className="dim">{L.noMatches}</p>}
    </main>
  );
}
