import { useEffect, useMemo, useRef, useState } from "react";
import { EN, RANK_LABELS_EN } from "../i18n/en";
import type { ColorPalette, LibraryEntry } from "../types";
import { MapDetail } from "./MapDetail";
import { Cover, Screen, Strip, mapColors, useDensity } from "./layout";

const PAGE_SIZE = 6;
const L = EN.library;

export interface LibraryViewProps {
  onRegenerate: (entry: LibraryEntry, immediate?: boolean) => void;
  onPreview?: (folder: string) => void;
  onGoToCreate?: () => void;
  palettes?: ColorPalette[];
  initialEntries?: LibraryEntry[];
  initialCovers?: Record<string, string>;
  initialLoaded?: boolean;
  onEntriesChanged?: (next: LibraryEntry[]) => void;
  onCoversChanged?: (next: Record<string, string>) => void;
}

function MapRow({
  entry,
  cover,
  palettes,
  selected,
  onSelect,
}: {
  entry: LibraryEntry;
  cover: string | undefined;
  palettes?: ColorPalette[];
  selected: boolean;
  onSelect: () => void;
}) {
  const density = useDensity(entry.folder);
  const colors = mapColors(density, entry.colors, palettes);
  return (
    <button
      type="button"
      className="row grid-cols-[72px_minmax(0,1fr)_minmax(0,1.25fr)]"
      aria-pressed={selected}
      onClick={onSelect}
    >
      <Cover src={cover} alt={entry.title} colors={colors} />
      <span>
        <span className="t">{entry.title}</span>
        <span className="d">{entry.artist}</span>
      </span>
      <span>
        <Strip density={density} height={48} colors={colors} />
      </span>
    </button>
  );
}

export function LibraryView({
  onRegenerate,
  onPreview,
  onGoToCreate,
  palettes,
  initialEntries,
  initialCovers,
  initialLoaded = false,
  onEntriesChanged,
  onCoversChanged,
}: LibraryViewProps) {
  const [entries, setEntries] = useState<LibraryEntry[]>(initialEntries ?? []);
  const [loading, setLoading] = useState(!initialLoaded);
  const [covers, setCovers] = useState<Record<string, string>>(initialCovers ?? {});
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState(1);
  const initialEntriesPropRef = useRef(initialEntries);
  const propUpdatedRef = useRef(false);

  useEffect(() => {
    if (initialEntries !== undefined) {
      if (initialEntriesPropRef.current !== initialEntries) {
        propUpdatedRef.current = true;
        initialEntriesPropRef.current = initialEntries;
      }
      setEntries(initialEntries);
    }
  }, [initialEntries]);

  useEffect(() => {
    if (initialCovers !== undefined) {
      setCovers(initialCovers);
    }
  }, [initialCovers]);

  useEffect(() => {
    if (initialLoaded) {
      setLoading(false);
    }
  }, [initialLoaded]);

  useEffect(() => {
    if (initialLoaded) return;
    let active = true;
    window.bsm
      ?.listLibrary?.()
      .then(async (list) => {
        if (!active || propUpdatedRef.current) return;
        setEntries(list);
        initialEntriesPropRef.current = list;
        onEntriesChanged?.(list);
        const loadedCovers: Record<string, string> = {};
        for (const item of list) {
          if (item.coverCachePath) {
            const url = await window.bsm.readCoverDataUrl?.(item.coverCachePath);
            if (url) loadedCovers[item.id] = url;
          }
        }
        if (active && !propUpdatedRef.current) {
          setCovers(loadedCovers);
          onCoversChanged?.(loadedCovers);
        }
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return entries;
    return entries.filter(
      (entry) =>
        entry.title.toLowerCase().includes(q) ||
        entry.artist.toLowerCase().includes(q) ||
        entry.levels.some((lv) => (RANK_LABELS_EN[lv.rank] ?? lv.rank).toLowerCase().includes(q)),
    );
  }, [entries, searchQuery]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);

  useEffect(() => {
    if (page !== safePage) {
      setPage(safePage);
    }
  }, [page, safePage]);

  const paged = filtered.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);
  const selected = paged.find((e) => e.id === selectedId) ?? paged[0];

  async function handleDelete(id: string) {
    const next = await window.bsm.deleteLibraryEntry(id);
    setEntries(next);
    onEntriesChanged?.(next);
  }

  async function handleOpenExternalMap() {
    const picked = await window.bsm.pickFolder(L.openMapFolder);
    if (picked) {
      onPreview?.(picked);
    }
  }

  const openFolderLink = onPreview && (
    <button type="button" className="link" onClick={handleOpenExternalMap}>
      {L.openMapFolder}
    </button>
  );

  if (loading || entries.length === 0) {
    return (
      <Screen
        aside={
          !loading &&
          onGoToCreate && (
            <div className="end">
              <button type="button" className="btn pri" onClick={onGoToCreate}>
                {L.createFirst}
              </button>
            </div>
          )
        }
      >
        <h1>{L.title}</h1>
        {loading ? (
          <p className="d">{EN.common.loading}</p>
        ) : (
          <>
            <p className="d wrap">{L.empty}</p>
            {openFolderLink}
          </>
        )}
      </Screen>
    );
  }

  return (
    <Screen
      aside={
        selected && (
          <MapDetail
            key={selected.folder}
            folder={selected.folder}
            title={selected.title}
            artist={selected.artist}
            bpm={selected.bpm}
            levels={selected.levels}
            cover={covers[selected.id]}
            paletteId={selected.colors}
            palettes={palettes}
            onPreview={onPreview}
            onRegenerate={(immediate) =>
              immediate ? onRegenerate(selected, true) : onRegenerate(selected)
            }
            onDelete={() => void handleDelete(selected.id)}
          />
        )
      }
    >
      <div className="head">
        <h1>{L.title}</h1>
        <div className="flex min-w-0 items-center gap-4">
          {openFolderLink}
          <input
            className="field !w-[220px] min-w-0"
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setPage(1);
            }}
            placeholder={L.searchPlaceholder}
            aria-label={L.searchLabel}
          />
        </div>
      </div>

      <div data-testid="library-list">
        {paged.map((entry) => (
          <MapRow
            key={entry.id}
            entry={entry}
            cover={covers[entry.id]}
            palettes={palettes}
            selected={entry === selected}
            onSelect={() => setSelectedId(entry.id)}
          />
        ))}
      </div>
      {filtered.length === 0 && <p className="d">{L.noMatches}</p>}

      {totalPages > 1 && (
        <div className="mt-3 flex items-center gap-5">
          <button
            type="button"
            className="link"
            disabled={safePage <= 1}
            onClick={() => setPage(safePage - 1)}
          >
            {L.prevPage}
          </button>
          <span className="d">
            {L.pageLabel} {safePage} {L.ofLabel} {totalPages}
          </span>
          <button
            type="button"
            className="link"
            disabled={safePage >= totalPages}
            onClick={() => setPage(safePage + 1)}
          >
            {L.nextPage}
          </button>
        </div>
      )}
    </Screen>
  );
}
