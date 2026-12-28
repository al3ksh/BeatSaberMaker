import { useEffect, useRef, useState } from "react";
import type React from "react";
import { EN, ENVIRONMENT_LABELS_EN, RANK_LABELS_EN, environmentLabel, formatErrorEn } from "../i18n/en";
import { colorsLabel } from "../lib/mapColors";
import { DEFAULT_LEVELS } from "../lib/mapConfig";
import type {
  ColorPalette,
  GenerateOutput,
  LibraryEntry,
  MapGenerationConfig,
  QueueItem,
  StageName,
} from "../types";
import { MapDetail } from "./MapDetail";
import { Cover, Screen, Strip, mapColors, useDensity } from "./layout";

const DOWNLOAD_STAGES: StageName[] = ["downloading", "analyzing", "notes", "layers", "writing"];
const LOCAL_STAGES: StageName[] = DOWNLOAD_STAGES.slice(1);
const Q = EN.queue;
const D = EN.wizard.done;
const ROW = "row grid-cols-[56px_minmax(0,1fr)_200px]";

export interface QueuePanelProps {
  palettes?: ColorPalette[];
  items: QueueItem[];
  /** Saved maps; only a map that is still among them can be regenerated. */
  entries?: LibraryEntry[];
  onCancel: (id: string) => void;
  onRetry: (id: string) => void;
  onMove: (id: string, direction: "up" | "down") => void;
  onClearFinished: () => void;
  onPreview?: (folder: string) => void;
  onRegenerate?: (entry: LibraryEntry, immediate: boolean) => void;
  onGoToCreate?: () => void;
}

const isActive = (i: QueueItem) => i.status === "downloading" || i.status === "running";
const finishedTime = (i: QueueItem) => (i.finishedAt ? Date.parse(i.finishedAt) : 0);

function collectInfoNotices(result: GenerateOutput): string[] {
  const notices: string[] = [];
  if (result.warnings.some((w) => /checkpoint|layer_stats/i.test(w))) {
    notices.push(D.warnings.missingLayerModels);
  }
  if (result.used_rule_lights) {
    notices.push(D.warnings.ruleLights);
  }
  if (!result.grid_steady) {
    notices.push(D.warnings.unsteadyGrid);
  }
  return notices;
}

function levelsLine(config: MapGenerationConfig): string {
  if (config.nps !== null && config.mode !== "pack") return EN.wizard.map.notesPerSecond(config.nps);
  return (config.levels ?? DEFAULT_LEVELS).map((r) => RANK_LABELS_EN[r] ?? r).join(", ");
}

function sourceLine(item: QueueItem): string {
  const { regenerateId, sourceType } = item.request;
  if (regenerateId || sourceType === "cached") return Q.source.regenerate;
  return sourceType === "youtube" ? Q.source.youtube : Q.source.file;
}

function DoneDetails({ result, palettes }: { result: GenerateOutput; palettes?: ColorPalette[] }) {
  // Walls/bombs differ per difficulty; older engines only report the densest level's counts.
  const perLevelDecor =
    result.levels.length > 1 &&
    result.levels.every((lv) => typeof lv.n_walls === "number" && typeof lv.n_bombs === "number");
  const facts: Array<[string, string | number]> = [[D.bpmLabel, Math.round(result.bpm)]];
  if (!perLevelDecor) {
    facts.push([D.wallsLabel, result.n_walls], [D.bombsLabel, result.n_bombs]);
  }
  facts.push(
    [D.lightsLabel, result.n_lights],
    [
      EN.wizard.map.environmentLabel,
      ENVIRONMENT_LABELS_EN[result.environment] ?? environmentLabel(result.environment),
    ],
  );
  if (result.colors) {
    facts.push([EN.wizard.map.colorsLabel, colorsLabel(result.colors, palettes)]);
  }
  const notices = collectInfoNotices(result);

  // It opens below the chart, often under the fold.
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // Not scrollIntoView: that would also move the window under the top bar.
    const panel = ref.current?.closest("aside");
    if (!panel) return;
    panel.scrollTop +=
      ref.current!.getBoundingClientRect().top - panel.getBoundingClientRect().top - 16;
  }, []);

  return (
    <div ref={ref} className="mt-3">
      <table className="levels-table" data-testid="done-levels-table">
        <thead>
          <tr>
            <th>{D.levelLabel}</th>
            <th>{D.notesLabel}</th>
            <th>{D.npsLabel}</th>
            {perLevelDecor && <th>{D.wallsLabel}</th>}
            {perLevelDecor && <th>{D.bombsLabel}</th>}
          </tr>
        </thead>
        <tbody>
          {result.levels.map((lv) => (
            <tr key={lv.rank}>
              <td>{RANK_LABELS_EN[lv.rank] ?? lv.rank}</td>
              <td>{lv.n_notes}</td>
              <td>{lv.nps.toFixed(1)}</td>
              {perLevelDecor && <td>{lv.n_walls}</td>}
              {perLevelDecor && <td>{lv.n_bombs}</td>}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-3">
        {facts.map(([name, value]) => (
          <p key={name} className="facts">
            <span>{name}</span>
            <span>{value}</span>
          </p>
        ))}
      </div>
      {notices.length > 0 && (
        <div className="mt-3">
          <p className="d">{D.warningsTitle}</p>
          {notices.map((notice) => (
            <p key={notice} className="text-sm">
              {notice}
            </p>
          ))}
        </div>
      )}
    </div>
  );
}

function FinishedRow({
  item,
  cover,
  selected,
  palettes,
  onSelect,
}: {
  item: QueueItem;
  cover: string | null;
  selected: boolean;
  palettes?: ColorPalette[];
  onSelect: () => void;
}) {
  const done = item.status === "done" && item.result;
  const density = useDensity(done ? item.result!.folder : null);
  const colors = mapColors(density, item.result?.colors, palettes);
  const title = item.result?.title || item.request.title;
  return (
    <button type="button" className={ROW} aria-pressed={selected} onClick={onSelect}>
      <Cover src={cover} alt={title} colors={colors} />
      <span>
        <span className="t" data-testid="queue-finished-title">
          {title}
        </span>
        <span className="d">
          {item.result?.artist || item.request.artist || EN.common.unknownArtist}
        </span>
      </span>
      <span>
        {done ? (
          <Strip density={density} height={36} colors={colors} />
        ) : (
          <span className={item.status === "failed" ? "error" : "d"}>{Q.status[item.status]}</span>
        )}
      </span>
    </button>
  );
}

/** The queue: what runs now, what waits and what is done, with the chosen one on the right. */
export function QueuePanel({
  items,
  entries,
  palettes,
  onCancel,
  onRetry,
  onMove,
  onClearFinished,
  onPreview,
  onRegenerate,
  onGoToCreate,
}: QueuePanelProps) {
  const [pickedId, setPickedId] = useState<string | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [coverUrls, setCoverUrls] = useState<Record<string, string>>({});
  const mountedRef = useRef(true);
  const attemptedCoverKeysRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    const readCover = window.bsm?.readCoverDataUrl;
    if (!readCover) return;

    const toFetch: Array<{ id: string; path: string }> = [];
    for (const item of items) {
      if (item.thumbnailUrl) continue;
      const coverPath = item.entry?.coverCachePath ?? item.request.coverPath;
      if (!coverPath) continue;
      const key = `${item.id}:${coverPath}`;
      if (attemptedCoverKeysRef.current.has(key)) continue;
      attemptedCoverKeysRef.current.add(key);
      toFetch.push({ id: item.id, path: coverPath });
    }
    if (toFetch.length === 0) return;

    void Promise.all(
      toFetch.map(async ({ id, path }) => {
        try {
          const url = await readCover(path);
          return url ? { id, url } : null;
        } catch {
          return null;
        }
      }),
    ).then((loaded) => {
      if (!mountedRef.current) return;
      const updates: Record<string, string> = {};
      for (const entry of loaded) {
        if (entry) updates[entry.id] = entry.url;
      }
      if (Object.keys(updates).length > 0) {
        setCoverUrls((prev) => ({ ...prev, ...updates }));
      }
    });
  }, [items]);

  const active = items.find(isActive) ?? null;
  const waiting = items.filter((i) => i.status === "waiting");
  const finished = items
    .filter((i) => !isActive(i) && i.status !== "waiting")
    .map((item, idx) => ({ item, idx }))
    .sort((a, b) => finishedTime(b.item) - finishedTime(a.item) || b.idx - a.idx)
    .map(({ item }) => item);

  const selected =
    items.find((i) => i.id === pickedId) ?? active ?? finished[0] ?? waiting[0] ?? null;
  const select = (item: QueueItem) => {
    // Following the running map is the default, so choosing it keeps following.
    setPickedId(item === active ? null : item.id);
    setDetailsOpen(false);
  };
  const cover = (item: QueueItem) => item.thumbnailUrl ?? coverUrls[item.id] ?? null;

  const stages = active?.request.sourceType === "youtube" ? DOWNLOAD_STAGES : LOCAL_STAGES;
  const stage: StageName =
    active?.progress?.stage ?? (active?.status === "downloading" ? "downloading" : "analyzing");
  const stageIdx = Math.max(0, stages.indexOf(stage));
  const pct = active?.progress?.pct ?? 0;

  function row(item: QueueItem, right: React.ReactNode) {
    return (
      <button
        key={item.id}
        type="button"
        className={ROW}
        aria-pressed={item === selected}
        onClick={() => select(item)}
      >
        <Cover src={cover(item)} alt={item.request.title} />
        <span>
          <span className="t">{item.request.title}</span>
          <span className="d">{item.request.artist || EN.common.unknownArtist}</span>
        </span>
        <span>{right}</span>
      </button>
    );
  }

  function panel(item: QueueItem) {
    const title = item.result?.title || item.request.title;
    if (item.status === "done" && item.result) {
      const result = item.result;
      const entry = entries?.find((e) => e.id === item.entry?.id);
      return (
        <MapDetail
          key={item.id}
          folder={result.folder}
          title={title}
          artist={result.artist || item.request.artist || EN.common.unknownArtist}
          bpm={result.bpm}
          levels={result.levels}
          cover={cover(item)}
          paletteId={result.colors}
          palettes={palettes}
          onPreview={onPreview}
          onRegenerate={
            entry && onRegenerate ? (immediate) => onRegenerate(entry, immediate) : undefined
          }
          extraLink={
            <button
              type="button"
              className="link"
              aria-expanded={detailsOpen}
              onClick={() => setDetailsOpen((v) => !v)}
            >
              {detailsOpen ? Q.hideDetails : Q.details}
            </button>
          }
        >
          {detailsOpen && <DoneDetails result={result} palettes={palettes} />}
        </MapDetail>
      );
    }

    const running = item === active;
    const waitingIdx = waiting.indexOf(item);
    const errorCode = item.errorCode ?? "internal";
    return (
      <>
        <Cover src={cover(item)} />
        <span className="t title">{title}</span>
        {running && (
          <>
            <div className="bar" aria-hidden="true">
              <i style={{ width: `${pct}%` }} />
            </div>
            {stages.map((st, idx) => (
              <div
                key={st}
                data-testid={`stage-step-${st}`}
                className={idx < stageIdx ? "st done" : idx === stageIdx ? "st on" : "st"}
              >
                <span>{Q.stages[st]}</span>
                <span>{idx < stageIdx ? Q.stageDone : idx === stageIdx ? `${pct}%` : ""}</span>
              </div>
            ))}
          </>
        )}
        {item.status === "waiting" && (
          <>
            <p className="d wrap">{Q.startsLater}</p>
            <p className="d wrap">
              {sourceLine(item)}: {levelsLine(item.request.config)}
            </p>
          </>
        )}
        {item.status === "failed" && <p className="error">{formatErrorEn(errorCode)}</p>}
        {item.status === "cancelled" && <p className="d">{Q.status.cancelled}</p>}
        <div className="end stack">
          {running && (
            <button
              type="button"
              className="btn grow"
              disabled={Boolean(item.cancelling)}
              onClick={() => onCancel(item.id)}
            >
              {item.cancelling ? Q.cancelling : EN.common.cancel}
            </button>
          )}
          {item.status === "waiting" && (
            <>
              <div className="links">
                <button
                  type="button"
                  className="link"
                  disabled={waitingIdx === 0}
                  onClick={() => onMove(item.id, "up")}
                >
                  {Q.moveUp}
                </button>
                <button
                  type="button"
                  className="link"
                  disabled={waitingIdx === waiting.length - 1}
                  onClick={() => onMove(item.id, "down")}
                >
                  {Q.moveDown}
                </button>
              </div>
              <button type="button" className="btn grow" onClick={() => onCancel(item.id)}>
                {Q.remove}
              </button>
            </>
          )}
          {item.status === "failed" && errorCode === "internal" && (
            <button type="button" className="btn" onClick={() => window.bsm.openLogs()}>
              {EN.settings.openLogs}
            </button>
          )}
          {(item.status === "failed" || item.status === "cancelled") && (
            <button type="button" className="btn pri" onClick={() => onRetry(item.id)}>
              {Q.retry}
            </button>
          )}
        </div>
      </>
    );
  }

  if (items.length === 0) {
    return (
      <Screen
        aside={
          onGoToCreate && (
            <div className="end">
              <button type="button" className="btn pri" onClick={onGoToCreate}>
                {Q.newMap}
              </button>
            </div>
          )
        }
      >
        <h1>{Q.title}</h1>
        <p className="d wrap">{Q.emptyDesc}</p>
      </Screen>
    );
  }

  return (
    <Screen aside={selected && panel(selected)}>
      <h1>{Q.title}</h1>
      {active && (
        <section data-testid="queue-section-now">
          {row(
            active,
            <>
              <span className="d">{Q.stages[stage]}</span>
              <span
                className="bar block"
                role="progressbar"
                aria-label={Q.stages[stage]}
                aria-valuenow={pct}
                aria-valuemin={0}
                aria-valuemax={100}
              >
                <i style={{ width: `${pct}%` }} />
              </span>
            </>,
          )}
        </section>
      )}
      {waiting.length > 0 && (
        <section data-testid="queue-section-next">
          <h2>{Q.sections.upNext}</h2>
          {waiting.map((item) => row(item, <span className="d">{Q.status.waiting}</span>))}
        </section>
      )}
      {finished.length > 0 && (
        <section data-testid="queue-section-finished">
          <div className="head !mb-0 items-end">
            <h2>{Q.sections.finished}</h2>
            <button type="button" className="link !py-2" onClick={onClearFinished}>
              {Q.clearFinished}
            </button>
          </div>
          {finished.map((item) => (
            <FinishedRow
              key={item.id}
              item={item}
              cover={cover(item)}
              selected={item === selected}
              palettes={palettes}
              onSelect={() => select(item)}
            />
          ))}
        </section>
      )}
    </Screen>
  );
}
