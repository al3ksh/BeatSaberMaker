import {
  ArrowDown,
  ArrowUp,
  AudioLines,
  Check,
  CircleCheck,
  Download,
  FileText,
  Layers,
  Music,
  RotateCcw,
  Save,
  X,
} from "lucide-react";
import { Fragment, useEffect, useRef, useState } from "react";
import type React from "react";
import { EN, RANK_LABELS_EN, formatErrorEn } from "../i18n/en";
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
import { type BackdropState, useBackdrop } from "./Backdrop";
import { MapActions, MapFacts, playedMap } from "./MapView";
import { ArcIcon, BombIcon, NoteIcon, WallIcon } from "./icons";
import { Facts, Screen, Thumb, mapColors, titleSize, useDensity } from "./layout";

const DOWNLOAD_STAGES: StageName[] = ["downloading", "analyzing", "notes", "layers", "writing"];
const LOCAL_STAGES: StageName[] = DOWNLOAD_STAGES.slice(1);
const Q = EN.queue;
const D = EN.wizard.done;
/** The progress bar is a row of this many blocks. */
const BLOCKS = 20;
const STAGE_ICONS: Record<StageName, (props: { className?: string }) => React.ReactNode> = {
  downloading: Download,
  analyzing: AudioLines,
  notes: NoteIcon,
  layers: WallIcon,
  writing: Save,
};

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
  onMenu?: (e: React.MouseEvent, item: QueueItem) => void;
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

/** What each level of a finished map got. */
function LevelTable({ result }: { result: GenerateOutput }) {
  const densest = result.levels[result.levels.length - 1];
  // Older engines count walls and bombs only for the densest level.
  const count = (own: number | undefined, whole: number, last: boolean) => own ?? (last ? whole : "");
  return (
    <table className="made" data-testid="done-levels-table">
      <thead>
        <tr>
          <th>{D.levelLabel}</th>
          <th>{D.npsLabel}</th>
          <th aria-label={D.notesLabel} title={D.notesLabel}>
            <NoteIcon />
          </th>
          <th aria-label={D.wallsLabel} title={D.wallsLabel}>
            <WallIcon />
          </th>
          <th aria-label={D.arcsLabel} title={D.arcsLabel}>
            <ArcIcon />
          </th>
          <th aria-label={D.bombsLabel} title={D.bombsLabel}>
            <BombIcon />
          </th>
        </tr>
      </thead>
      <tbody>
        {result.levels.map((lv) => (
          <tr key={lv.rank}>
            <td>{RANK_LABELS_EN[lv.rank] ?? lv.rank}</td>
            <td>{lv.nps.toFixed(1)}</td>
            <td>{lv.n_notes}</td>
            <td>{count(lv.n_walls, result.n_walls, lv === densest)}</td>
            <td>{lv.n_arcs}</td>
            <td>{count(lv.n_bombs, result.n_bombs, lv === densest)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Running({
  item,
  stages,
  stage,
  onCancel,
}: {
  item: QueueItem;
  stages: StageName[];
  stage: StageName;
  onCancel: () => void;
}) {
  const pct = item.progress?.pct ?? 0;
  const at = Math.max(0, stages.indexOf(stage));
  return (
    <>
      <p className="num">
        {pct}
        <sup>%</sup>
      </p>
      <h2 style={{ fontSize: titleSize(item.request.title) }}>{item.request.title}</h2>
      <div
        className="blocks"
        role="progressbar"
        aria-label={Q.stages[stage]}
        aria-valuenow={pct}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        {Array.from({ length: BLOCKS }, (_, i) => (
          <i key={i} className={pct >= ((i + 1) * 100) / BLOCKS ? "on" : undefined} />
        ))}
      </div>
      <ol className="steps">
        {stages.map((name, i) => {
          const Icon = i < at ? Check : STAGE_ICONS[name];
          return (
            <li
              key={name}
              data-testid={`stage-step-${name}`}
              className={i < at ? "done" : i === at ? "on" : undefined}
            >
              {/* A new key: the tick pops in where the icon was. */}
              <Icon key={i < at ? "done" : "icon"} />
              <span>{Q.steps[name]}</span>
            </li>
          );
        })}
      </ol>
      <div className="go">
        <button type="button" className="btn" disabled={Boolean(item.cancelling)} onClick={onCancel}>
          <X />
          {item.cancelling ? Q.cancelling : EN.common.cancel}
        </button>
        <small>{Q.stages[stage]}</small>
      </div>
    </>
  );
}

/** The queue: what runs now, what waits and what is done, with the chosen one beside the panel. */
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
  onMenu,
}: QueuePanelProps) {
  const [pickedId, setPickedId] = useState<string | null>(null);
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
  // Following the running map is the default, so choosing it keeps following.
  const select = (item: QueueItem) => setPickedId(item === active ? null : item.id);
  const cover = (item: QueueItem) => item.thumbnailUrl ?? coverUrls[item.id] ?? null;

  const stages = active?.request.sourceType === "youtube" ? DOWNLOAD_STAGES : LOCAL_STAGES;
  const stage: StageName =
    active?.progress?.stage ?? (active?.status === "downloading" ? "downloading" : "analyzing");

  const result = selected?.status === "done" ? selected.result : null;
  const density = useDensity(result?.folder);
  const colors = mapColors(density, result?.colors ?? selected?.request.config.colors, palettes);
  let backdrop: BackdropState | "same" = "same";
  if (selected && result) {
    backdrop = playedMap(density, colors, result.bpm, result.environment, cover(selected));
  } else if (selected) {
    backdrop = { cover: cover(selected), colors, dark: selected === active ? 0.3 : 0.45 };
  }
  useBackdrop(true, backdrop);

  function row(item: QueueItem, right: React.ReactNode, finishedRow = false) {
    const title = item.result?.title || item.request.title;
    return (
      <button
        key={item.id}
        type="button"
        className="row"
        aria-pressed={item === selected}
        onClick={() => select(item)}
        onContextMenu={(e) => onMenu?.(e, item)}
      >
        <Thumb src={cover(item)} alt={title} colors={mapColors(null, item.result?.colors ?? item.request.config.colors, palettes)} />
        <span>
          <b data-testid={finishedRow ? "queue-finished-title" : undefined}>{title}</b>
          <small>{item.result?.artist || item.request.artist || EN.common.unknownArtist}</small>
        </span>
        <span>{right}</span>
      </button>
    );
  }

  function finishedMark(item: QueueItem) {
    if (item.status === "done") return <CircleCheck className="ok" aria-label={Q.status.done} />;
    return (
      <small className={item.status === "failed" ? "bad" : undefined}>{Q.status[item.status]}</small>
    );
  }

  function finishedMap(item: QueueItem, made: GenerateOutput) {
    const title = made.title || item.request.title;
    const entry = entries?.find((e) => e.id === item.entry?.id);
    return (
      <>
        <p className="over">
          <i className="dot" />
          {Q.ready}
        </p>
        <h2 style={{ fontSize: titleSize(title) }}>{title}</h2>
        <MapFacts
          bpm={made.bpm}
          environment={made.environment}
          colors={colors}
          colorsText={made.colors && colorsLabel(made.colors, palettes)}
          density={density}
        />
        <LevelTable result={made} />
        {collectInfoNotices(made).map((notice) => (
          <p key={notice} className="hint">
            {notice}
          </p>
        ))}
        <MapActions
          key={made.folder}
          wide
          folder={made.folder}
          title={title}
          onPreview={onPreview}
          onRegenerate={
            entry && onRegenerate ? (immediate) => onRegenerate(entry, immediate) : undefined
          }
        />
      </>
    );
  }

  function otherItem(item: QueueItem) {
    const place = waiting.indexOf(item);
    const errorCode = item.errorCode ?? "internal";
    const wait = item.status === "waiting";
    return (
      <>
        <p className="over">{Q.status[item.status]}</p>
        <h2 style={{ fontSize: titleSize(item.request.title) }}>{item.request.title}</h2>
        {item.status === "failed" ? (
          <p className="hint error">{formatErrorEn(errorCode)}</p>
        ) : (
          <Facts>
            <span>
              <Music />
              {sourceLine(item)}
            </span>
            <span>
              <Layers />
              {levelsLine(item.request.config)}
            </span>
          </Facts>
        )}
        <div className="go">
          {wait && waiting.length > 1 && (
            <>
              <button
                type="button"
                className="btn"
                disabled={place === 0}
                onClick={() => onMove(item.id, "up")}
              >
                <ArrowUp />
                {Q.moveUp}
              </button>
              <button
                type="button"
                className="btn"
                disabled={place === waiting.length - 1}
                onClick={() => onMove(item.id, "down")}
              >
                <ArrowDown />
                {Q.moveDown}
              </button>
            </>
          )}
          {wait && <small>{active || place > 0 ? Q.startsLater : Q.startsReady}</small>}
          {!wait && (
            <button type="button" className="btn pri" onClick={() => onRetry(item.id)}>
              <RotateCcw />
              {Q.retry}
            </button>
          )}
          {item.status === "failed" && errorCode === "internal" && (
            <button type="button" className="btn" onClick={() => window.bsm.openLogs()}>
              <FileText />
              {EN.settings.openLogs}
            </button>
          )}
        </div>
      </>
    );
  }

  if (!selected) {
    return (
      <Screen
        panel={
          <>
            <h1>{Q.title}</h1>
            <p className="dim">{Q.emptyDesc}</p>
          </>
        }
      >
        <h2 style={{ fontSize: titleSize(Q.empty) }}>{Q.empty}</h2>
        {onGoToCreate && (
          <div className="go">
            <button type="button" className="btn pri" onClick={onGoToCreate}>
              <NoteIcon />
              {Q.newMap}
            </button>
          </div>
        )}
      </Screen>
    );
  }

  return (
    <Screen
      panel={
        <>
          <h1>{Q.title}</h1>
          <div className="scroll">
            {active && (
              <section data-testid="queue-section-now">
                <div className="list">
                  {row(
                    active,
                    active === selected ? (
                      <span className="eq" aria-hidden="true">
                        <i />
                        <i />
                        <i />
                        <i />
                      </span>
                    ) : (
                      <small>{active.progress?.pct ?? 0}%</small>
                    ),
                  )}
                </div>
              </section>
            )}
            {waiting.length > 0 && (
              <section data-testid="queue-section-next">
                <h2>{Q.sections.upNext}</h2>
                <div className="list">
                  {waiting.map((item) => (
                    <div key={item.id} className="line">
                      {row(item, null)}
                      <button
                        type="button"
                        className="mini"
                        aria-label={`${Q.remove} ${item.request.title}`}
                        title={Q.remove}
                        onClick={() => onCancel(item.id)}
                      >
                        <X />
                      </button>
                    </div>
                  ))}
                </div>
              </section>
            )}
            {finished.length > 0 && (
              <section data-testid="queue-section-finished">
                <h2>
                  {Q.sections.finished}
                  <button type="button" className="quiet" onClick={onClearFinished}>
                    {Q.clearFinished}
                  </button>
                </h2>
                <div className="list">
                  {finished.map((item) => row(item, finishedMark(item), true))}
                </div>
              </section>
            )}
          </div>
        </>
      }
    >
      <Fragment key={`${selected.id}${selected.status}`}>
        {selected === active ? (
          <Running item={active} stages={stages} stage={stage} onCancel={() => onCancel(active.id)} />
        ) : result ? (
          finishedMap(selected, result)
        ) : (
          otherItem(selected)
        )}
      </Fragment>
    </Screen>
  );
}
