import { Download, FolderOpen, RotateCcw } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { EN } from "../i18n/en";
import type { EnginePackProgress, Settings } from "../types";
import { titleSize } from "./layout";

const T = EN.setup;

/** What is still missing before maps can be made on this PC. */
export interface SetupState {
  step: "engine" | "folder";
  /** An older engine is here and has to be replaced. */
  update: boolean;
  busy: boolean;
  progress: EnginePackProgress | null;
  error: string | null;
  act: () => void;
}

export function useSetup({
  needsEngine,
  settings,
  onInstalled,
  onFolder,
}: {
  needsEngine: boolean;
  settings: Settings | null;
  onInstalled: () => Promise<void>;
  onFolder: (next: Settings) => void;
}): SetupState | null {
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<EnginePackProgress | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function install() {
    setBusy(true);
    setError(null);
    try {
      await window.bsm.installEnginePack();
      await onInstalled();
    } catch (err) {
      setError(/ENOSPC/.test(String(err)) ? T.errorSpace : T.errorDownload);
    } finally {
      setBusy(false);
      setProgress(null);
    }
  }

  // A download that already runs (the window was reloaded) is joined, not started again.
  const join = useRef<() => void>(() => {});
  join.current = () => {
    if (needsEngine && !busy) void install();
  };
  useEffect(
    () =>
      window.bsm?.onEnginePackProgress?.((next) => {
        setProgress(next);
        join.current();
      }),
    [],
  );

  async function pickFolder() {
    setError(null);
    const picked = await window.bsm.pickFolder(T.folderPick);
    if (!picked) return;
    const { valid, resolvedPath } = await window.bsm.validateCustomLevels(picked);
    if (valid && resolvedPath) onFolder(await window.bsm.saveSettings({ customLevels: resolvedPath }));
    else setError(T.folderInvalid);
  }

  if (!settings || (!needsEngine && settings.customLevels)) return null;
  return {
    step: needsEngine ? "engine" : "folder",
    update: Boolean(settings.engineVersionInstalled),
    busy,
    progress,
    error,
    act: () => void (needsEngine ? install() : pickFolder()),
  };
}

const gb = (bytes: number) => (bytes / 1e9).toFixed(1);

function Bar({ pct }: { pct: number }) {
  return (
    <span className="bar" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
      <i style={{ transform: `scaleX(${pct / 100})` }} />
    </span>
  );
}

/** The missing step on the right of New Map, where the latest map is otherwise. */
export function SetupStage({ setup }: { setup: SetupState }) {
  const { step, update, busy, progress, error, act } = setup;
  const engine = step === "engine";
  const title = engine ? (update ? T.engineUpdate : T.engineTitle) : T.folderTitle;
  const pct = progress?.pct ?? 0;
  return (
    <div className="setup">
      <h2 style={{ fontSize: titleSize(title) }}>{title}</h2>
      <p>{engine ? (update ? T.engineUpdateHint : T.engineHint) : T.folderHint}</p>
      {engine && busy ? (
        <div className="load" role="status">
          <b>{T.stages[progress?.stage ?? "downloading"]}</b>
          <span>
            {progress?.stage === "downloading" &&
              T.amount(gb(progress.bytesDownloaded), gb(progress.totalBytes))}
          </span>
          <b>{pct}%</b>
          <Bar pct={pct} />
          <small>{T.meanwhile}</small>
        </div>
      ) : (
        <div className="go">
          <button type="button" className="btn pri" onClick={act}>
            {!engine ? <FolderOpen /> : error ? <RotateCcw /> : <Download />}
            {!engine ? T.folderPick : error ? T.retry : update ? T.update : T.download}
          </button>
          {engine && <small>{T.size}</small>}
        </div>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}

/** The same step at the bottom of the panel, on every other page. */
export function SetupStrip({ setup }: { setup: SetupState }) {
  const { step, update, busy, progress, error, act } = setup;
  const engine = step === "engine";
  const pct = progress?.pct ?? 0;
  const working = engine && busy;
  return (
    <div className="job need" data-testid="setup-strip">
      <span>
        <b>{working ? T.stages[progress?.stage ?? "downloading"] : !engine ? T.folderNeeded : update ? T.engineUpdate : T.engineNeeded}</b>
        {working ? <Bar pct={pct} /> : <small className={error ? "error" : undefined} title={error ?? undefined}>{!error ? T.mapsWait : engine ? T.stopped : error}</small>}
      </span>
      {working ? (
        <small>{pct}%</small>
      ) : (
        <button type="button" className="btn small" onClick={act}>
          {!engine ? T.choose : error ? T.retry : update ? T.update : T.download}
        </button>
      )}
    </div>
  );
}
