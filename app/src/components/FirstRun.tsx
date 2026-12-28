import { useEffect, useState } from "react";
import { EN } from "../i18n/en";
import type { EngineInfo, EnginePackProgress, Settings, StartupState } from "../types";
import { Screen } from "./layout";

const F = EN.firstRun;

export interface FirstRunProps {
  startup: StartupState;
  onComplete: (settings: Settings, info: EngineInfo | null) => void;
}

export function FirstRun({ startup, onComplete }: FirstRunProps) {
  const [engineReady, setEngineReady] = useState(!startup.needsEnginePack);
  const [downloading, setDownloading] = useState(false);
  const [packProgress, setPackProgress] = useState<EnginePackProgress | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const initialFolder =
    startup.settings.customLevels || startup.info?.detected_custom_levels || "";
  const [folder, setFolder] = useState(initialFolder);
  const [folderValid, setFolderValid] = useState(Boolean(initialFolder));
  const [folderError, setFolderError] = useState<string | null>(null);
  const [info, setInfo] = useState<EngineInfo | null>(startup.info);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    const unsub = window.bsm.onEnginePackProgress?.((ev) => {
      setPackProgress(ev);
    });
    return () => {
      unsub?.();
    };
  }, []);

  async function handleDownloadEngine() {
    setDownloading(true);
    setDownloadError(null);
    try {
      await window.bsm.installEnginePack();
      const fetchedInfo = await window.bsm.getInfo();
      setInfo(fetchedInfo);
      setEngineReady(true);
      if (!folder && fetchedInfo.detected_custom_levels) {
        setFolder(fetchedInfo.detected_custom_levels);
        setFolderValid(true);
        setFolderError(null);
      }
    } catch {
      setDownloadError(F.errorDownload);
    } finally {
      setDownloading(false);
    }
  }

  async function handlePickFolder() {
    setFolderError(null);
    const picked = await window.bsm.pickFolder(F.folderLabel);
    if (!picked) return;
    const res = await window.bsm.validateCustomLevels(picked);
    if (res.valid && res.resolvedPath) {
      setFolder(res.resolvedPath);
      setFolderValid(true);
      setFolderError(null);
    } else {
      setFolder(picked);
      setFolderValid(false);
      setFolderError(F.invalidFolder);
    }
  }

  async function handleContinue() {
    if (!engineReady || !folderValid || !folder) return;
    setSaving(true);
    try {
      const nextSettings = await window.bsm.saveSettings({ customLevels: folder });
      onComplete(nextSettings, info);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="shell">
      <header className="top">
        <span className="logo" aria-hidden="true">
          <i />
          <i />
        </span>
        <span>{EN.appName}</span>
      </header>
      <Screen
        aside={
          <div className="end">
            <button
              type="button"
              className="btn pri"
              disabled={!engineReady || !folderValid || saving}
              onClick={handleContinue}
            >
              {EN.common.next}
            </button>
          </div>
        }
      >
        <h1>{F.title}</h1>
        <p className="d wrap mb-5">{F.subtitle}</p>
        <div className="set wide">
          <span>{F.engineLabel}</span>
          <div className="min-w-0">
            {engineReady && <p className="text-sm">{F.engineReady}</p>}
            {downloading && packProgress && (
              <>
                <p className="facts">
                  <span>{F.stages[packProgress.stage]}</span>
                  <span>{packProgress.pct}%</span>
                </p>
                <div
                  className="bar !my-1"
                  role="progressbar"
                  aria-valuenow={packProgress.pct}
                  aria-valuemin={0}
                  aria-valuemax={100}
                >
                  <i style={{ width: `${packProgress.pct}%` }} />
                </div>
              </>
            )}
            {downloadError && <p className="error">{downloadError}</p>}
          </div>
          {!engineReady && (
            <button
              type="button"
              className="btn small"
              disabled={downloading}
              onClick={handleDownloadEngine}
            >
              {F.downloadEngine}
            </button>
          )}
        </div>
        <div className="set wide border-b border-[color:var(--line)]">
          <span>{F.folderLabel}</span>
          <div className="min-w-0">
            <p className="text-sm break-all">{folder || F.folderPlaceholder}</p>
            {info?.detected_custom_levels && folder === info.detected_custom_levels && (
              <p className="d wrap">{F.detectedHint}</p>
            )}
            {folderError && <p className="error">{folderError}</p>}
          </div>
          <button type="button" className="btn small" onClick={handlePickFolder}>
            {F.pickFolder}
          </button>
        </div>
      </Screen>
    </div>
  );
}
