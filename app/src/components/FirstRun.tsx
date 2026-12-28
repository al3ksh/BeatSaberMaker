import { ArrowRight, Cpu, FolderOpen } from "lucide-react";
import { useEffect, useState } from "react";
import { EN } from "../i18n/en";
import type { EngineInfo, EnginePackProgress, Settings, StartupState } from "../types";
import { EXAMPLE_TRACK } from "../lib/exampleTrack";
import { useBackdrop } from "./Backdrop";
import { Logo } from "./TopBar";
import { Screen, titleSize } from "./layout";

const F = EN.firstRun;
const EXAMPLE = { track: { sample: EXAMPLE_TRACK, bpm: 87, stage: "rings" as const } };

export interface FirstRunProps {
  startup: StartupState;
  onComplete: (settings: Settings, info: EngineInfo | null) => void;
}

export function FirstRun({ startup, onComplete }: FirstRunProps) {
  useBackdrop(true, EXAMPLE);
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
    <>
      <header className="top">
        <Logo bpm={EXAMPLE.track.bpm} />
      </header>
      <Screen
        panel={
          <>
            <h1>{F.title}</h1>
            <p className="dim">{F.subtitle}</p>
            <div className="sets first">
              <div>
                <Cpu />
                <span>
                  <b>{F.engineLabel}</b>
                  {engineReady && <small>{F.engineReady}</small>}
                </span>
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
                {downloading && packProgress && (
                  <div className="under">
                    {F.stages[packProgress.stage]} {packProgress.pct}%
                    <div
                      className="bar"
                      role="progressbar"
                      aria-valuenow={packProgress.pct}
                      aria-valuemin={0}
                      aria-valuemax={100}
                    >
                      <i style={{ width: `${packProgress.pct}%` }} />
                    </div>
                  </div>
                )}
                {downloadError && <p className="under error">{downloadError}</p>}
              </div>
              <div>
                <FolderOpen />
                <span>
                  <b>{F.folderLabel}</b>
                </span>
                <button type="button" className="btn small" onClick={handlePickFolder}>
                  {F.pickFolder}
                </button>
                <small className="under">{folder || F.folderPlaceholder}</small>
                {info?.detected_custom_levels && folder === info.detected_custom_levels && (
                  <p className="under">{F.detectedHint}</p>
                )}
                {folderError && <p className="under error">{folderError}</p>}
              </div>
            </div>
            <div className="acts">
              <button
                type="button"
                className="btn pri"
                disabled={!engineReady || !folderValid || saving}
                onClick={handleContinue}
              >
                {EN.common.next}
                <ArrowRight />
              </button>
            </div>
          </>
        }
      >
        <h2 style={{ fontSize: titleSize(EN.wizard.song.first) }}>{EN.wizard.song.first}</h2>
      </Screen>
    </>
  );
}
