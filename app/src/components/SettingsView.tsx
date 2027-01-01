import { AppWindow, Cpu, Download, FileText, FolderOpen, Gamepad2 } from "lucide-react";
import { useState } from "react";
import { EN } from "../i18n/en";
import type { DevicePref, EngineInfo, Games, Settings, UpdateStatus } from "../types";
import { useBackdrop } from "./Backdrop";
import { Facts, Screen } from "./layout";
import { Select } from "./ui/primitives";
import { UpdateStatusCard } from "./UpdateStatusCard";

const S = EN.settings;

export interface SettingsViewProps {
  settings: Settings;
  info: EngineInfo | null;
  appVersion: string;
  updateStatus: UpdateStatus;
  games?: Games;
  onSettingsSaved: (next: Settings) => void;
}

export function SettingsView({
  settings,
  info,
  appVersion,
  updateStatus,
  games,
  onSettingsSaved,
}: SettingsViewProps) {
  const [folderError, setFolderError] = useState<string | null>(null);
  useBackdrop(true, "same");
  const game = games?.current ?? null;
  const closing = settings.closeToTray === false ? "quit" : "tray";

  async function save(partial: Partial<Settings>) {
    onSettingsSaved(await window.bsm.saveSettings(partial));
  }

  async function handlePickCustomLevels() {
    setFolderError(null);
    const picked = await window.bsm.pickFolder(S.customLevelsLabel);
    if (!picked) return;
    const res = await window.bsm.validateCustomLevels(picked);
    if (res.valid && res.resolvedPath) {
      await save({ customLevels: res.resolvedPath });
    } else {
      setFolderError(S.customLevelsInvalid);
    }
  }

  async function handleAutoDetect() {
    setFolderError(null);
    const fresh = await window.bsm.getInfo();
    if (fresh.detected_custom_levels) {
      await save({ customLevels: fresh.detected_custom_levels });
    } else {
      setFolderError(S.customLevelsInvalid);
    }
  }

  async function handlePickExportDir() {
    const picked = await window.bsm.pickFolder(S.exportDirLabel);
    if (picked) await save({ exportDir: picked });
  }

  return (
    <Screen
      panel={
        <>
          <h1>{S.title}</h1>
          <div className="sets">
            <div>
              <FolderOpen />
              <span>
                <b>{S.customLevelsLabel}</b>
                <small className="path" title={settings.customLevels}>
                  {settings.customLevels || "-"}
                </small>
              </span>
              <button
                type="button"
                className="btn small"
                aria-label={`${S.changeFolder} ${S.customLevelsLabel}`}
                onClick={handlePickCustomLevels}
              >
                {S.changeFolder}
              </button>
              {info && (
                <button type="button" className="under" onClick={handleAutoDetect}>
                  {S.detectAuto}
                </button>
              )}
              {folderError && <span className="under error">{folderError}</span>}
            </div>
            <div>
              <Gamepad2 />
              <span>
                <b>{S.gameLabel}</b>
                <small>{!game ? "-" : game.noodle ? S.noodleYes : S.noodleNo}</small>
              </span>
              {game &&
                (games!.games.length >= 2 ? (
                  <Select
                    className="down"
                    ariaLabel={S.gameLabel}
                    value={game.customLevels}
                    options={games!.games.map((g) => ({ value: g.customLevels, label: g.name }))}
                    onChange={(customLevels) => void save({ customLevels })}
                  />
                ) : (
                  <span>{game.version ?? game.name}</span>
                ))}
            </div>
            <div>
              <Download />
              <span>
                <b>{S.exportDirLabel}</b>
                <small className="path" title={settings.exportDir}>
                  {settings.exportDir}
                </small>
              </span>
              <button
                type="button"
                className="btn small"
                aria-label={`${S.changeFolder} ${S.exportDirLabel}`}
                onClick={handlePickExportDir}
              >
                {S.changeFolder}
              </button>
            </div>
            <div>
              <Cpu />
              <span>
                <b>{S.deviceLabel}</b>
                <small>
                  {!info
                    ? "-"
                    : info.cuda_available
                      ? `${S.gpuDetectedPrefix} ${info.gpu_name ?? "NVIDIA CUDA"}`
                      : S.cpuNotice}
                </small>
              </span>
              <Select
                className="down"
                ariaLabel={S.deviceLabel}
                value={settings.device}
                options={(["auto", "cuda", "cpu"] as DevicePref[]).map((value) => ({
                  value,
                  label: S.devices[value],
                }))}
                onChange={(device) => void save({ device: device as DevicePref })}
              />
            </div>
            <div>
              <AppWindow />
              <span>
                <b>{S.closeLabel}</b>
                <small>{S.closeHint[closing]}</small>
              </span>
              <Select
                className="down"
                ariaLabel={S.closeLabel}
                value={closing}
                options={(["tray", "quit"] as const).map((value) => ({
                  value,
                  label: S.close[value],
                  short: S.closeShort[value],
                }))}
                onChange={(next) => void save({ closeToTray: next === "tray" })}
              />
            </div>
            <div>
              <FileText />
              <span>
                <b>{S.logs}</b>
                <small>{S.logsHint}</small>
              </span>
              <button
                type="button"
                className="btn small"
                aria-label={S.openLogs}
                onClick={() => window.bsm.openLogs()}
              >
                {S.open}
              </button>
            </div>
          </div>
        </>
      }
    >
      <p className="over">{EN.appName}</p>
      <h2 className="version">{appVersion}</h2>
      <Facts>
        <span>
          <Cpu />
          {S.engine} {info?.version ?? "-"}
        </span>
      </Facts>
      <UpdateStatusCard status={updateStatus} appVersion={appVersion} />
    </Screen>
  );
}
