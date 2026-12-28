import { useState } from "react";
import { EN } from "../i18n/en";
import type { DevicePref, EngineInfo, Settings, UpdateStatus } from "../types";
import { Screen } from "./layout";
import { Select } from "./ui/primitives";
import { UpdateStatusCard } from "./UpdateStatusCard";

const S = EN.settings;

export interface SettingsViewProps {
  settings: Settings;
  info: EngineInfo | null;
  appVersion: string;
  updateStatus: UpdateStatus;
  onSettingsSaved: (next: Settings) => void;
}

export function SettingsView({
  settings,
  info,
  appVersion,
  updateStatus,
  onSettingsSaved,
}: SettingsViewProps) {
  const [folderError, setFolderError] = useState<string | null>(null);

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
      aside={
        <>
          <span className="t title !mt-0">
            {S.version} {appVersion}
          </span>
          <span className="d">
            {S.engine} {info?.version ?? "-"}
          </span>
          <UpdateStatusCard status={updateStatus} appVersion={appVersion} />
        </>
      }
    >
      <h1>{S.title}</h1>
      <div className="set wide">
        <span>{S.customLevelsLabel}</span>
        <span className="min-w-0">
          <span className="block text-sm break-all">{settings.customLevels || "-"}</span>
          <button type="button" className="link !py-0 text-sm" onClick={handleAutoDetect}>
            {S.detectAuto}
          </button>
          {folderError && <span className="error block">{folderError}</span>}
        </span>
        <button
          type="button"
          className="btn small"
          aria-label={`${S.changeFolder} ${S.customLevelsLabel}`}
          onClick={handlePickCustomLevels}
        >
          {S.changeFolder}
        </button>
      </div>
      <div className="set wide">
        <span>{S.exportDirLabel}</span>
        <span className="min-w-0 text-sm break-all">{settings.exportDir}</span>
        <button
          type="button"
          className="btn small"
          aria-label={`${S.changeFolder} ${S.exportDirLabel}`}
          onClick={handlePickExportDir}
        >
          {S.changeFolder}
        </button>
      </div>
      <div className="set wide">
        <span>{S.deviceLabel}</span>
        <div className="min-w-0">
          <Select
            className="down -ml-2"
            ariaLabel={S.deviceLabel}
            value={settings.device}
            options={(["auto", "cuda", "cpu"] as DevicePref[]).map((value) => ({
              value,
              label: S.devices[value],
            }))}
            onChange={(device) => void save({ device: device as DevicePref })}
          />
          <p className="d wrap">
            {info?.cuda_available
              ? `${S.gpuDetectedPrefix} ${info.gpu_name ?? "NVIDIA CUDA"}`
              : S.cpuNotice}
          </p>
        </div>
      </div>
      <div className="set wide border-b border-[color:var(--line)]">
        <span>{S.logs}</span>
        <span className="text-sm">{S.logsHint}</span>
        <button type="button" className="btn small" onClick={() => window.bsm.openLogs()}>
          {S.openLogs}
        </button>
      </div>
    </Screen>
  );
}
