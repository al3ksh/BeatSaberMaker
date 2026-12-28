import { Settings } from "lucide-react";
import { EN } from "../i18n/en";
import type { UpdateStatus } from "../types";

export function SettingsButton({
  updateState,
  current,
  onClick,
}: {
  updateState: UpdateStatus["state"];
  current?: boolean;
  onClick: () => void;
}) {
  const busy = updateState === "available" || updateState === "downloading";
  const ready = updateState === "downloaded";
  const label = busy
    ? EN.nav.settingsUpdateDownloading
    : ready
      ? EN.nav.settingsUpdateReady
      : EN.nav.settings;
  return (
    <button
      type="button"
      className="tab gear"
      aria-current={current ? "page" : undefined}
      aria-label={label}
      title={label}
      onClick={onClick}
    >
      <Settings />
      {EN.nav.settings}
      {(busy || ready) && (
        <span
          data-testid="settings-update-dot"
          aria-hidden="true"
          className={`alert ${
            busy ? "bg-blue-500 animate-pulse motion-reduce:animate-none" : "bg-emerald-500"
          }`}
        />
      )}
    </button>
  );
}
