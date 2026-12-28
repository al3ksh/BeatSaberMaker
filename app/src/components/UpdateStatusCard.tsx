import { EN } from "../i18n/en";
import type { UpdateStatus } from "../types";

const U = EN.updateCard;

/** The update state, at the bottom of the Settings panel. */
export function UpdateStatusCard({
  status,
  appVersion,
}: {
  status: UpdateStatus;
  appVersion: string;
}) {
  const check = () => window.bsm.checkForUpdates();
  let title: string | null = null;
  let sub: string | null = null;
  let label: string | null = U.check;
  let onClick = check;
  let progress = false;

  switch (status.state) {
    case "checking":
      title = U.checkingTitle;
      break;
    case "not-available":
      title = U.upToDateTitle;
      sub = U.upToDateSub(appVersion);
      label = U.checkAgain;
      break;
    case "available":
    case "downloading":
      title = U.foundTitle(status.version);
      sub = U.downloading(status.pct);
      label = null;
      progress = true;
      break;
    case "downloaded":
      title = U.readyTitle(status.version);
      sub = U.readySub;
      label = U.install;
      onClick = () => window.bsm.installUpdate();
      break;
    case "error":
      title = U.errorTitle;
      sub = U.errorSub;
      label = U.tryAgain;
      break;
  }

  const unknownPct = status.pct === undefined;
  const pct = Math.max(0, Math.min(100, status.pct ?? 0));
  return (
    <div className="end stack" data-testid="update-card" data-state={status.state}>
      {title && (
        <div role="status">
          <p>{title}</p>
          {sub && <p className="d wrap">{sub}</p>}
          {progress && (
            <div className="bar">
              <i
                data-testid="update-progress"
                className={unknownPct ? "opacity-40 motion-safe:animate-pulse" : ""}
                style={{ width: unknownPct ? "100%" : `${pct}%` }}
              />
            </div>
          )}
        </div>
      )}
      {label && (
        <button
          type="button"
          className={status.state === "downloaded" ? "btn pri" : "btn grow"}
          disabled={status.state === "checking"}
          onClick={onClick}
        >
          {label}
        </button>
      )}
    </div>
  );
}
