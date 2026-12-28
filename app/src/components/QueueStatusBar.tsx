import { EN } from "../i18n/en";
import type { QueueItem } from "../types";

/** The running map in the top bar, outside the Queue tab. */
export function QueueStatusBar({
  items,
  onOpenQueue,
}: {
  items: QueueItem[];
  onOpenQueue: () => void;
}) {
  const active = items.find((i) => i.status === "downloading" || i.status === "running");
  if (!active) return null;
  const pct = active.progress?.pct ?? 0;
  const title = active.request.title;

  return (
    <button
      type="button"
      className="run"
      data-testid="queue-status-bar"
      aria-label={`${EN.queue.openQueue}: ${title}, ${pct}%`}
      title={EN.queue.openQueue}
      onClick={onOpenQueue}
    >
      <span>{title}</span>
      <b role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
        <i style={{ width: `${pct}%` }} />
      </b>
    </button>
  );
}
