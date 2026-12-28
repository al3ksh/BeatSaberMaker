import { EN } from "../i18n/en";
import type { QueueItem } from "../types";
import { Thumb } from "./layout";

/** The running map, at the bottom of the panel outside the Queue tab. */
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
      className="job"
      data-testid="queue-status-bar"
      aria-label={`${EN.queue.openQueue}: ${title}, ${pct}%`}
      title={EN.queue.openQueue}
      onClick={onOpenQueue}
    >
      <Thumb src={active.thumbnailUrl} />
      <span>
        <b>{title}</b>
        <span className="bar" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
          <i style={{ transform: `scaleX(${pct / 100})` }} />
        </span>
      </span>
      <small>{pct}%</small>
    </button>
  );
}
