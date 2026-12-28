import type { QueueItem } from "./types";

const isActive = ({ status }: QueueItem) => status === "downloading" || status === "running";
const isOpen = (item: QueueItem) => item.status === "waiting" || isActive(item);

/** The queue in a few words, for the icon in the tray. */
export function trayLine(items: QueueItem[], pct?: number): string {
  const active = items.find(isActive);
  const waiting = items.filter((item) => item.status === "waiting").length;
  if (!active) return waiting ? `${waiting} waiting` : "Nothing in the queue";
  const share = pct ?? active.progress?.pct;
  const more = waiting ? `, ${waiting} more waiting` : "";
  return `${active.request.title}${share === undefined ? "" : ` ${share}%`}${more}`;
}

export interface QueueRun {
  /** The finished maps, in the order they were made. */
  done: QueueItem[];
  failed: number;
}

/** Tells when the queue has run out of work, and what came of it. */
export function watchQueue(onEnd: (run: QueueRun) => void): (items: QueueItem[]) => void {
  const open = new Set<string>();
  let run: QueueRun = { done: [], failed: 0 };
  return (items) => {
    for (const item of items) {
      if (isOpen(item)) {
        open.add(item.id);
      } else if (open.delete(item.id)) {
        if (item.status === "done") run.done.push(item);
        else if (item.status === "failed") run.failed += 1;
      }
    }
    const left = new Set(items.map((item) => item.id));
    for (const id of open) if (!left.has(id)) open.delete(id);
    if (open.size > 0 || (run.done.length === 0 && run.failed === 0)) return;
    const ended = run;
    run = { done: [], failed: 0 };
    onEnd(ended);
  };
}

export function runMessage({ done, failed }: QueueRun): { title: string; body: string } {
  const lost = failed === 0 ? "" : failed === 1 ? "One map could not be made." : `${failed} maps could not be made.`;
  if (done.length === 0) return { title: "The queue is finished", body: lost };
  const title = done.length === 1 ? "Your map is ready" : `${done.length} maps are ready`;
  const names = done.map((item) => item.request.title).join(", ");
  return { title, body: lost ? `${names}. ${lost}` : names };
}
