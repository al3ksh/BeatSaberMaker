import { describe, expect, it, vi } from "vitest";
import { runMessage, trayLine, watchQueue } from "./background";
import type { QueueItem } from "./types";

const item = (id: string, status: QueueItem["status"], pct?: number) =>
  ({ id, status, request: { title: id }, progress: pct === undefined ? null : { stage: "notes", pct } }) as QueueItem;

describe("background queue", () => {
  it("describes the queue in the tray", () => {
    expect(trayLine([])).toBe("Nothing in the queue");
    expect(trayLine([item("A", "done"), item("B", "waiting")])).toBe("1 waiting");
    expect(trayLine([item("A", "running", 40), item("B", "waiting")], 46)).toBe("A 46%, 1 more waiting");
    expect(trayLine([item("A", "downloading")])).toBe("A");
  });

  it("reports once, when nothing is left to do", () => {
    const onEnd = vi.fn();
    const watch = watchQueue(onEnd);
    // What was finished before does not count.
    watch([item("old", "done"), item("A", "running"), item("B", "waiting"), item("C", "waiting")]);
    watch([item("old", "done"), item("A", "done"), item("B", "running"), item("C", "waiting")]);
    expect(onEnd).not.toHaveBeenCalled();
    watch([item("old", "done"), item("A", "done"), item("B", "failed"), item("C", "done")]);
    watch([item("old", "done"), item("A", "done"), item("B", "failed"), item("C", "done")]);
    expect(onEnd).toHaveBeenCalledTimes(1);
    const run = onEnd.mock.calls[0][0];
    expect(runMessage(run)).toEqual({ title: "2 maps are ready", body: "A, C. One map could not be made." });

    watch([item("D", "waiting")]);
    watch([item("D", "done")]);
    expect(runMessage(onEnd.mock.calls[1][0])).toEqual({ title: "Your map is ready", body: "D" });
  });

  it("says nothing about maps that were cancelled or removed", () => {
    const onEnd = vi.fn();
    const watch = watchQueue(onEnd);
    watch([item("A", "running"), item("B", "waiting")]);
    watch([item("A", "cancelled")]);
    expect(onEnd).not.toHaveBeenCalled();
  });
});
