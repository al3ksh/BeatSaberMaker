import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { MapGenerationConfig, QueueItem } from "../types";
import { QueueStatusBar } from "./QueueStatusBar";

const BASE_CONFIG: MapGenerationConfig = {
  mode: "pack",
  levels: ["Hard", "Expert", "ExpertPlus"],
  nps: null,
  styles: [],
  ornaments: null,
  lights: 2,
  environment: "DefaultEnvironment",
  seed: 123,
  lightsRules: false,
};

function makeItem(overrides: Partial<QueueItem> & { id: string }): QueueItem {
  return {
    status: "waiting",
    request: {
      sourceType: "youtube",
      sourcePathOrUrl: "https://youtube.com/watch?v=1",
      title: `Track ${overrides.id}`,
      artist: "Artist",
      coverPath: null,
      config: BASE_CONFIG,
    },
    thumbnailUrl: null,
    enqueuedAt: "2026-11-24T12:00:00.000Z",
    startedAt: null,
    finishedAt: null,
    progress: null,
    errorCode: null,
    result: null,
    entry: null,
    ...overrides,
  };
}

describe("QueueStatusBar", () => {
  it("shows the running map with its progress and opens the queue", () => {
    const onOpenQueue = vi.fn();
    const { container, rerender } = render(
      <QueueStatusBar items={[]} onOpenQueue={onOpenQueue} />,
    );
    expect(container).toBeEmptyDOMElement();

    rerender(
      <QueueStatusBar
        items={[
          makeItem({ id: "w1" }),
          makeItem({ id: "a1", status: "running", progress: { stage: "notes", pct: 54 } }),
        ]}
        onOpenQueue={onOpenQueue}
      />,
    );
    expect(screen.getByText("Track a1")).toBeInTheDocument();
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "54");
    fireEvent.click(screen.getByRole("button", { name: /open queue/i }));
    expect(onOpenQueue).toHaveBeenCalled();
  });

  it("stays out of the way when nothing is running", () => {
    const { container } = render(
      <QueueStatusBar
        items={[makeItem({ id: "d1", status: "done" }), makeItem({ id: "w1" })]}
        onOpenQueue={vi.fn()}
      />,
    );
    expect(container).toBeEmptyDOMElement();
  });
});
