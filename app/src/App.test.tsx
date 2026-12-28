import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EN } from "./i18n/en";
import type { LibraryEntry, QueueItem, QueueProgressEvent } from "./types";
import { App } from "./App";

const originalBsm = (window as unknown as { bsm?: unknown }).bsm;

afterEach(() => {
  if (originalBsm === undefined) {
    delete (window as unknown as { bsm?: unknown }).bsm;
  } else {
    (window as unknown as { bsm?: unknown }).bsm = originalBsm;
  }
});

function makeEntry(id: string, title: string): LibraryEntry {
  return {
    id,
    title,
    artist: "Camellia",
    folder: `C:\\CL\\BSM - ${title}`,
    createdAt: "2026-11-24T12:00:00.000Z",
    bpm: 180,
    levels: [{ rank: "Expert", nps: 5.5, nNotes: 500, nArcs: 5, nChains: 2 }],
    nWalls: 10,
    nBombs: 2,
    nLights: 60,
    environment: "DefaultEnvironment",
    audioCachePath: `C:\\media\\${id}\\audio.ogg`,
    coverCachePath: `C:\\media\\${id}\\cover.png`,
    config: {
      mode: "pack",
      levels: ["Hard", "Expert", "ExpertPlus"],
      nps: null,
      styles: [],
      ornaments: null,
      lights: 2,
      environment: "DefaultEnvironment",
      seed: 42,
      lightsRules: false,
    },
  };
}

function makeQueueItem(overrides: Partial<QueueItem> & { id: string }): QueueItem {
  return {
    status: "waiting",
    request: {
      sourceType: "youtube",
      sourcePathOrUrl: "https://youtu.be/1",
      title: `Track ${overrides.id}`,
      artist: "Camellia",
      coverPath: null,
      config: {
        mode: "pack",
        levels: ["Hard", "Expert", "ExpertPlus"],
        nps: null,
        styles: [],
        ornaments: null,
        lights: 2,
        environment: "DefaultEnvironment",
        seed: 42,
        lightsRules: false,
      },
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

// New Map stays mounted and lists the newest maps too.
const inWall = async (title: string) =>
  within(await screen.findByTestId("library-list")).findByText(title);

describe("App queue integration", () => {
  it("shows Queue tab badge, bottom QueueStatusBar, live library updates, and Shift+Click library regenerate", async () => {
    const e1 = makeEntry("e1", "GHOST");
    const e2 = makeEntry("e2", "Spin Eternally");

    let queueChangedCb: ((items: QueueItem[]) => void) | null = null;
    let queueProgressCb: ((ev: QueueProgressEvent) => void) | null = null;
    let libraryChangedCb: ((entries: LibraryEntry[]) => void) | null = null;

    const enqueueGeneration = vi.fn(async () => makeQueueItem({ id: "q-new" }));
    const cancelQueueItem = vi.fn(async () => []);
    const readCoverDataUrl = vi.fn(async (p: string) => `data:image/png;base64,${p}`);

    const initialQueue: QueueItem[] = [
      makeQueueItem({
        id: "q1",
        status: "running",
        request: {
          sourceType: "youtube",
          sourcePathOrUrl: "https://youtu.be/ghost",
          title: "Running Track",
          artist: "Camellia",
          coverPath: null,
          config: e1.config,
        },
        progress: { stage: "notes", pct: 40 },
      }),
      makeQueueItem({ id: "q2", status: "waiting" }),
      makeQueueItem({ id: "q3", status: "failed", errorCode: "internal" }),
    ];

    (window as unknown as { bsm: unknown }).bsm = {
      getStartupState: vi.fn(async () => ({
        needsEnginePack: false,
        engineVersion: "4",
        appVersion: "0.1.4",
        settings: {
          customLevels: "C:\\CL",
          device: "auto",
          exportDir: "C:\\Exp",
          engineVersionInstalled: "4",
        },
        info: {
          version: "4",
          cuda_available: true,
          gpu_name: "RTX",
          active_device: "cuda",
          detected_custom_levels: "C:\\CL",
          has_layer_models: true,
          missing_layer_models: [],
          environments: ["DefaultEnvironment"],
          styles: ["tech"],
        },
      })),
      listLibrary: vi.fn(async () => [e1]),
      readCoverDataUrl,
      getQueue: vi.fn(async () => initialQueue),
      enqueueGeneration,
      cancelQueueItem,
      retryQueueItem: vi.fn(async () => initialQueue),
      moveQueueItem: vi.fn(async () => initialQueue),
      clearFinishedQueue: vi.fn(async () => initialQueue),
      onQueueChanged: vi.fn((cb: (items: QueueItem[]) => void) => {
        queueChangedCb = cb;
        return () => {
          queueChangedCb = null;
        };
      }),
      onQueueProgress: vi.fn((cb: (ev: QueueProgressEvent) => void) => {
        queueProgressCb = cb;
        return () => {
          queueProgressCb = null;
        };
      }),
      onLibraryChanged: vi.fn((cb: (entries: LibraryEntry[]) => void) => {
        libraryChangedCb = cb;
        return () => {
          libraryChangedCb = null;
        };
      }),
      onUpdateStatus: vi.fn(() => () => {}),
    };

    render(<App />);

    expect(await screen.findByTestId("queue-status-bar")).toBeInTheDocument();
    expect(screen.getByTestId("queue-tab-count")).toHaveTextContent("2");
    expect(screen.getByTestId("queue-tab-failed-dot")).toBeInTheDocument();
    expect(screen.getByText("Running Track")).toBeInTheDocument();

    act(() => {
      queueProgressCb?.({ id: "q1", stage: "layers", pct: 75 });
    });
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "75");

    fireEvent.click(screen.getByRole("button", { name: /open queue/i }));
    expect(screen.queryByTestId("queue-status-bar")).not.toBeInTheDocument();
    expect(screen.getByTestId("queue-section-now")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: new RegExp(EN.nav.library, "i") }));
    expect(await screen.findAllByText("GHOST")).not.toHaveLength(0);
    expect(screen.getByTestId("queue-status-bar")).toBeInTheDocument();

    act(() => {
      libraryChangedCb?.([e1, e2]);
    });
    expect(await inWall("Spin Eternally")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /ghost/i }));
    expect(screen.queryByTestId("queue-status-bar")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Regenerate" }), { shiftKey: true });

    await waitFor(() => expect(enqueueGeneration).toHaveBeenCalledTimes(1));
    expect(enqueueGeneration).toHaveBeenCalledWith(
      expect.objectContaining({
        sourceType: "cached",
        sourcePathOrUrl: e1.audioCachePath,
        title: e1.title,
        regenerateId: e1.id,
      }),
    );
    expect(screen.getAllByText("GHOST")).not.toHaveLength(0);
    expect(screen.getByText(EN.queue.addedNotice("GHOST"))).toBeInTheDocument();

    // Finished while another tab is open: says so, and the map is new in My Maps.
    fireEvent.click(screen.getByRole("button", { name: "All maps" }));
    act(() => {
      queueChangedCb?.([{ ...initialQueue[0], status: "done", entry: e2 }]);
    });
    expect(screen.getByText(EN.queue.readyNotice)).toBeInTheDocument();
    expect(screen.getByText(EN.library.fresh)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: EN.queue.open }));
    expect(screen.getByTestId("map-view")).toHaveTextContent("Spin Eternally");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByText(EN.library.fresh)).not.toBeInTheDocument();
    expect(screen.queryByTestId("queue-status-bar")).not.toBeInTheDocument();
  });

  it("offers a map's actions on a right click and asks before deleting it", async () => {
    const [e1, e2] = [makeEntry("e1", "GHOST"), makeEntry("e2", "Spin Eternally")];
    const deleteLibraryEntry = vi.fn(async () => [e2]);
    const openPath = vi.fn();
    (window as unknown as { bsm: unknown }).bsm = {
      getStartupState: vi.fn(async () => ({
        needsEnginePack: false,
        engineVersion: "4",
        appVersion: "0.1.5",
        settings: { customLevels: "C:\\CL", device: "auto", exportDir: "C:\\Exp", engineVersionInstalled: "4" },
        info: null,
      })),
      listLibrary: vi.fn(async () => [e1, e2]),
      getQueue: vi.fn(async () => []),
      deleteLibraryEntry,
      openPath,
    };
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: EN.nav.library }));
    const rightClick = async () => fireEvent.contextMenu(await inWall("GHOST"));

    await rightClick();
    fireEvent.click(screen.getByRole("menuitem", { name: EN.library.openFolder }));
    expect(openPath).toHaveBeenCalledWith(e1.folder);
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();

    await rightClick();
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();

    await rightClick();
    fireEvent.click(screen.getByRole("menuitem", { name: EN.library.delete }));
    expect(screen.getByRole("alertdialog")).toHaveTextContent("GHOST");
    fireEvent.click(screen.getByRole("button", { name: EN.common.cancel }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(deleteLibraryEntry).not.toHaveBeenCalled();

    await rightClick();
    fireEvent.click(screen.getByRole("menuitem", { name: EN.library.delete }));
    fireEvent.click(screen.getByRole("button", { name: EN.library.confirmDelete }));
    await waitFor(() => expect(deleteLibraryEntry).toHaveBeenCalledWith("e1"));
    await waitFor(() =>
      expect(within(screen.getByTestId("library-list")).queryByText("GHOST")).not.toBeInTheDocument(),
    );
  });

  it("preserves live onLibraryChanged entries when initial listLibrary resolves late", async () => {
    const e1 = makeEntry("e1", "GHOST");
    const e2 = makeEntry("e2", "Spin Eternally");

    let resolveList!: (entries: LibraryEntry[]) => void;
    const listPromise = new Promise<LibraryEntry[]>((resolve) => {
      resolveList = resolve;
    });
    let libraryChangedCb: ((entries: LibraryEntry[]) => void) | null = null;
    const readCoverDataUrl = vi.fn(async (p: string) => `data:image/png;base64,${p}`);

    (window as unknown as { bsm: unknown }).bsm = {
      getStartupState: vi.fn(async () => ({
        needsEnginePack: false,
        engineVersion: "4",
        appVersion: "0.1.4",
        settings: {
          customLevels: "C:\\CL",
          device: "auto",
          exportDir: "C:\\Exp",
          engineVersionInstalled: "4",
        },
        info: {
          version: "4",
          cuda_available: true,
          gpu_name: "RTX",
          active_device: "cuda",
          detected_custom_levels: "C:\\CL",
          has_layer_models: true,
          missing_layer_models: [],
          environments: ["DefaultEnvironment"],
          styles: ["tech"],
        },
      })),
      listLibrary: vi.fn(() => listPromise),
      readCoverDataUrl,
      getQueue: vi.fn(async () => []),
      enqueueGeneration: vi.fn(),
      cancelQueueItem: vi.fn(),
      retryQueueItem: vi.fn(),
      moveQueueItem: vi.fn(),
      clearFinishedQueue: vi.fn(),
      onQueueChanged: vi.fn(() => () => {}),
      onQueueProgress: vi.fn(() => () => {}),
      onLibraryChanged: vi.fn((cb: (entries: LibraryEntry[]) => void) => {
        libraryChangedCb = cb;
        return () => {
          libraryChangedCb = null;
        };
      }),
      onUpdateStatus: vi.fn(() => () => {}),
    };

    render(<App />);
    const libTabBtn = await screen.findByRole("button", { name: new RegExp(EN.nav.library, "i") });

    act(() => {
      libraryChangedCb?.([e1, e2]);
    });

    fireEvent.click(libTabBtn);
    expect(await inWall("Spin Eternally")).toBeInTheDocument();

    await act(async () => {
      resolveList([e1]);
      await Promise.resolve();
    });

    expect(await inWall("Spin Eternally")).toBeInTheDocument();
  });

  it("does not let stale initial cover sync overwrite covers from a newer onLibraryChanged update", async () => {
    const e1 = makeEntry("e1", "GHOST");
    const e2 = makeEntry("e2", "Spin Eternally");

    let resolveInitialCover!: (url: string | null) => void;
    const initialCoverPromise = new Promise<string | null>((resolve) => {
      resolveInitialCover = resolve;
    });
    let libraryChangedCb: ((entries: LibraryEntry[]) => void) | null = null;
    const readCoverDataUrl = vi.fn((p: string) => {
      if (readCoverDataUrl.mock.calls.length === 1) {
        return initialCoverPromise;
      }
      return Promise.resolve(`data:image/png;base64,${p}`);
    });

    (window as unknown as { bsm: unknown }).bsm = {
      getStartupState: vi.fn(async () => ({
        needsEnginePack: false,
        engineVersion: "4",
        appVersion: "0.1.4",
        settings: {
          customLevels: "C:\\CL",
          device: "auto",
          exportDir: "C:\\Exp",
          engineVersionInstalled: "4",
        },
        info: {
          version: "4",
          cuda_available: true,
          gpu_name: "RTX",
          active_device: "cuda",
          detected_custom_levels: "C:\\CL",
          has_layer_models: true,
          missing_layer_models: [],
          environments: ["DefaultEnvironment"],
          styles: ["tech"],
        },
      })),
      listLibrary: vi.fn(async () => [e1]),
      readCoverDataUrl,
      getQueue: vi.fn(async () => []),
      enqueueGeneration: vi.fn(),
      cancelQueueItem: vi.fn(),
      retryQueueItem: vi.fn(),
      moveQueueItem: vi.fn(),
      clearFinishedQueue: vi.fn(),
      onQueueChanged: vi.fn(() => () => {}),
      onQueueProgress: vi.fn(() => () => {}),
      onLibraryChanged: vi.fn((cb: (entries: LibraryEntry[]) => void) => {
        libraryChangedCb = cb;
        return () => {
          libraryChangedCb = null;
        };
      }),
      onUpdateStatus: vi.fn(() => () => {}),
    };

    render(<App />);
    const libTabBtn = await screen.findByRole("button", { name: new RegExp(EN.nav.library, "i") });

    await waitFor(() => expect(readCoverDataUrl).toHaveBeenCalledTimes(1));

    act(() => {
      libraryChangedCb?.([e1, e2]);
    });

    await waitFor(() => expect(readCoverDataUrl).toHaveBeenCalledWith(e2.coverCachePath));

    await act(async () => {
      resolveInitialCover("data:image/png;base64,stale-e1");
      await Promise.resolve();
    });

    fireEvent.click(libTabBtn);
    const cover = (name: RegExp) =>
      screen.getByRole("button", { name }).querySelector("img")?.getAttribute("src");
    await waitFor(() => expect(cover(/spin eternally/i)).toContain("e2"));
    expect(cover(/ghost/i)).toBe(`data:image/png;base64,${e1.coverCachePath}`);
  });
});
