import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as cover from "../../lib/coverColors";
import { ERRORS_EN } from "../../i18n/en";
import type { LibraryEntry, QueueItem } from "../../types";
import { Wizard } from "./Wizard";

const originalBsm = (window as unknown as { bsm?: unknown }).bsm;

afterEach(() => {
  vi.useRealTimers();
  if (originalBsm === undefined) {
    delete (window as unknown as { bsm?: unknown }).bsm;
  } else {
    (window as unknown as { bsm?: unknown }).bsm = originalBsm;
  }
});

function makeQueuedItem(title: string): QueueItem {
  return {
    id: "q-1",
    status: "waiting",
    request: {
      sourceType: "youtube",
      sourcePathOrUrl: "https://youtu.be/1",
      title,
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
        seed: 123,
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
  };
}

function makeLibraryEntry(): LibraryEntry {
  return {
    id: "lib-1",
    title: "Existing Map",
    artist: "Camellia",
    folder: "C:\\CL\\BSM - Existing Map",
    createdAt: "2026-11-20T12:00:00.000Z",
    bpm: 180,
    levels: [{ rank: "Expert", nps: 5.5, nNotes: 600, nArcs: 12, nChains: 4 }],
    nWalls: 10,
    nBombs: 2,
    nLights: 90,
    environment: "BigMirrorEnvironment",
    audioCachePath: "C:\\media\\lib-1\\audio.ogg",
    coverCachePath: "C:\\media\\lib-1\\cover.png",
    config: {
      mode: "custom",
      levels: ["Expert"],
      nps: null,
      styles: ["tech"],
      ornaments: 2,
      lights: 2,
      environment: "BigMirrorEnvironment",
      seed: 98765,
      lightsRules: false,
    },
  };
}

describe("Wizard", () => {
  it("sends the cover's colors on Auto and leaves Auto alone when the cover cannot be read", async () => {
    const read = vi.spyOn(cover, "coverColors");
    for (const [found, sent] of [
      [{ left: "#e07020", right: "#2040d0" }, "custom-e07020-2040d0"],
      [null, "auto"],
    ] as const) {
      read.mockResolvedValue(found);
      const enqueueGeneration = vi.fn(async (_: { config: { colors?: string } }) => makeQueuedItem("X"));
      (window as unknown as { bsm: unknown }).bsm = { enqueueGeneration };
      const entry = makeLibraryEntry();
      const { unmount } = render(
        <Wizard
          regenerateTarget={{ ...entry, config: { ...entry.config, colors: "auto" } }}
          onClearRegenerate={vi.fn()}
          onGoToQueue={vi.fn()}
        />,
      );
      fireEvent.click(await screen.findByRole("button", { name: /queue regeneration/i }));
      await waitFor(() => expect(enqueueGeneration).toHaveBeenCalledTimes(1));
      expect(enqueueGeneration.mock.calls[0][0].config.colors).toBe(sent);
      unmount();
    }
    read.mockRestore();
  });

  it("enqueues the picked song, gets ready for the next one, and clears the regenerate target", async () => {
    const enqueueGeneration = vi.fn(async () => makeQueuedItem("GHOST"));
    const searchYouTube = vi.fn(async () => [
      {
        id: "1",
        url: "https://youtu.be/1",
        title: "Camellia - GHOST",
        artist: "Camellia",
        track_title: "GHOST",
        channel: "Camellia",
        duration_s: 240,
        thumbnail_url: "https://i.ytimg.com/vi/1/hqdefault.jpg",
      },
    ]);
    (window as unknown as { bsm: unknown }).bsm = {
      searchYouTube,
      resolveYouTube: vi.fn(),
      pickAudioFile: vi.fn(),
      pickCoverImage: vi.fn(),
      enqueueGeneration,
    };

    const onClearRegenerate = vi.fn();
    const onGoToQueue = vi.fn();

    render(
      <Wizard
        regenerateTarget={null}
        onClearRegenerate={onClearRegenerate}
        onGoToQueue={onGoToQueue}
      />,
    );

    expect(screen.queryByText("Done")).not.toBeInTheDocument();

    fireEvent.change(screen.getByPlaceholderText(/search|link/i), {
      target: { value: "ghost" },
    });
    fireEvent.submit(screen.getByRole("search"));
    fireEvent.click(await screen.findByText("Camellia - GHOST"));

    const addBtn = await screen.findByRole("button", { name: /^generate$/i });
    fireEvent.click(addBtn);

    await waitFor(() => expect(enqueueGeneration).toHaveBeenCalledTimes(1));
    const payload = (enqueueGeneration.mock.calls as unknown[][])[0][0] as {
      sourceType: string;
      sourcePathOrUrl: string;
      title: string;
      artist: string;
      thumbnailUrl: string | null;
      config: { mode: string; seed: number };
    };
    expect(payload.sourceType).toBe("youtube");
    expect(payload.sourcePathOrUrl).toBe("https://youtu.be/1");
    expect(payload.title).toBe("GHOST");
    expect(payload.artist).toBe("Camellia");
    expect(payload.thumbnailUrl).toBe("https://i.ytimg.com/vi/1/hqdefault.jpg");
    expect(payload.config.mode).toBe("pack");
    expect(payload.config.seed).toBeGreaterThan(0);
    expect(onClearRegenerate).toHaveBeenCalled();

    await waitFor(() =>
      expect(screen.queryByRole("button", { name: /^generate$/i })).not.toBeInTheDocument(),
    );
    expect(onGoToQueue).toHaveBeenCalledTimes(1);
  });

  it("keeps the song and shows localized error when enqueueGeneration fails", async () => {
    const enqueueGeneration = vi.fn(async () => {
      throw new Error("BSM_CODE:not_found");
    });
    (window as unknown as { bsm: unknown }).bsm = {
      searchYouTube: vi.fn(),
      resolveYouTube: vi.fn(),
      pickAudioFile: vi.fn(async () => "C:\\Music\\track.mp3"),
      pickCoverImage: vi.fn(),
      enqueueGeneration,
    };

    render(
      <Wizard
        regenerateTarget={null}
        onClearRegenerate={vi.fn()}
        onGoToQueue={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /drop an audio file/i }));
    fireEvent.click(await screen.findByRole("button", { name: /^generate$/i }));

    expect(await screen.findByText(ERRORS_EN.not_found)).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /^generate$/i }),
    ).toBeInTheDocument();
  });

  it("takes a song dropped on the window", async () => {
    const getDroppedFilePath = vi.fn((file: File) => `C:\\Music\\${file.name}`);
    (window as unknown as { bsm: unknown }).bsm = { getDroppedFilePath };
    render(<Wizard regenerateTarget={null} onClearRegenerate={vi.fn()} onGoToQueue={vi.fn()} />);

    const target = screen.getByRole("button", { name: /drop an audio file/i });
    fireEvent.drop(target, { dataTransfer: { files: [new File([""], "notes.txt")] } });
    expect(screen.queryByRole("button", { name: /^generate$/i })).not.toBeInTheDocument();
    fireEvent.drop(target, { dataTransfer: { files: [new File([""], "my song.mp3")] } });
    expect(await screen.findByRole("button", { name: /^generate$/i })).toBeEnabled();
    expect(screen.getByDisplayValue("my song")).toBeInTheDocument();
  });

  it("opens the regenerate target and enqueues with regenerateId", async () => {
    const entry = makeLibraryEntry();
    const enqueueGeneration = vi.fn(async () => makeQueuedItem(entry.title));
    (window as unknown as { bsm: unknown }).bsm = {
      searchYouTube: vi.fn(),
      resolveYouTube: vi.fn(),
      pickAudioFile: vi.fn(),
      pickCoverImage: vi.fn(),
      enqueueGeneration,
    };
    const onClearRegenerate = vi.fn();

    render(
      <Wizard
        regenerateTarget={entry}
        onClearRegenerate={onClearRegenerate}
        onGoToQueue={vi.fn()}
      />,
    );

    expect(await screen.findByDisplayValue("98765")).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: /queue regeneration/i }),
    );

    await waitFor(() => expect(enqueueGeneration).toHaveBeenCalledTimes(1));
    expect(enqueueGeneration).toHaveBeenCalledWith(
      expect.objectContaining({
        sourceType: "cached",
        sourcePathOrUrl: entry.audioCachePath,
        title: entry.title,
        artist: entry.artist,
        coverPath: entry.coverCachePath,
        regenerateId: entry.id,
      }),
    );
    expect(onClearRegenerate).toHaveBeenCalled();
  });

  it("forgets the map being regenerated when another song is picked", async () => {
    const entry = makeLibraryEntry();
    (window as unknown as { bsm: unknown }).bsm = { getDroppedFilePath: () => "C:\\new.mp3" };
    const onClearRegenerate = vi.fn();
    render(
      <Wizard
        regenerateTarget={entry}
        onClearRegenerate={onClearRegenerate}
        onGoToQueue={vi.fn()}
      />,
    );
    expect(await screen.findByDisplayValue("98765")).toBeInTheDocument();
    fireEvent.drop(screen.getByRole("search"), {
      dataTransfer: { files: [new File([""], "new.mp3")] },
    });
    expect(onClearRegenerate).toHaveBeenCalled();
    expect(screen.queryByDisplayValue("98765")).not.toBeInTheDocument();
  });

  it("offers the latest map and the recent ones until a song is picked", () => {
    const entry = makeLibraryEntry();
    const older = { ...entry, id: "older", title: "Older Map" };
    const onOpenMap = vi.fn();
    render(
      <Wizard
        regenerateTarget={null}
        library={[entry, older]}
        onOpenMap={onOpenMap}
        onClearRegenerate={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Open map" }));
    expect(onOpenMap).toHaveBeenLastCalledWith(entry);
    fireEvent.click(screen.getByRole("button", { name: /older map/i }));
    expect(onOpenMap).toHaveBeenLastCalledWith(older);
  });
});
