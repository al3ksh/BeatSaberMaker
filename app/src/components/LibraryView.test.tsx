import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { LibraryEntry } from "../types";
import { LibraryView } from "./LibraryView";

function makeEntry(id: string, title: string, artist = "Camellia"): LibraryEntry {
  return {
    id,
    title,
    artist,
    folder: `C:\\CL\\BSM - ${title}`,
    createdAt: "2026-11-16T12:00:00Z",
    bpm: 180,
    levels: [{ rank: "Hard", nps: 4.0, nNotes: 400, nArcs: 10, nChains: 4 }],
    nWalls: 12,
    nBombs: 3,
    nLights: 80,
    environment: "DefaultEnvironment",
    audioCachePath: "C:\\media\\audio.ogg",
    coverCachePath: null,
    config: {
      mode: "pack",
      levels: ["Hard", "Expert", "ExpertPlus"],
      nps: null,
      styles: [],
      ornaments: null,
      lights: 2,
      environment: "DefaultEnvironment",
      seed: 777,
      lightsRules: false,
    },
  };
}

describe("LibraryView", () => {
  it("lists cards and confirms before deleting", async () => {
    const entry = makeEntry("e1", "GHOST");
    const deleteLibraryEntry = vi.fn(async () => []);
    const exportMapZip = vi.fn(async () => "C:\\Exp\\GHOST.zip");
    (window as unknown as { bsm: unknown }).bsm = {
      listLibrary: vi.fn(async () => [entry]),
      deleteLibraryEntry,
      exportMapZip,
      readCoverDataUrl: vi.fn(async () => null),
    };
    const onRegenerate = vi.fn();
    const onPreview = vi.fn();
    render(<LibraryView onRegenerate={onRegenerate} onPreview={onPreview} />);
    expect(await screen.findAllByText("GHOST")).toHaveLength(2); // row and panel

    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    expect(onPreview).toHaveBeenCalledWith(entry.folder);

    fireEvent.click(screen.getByRole("button", { name: /regenerate/i }));
    expect(onRegenerate).toHaveBeenCalledWith(entry);

    fireEvent.click(screen.getByRole("button", { name: /export zip/i }));
    await waitFor(() => expect(exportMapZip).toHaveBeenCalledWith(entry.folder, entry.title));

    fireEvent.click(screen.getByRole("button", { name: /delete/i }));
    expect(deleteLibraryEntry).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: /confirm/i }));
    await waitFor(() => expect(deleteLibraryEntry).toHaveBeenCalledWith("e1"));
  });

  it("bypasses confirmations on Shift+Click for Delete and Regenerate", async () => {
    const entry = makeEntry("e1", "GHOST");
    const deleteLibraryEntry = vi.fn(async () => []);
    (window as unknown as { bsm: unknown }).bsm = {
      listLibrary: vi.fn(async () => [entry]),
      deleteLibraryEntry,
      exportMapZip: vi.fn(),
      readCoverDataUrl: vi.fn(async () => null),
    };
    const onRegenerate = vi.fn();
    render(<LibraryView onRegenerate={onRegenerate} />);
    expect(await screen.findAllByText("GHOST")).toHaveLength(2);

    fireEvent.click(screen.getByRole("button", { name: /regenerate/i }), { shiftKey: true });
    expect(onRegenerate).toHaveBeenCalledWith(entry, true);

    fireEvent.click(screen.getByRole("button", { name: /delete/i }), { shiftKey: true });
    await waitFor(() => expect(deleteLibraryEntry).toHaveBeenCalledWith("e1"));
  });

  it("filters by search query and paginates large libraries", async () => {
    const entries = Array.from({ length: 8 }, (_, idx) =>
      makeEntry(`e${idx + 1}`, `Track ${idx + 1}`, idx === 7 ? "SpecialArtist" : "Artist"),
    );
    (window as unknown as { bsm: unknown }).bsm = {
      listLibrary: vi.fn(async () => entries),
      deleteLibraryEntry: vi.fn(async () => entries),
      exportMapZip: vi.fn(),
      readCoverDataUrl: vi.fn(async () => null),
    };
    render(<LibraryView onRegenerate={vi.fn()} />);

    const list = () => within(screen.getByTestId("library-list"));
    await screen.findByTestId("library-list");
    expect(list().getByText("Track 1")).toBeInTheDocument();
    expect(screen.queryByText("Track 7")).not.toBeInTheDocument();
    expect(screen.getByText(/Page 1 of 2/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /next/i }));
    expect(list().getByText("Track 7")).toBeInTheDocument();
    expect(screen.queryByText("Track 1")).not.toBeInTheDocument();

    fireEvent.change(screen.getByPlaceholderText("Filter"), {
      target: { value: "SpecialArtist" },
    });
    expect(list().getByText("Track 8")).toBeInTheDocument();
    expect(screen.queryByText("Track 7")).not.toBeInTheDocument();
  });

  it("updates displayed entries when initialEntries prop updates from live library changes", async () => {
    const e1 = makeEntry("e1", "First Map");
    const e2 = makeEntry("e2", "Queued Map");
    (window as unknown as { bsm: unknown }).bsm = {
      listLibrary: vi.fn(async () => [e1]),
      deleteLibraryEntry: vi.fn(async () => []),
      exportMapZip: vi.fn(),
      readCoverDataUrl: vi.fn(async () => null),
    };

    const { rerender } = render(
      <LibraryView
        initialEntries={[e1]}
        initialLoaded
        onRegenerate={vi.fn()}
      />,
    );

    expect(screen.getAllByText("First Map")).toHaveLength(2);
    expect(screen.queryByText("Queued Map")).not.toBeInTheDocument();

    rerender(
      <LibraryView
        initialEntries={[e1, e2]}
        initialLoaded
        onRegenerate={vi.fn()}
      />,
    );

    expect(await screen.findByText("Queued Map")).toBeInTheDocument();
  });

  it("retains loaded covers when parent echoes back onEntriesChanged", async () => {
    const e1: LibraryEntry = {
      ...makeEntry("e1", "First Map"),
      coverCachePath: "C:\\media\\e1\\cover.png",
    };
    let resolveCover!: (url: string | null) => void;
    const coverPromise = new Promise<string | null>((resolve) => {
      resolveCover = resolve;
    });
    const onCoversChanged = vi.fn();
    const readCoverDataUrl = vi.fn(() => coverPromise);

    (window as unknown as { bsm: unknown }).bsm = {
      listLibrary: vi.fn(async () => [e1]),
      deleteLibraryEntry: vi.fn(async () => []),
      exportMapZip: vi.fn(),
      readCoverDataUrl,
    };

    const { rerender } = render(
      <LibraryView
        initialEntries={[]}
        initialCovers={{}}
        initialLoaded={false}
        onEntriesChanged={(next) => {
          rerender(
            <LibraryView
              initialEntries={next}
              initialCovers={{}}
              initialLoaded={true}
              onEntriesChanged={vi.fn()}
              onCoversChanged={onCoversChanged}
              onRegenerate={vi.fn()}
            />,
          );
        }}
        onCoversChanged={onCoversChanged}
        onRegenerate={vi.fn()}
      />,
    );

    await waitFor(() => expect(readCoverDataUrl).toHaveBeenCalledWith(e1.coverCachePath));

    resolveCover("data:image/png;base64,cover1");

    await waitFor(() =>
      expect(onCoversChanged).toHaveBeenCalledWith({
        e1: "data:image/png;base64,cover1",
      }),
    );
  });
});
