import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { LibraryEntry } from "../types";
import { LibraryView, type LibraryViewProps } from "./LibraryView";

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

function renderWall(entries: LibraryEntry[], props: Partial<LibraryViewProps> = {}) {
  const onOpen = vi.fn();
  render(<LibraryView entries={entries} covers={{}} loaded onOpen={onOpen} {...props} />);
  return onOpen;
}

const titles = () =>
  within(screen.getByTestId("library-list"))
    .getAllByRole("button")
    .map((card) => card.querySelector("b")?.textContent);

describe("LibraryView", () => {
  it("opens the clicked map and marks new ones", () => {
    const [ghost, other] = [makeEntry("e1", "GHOST"), makeEntry("e2", "Other")];
    const onOpen = renderWall([ghost, other], { fresh: new Set(["e2"]) });
    expect(screen.getAllByText("New")).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: /ghost/i }));
    expect(onOpen).toHaveBeenCalledWith(ghost);
  });

  it("filters by title, artist and level, and sorts", () => {
    renderWall([
      { ...makeEntry("e1", "Beta"), bpm: 100 },
      { ...makeEntry("e2", "Alpha", "SpecialArtist"), bpm: 90 },
      { ...makeEntry("e3", "Gamma"), bpm: 200 },
    ]);
    expect(titles()).toEqual(["Beta", "Alpha", "Gamma"]);
    fireEvent.click(screen.getByRole("button", { name: "Title" }));
    expect(titles()).toEqual(["Alpha", "Beta", "Gamma"]);
    fireEvent.click(screen.getByRole("button", { name: "Fastest" }));
    expect(titles()).toEqual(["Gamma", "Beta", "Alpha"]);

    const filter = screen.getByPlaceholderText("Filter");
    fireEvent.change(filter, { target: { value: "specialartist" } });
    expect(titles()).toEqual(["Alpha"]);
    fireEvent.change(filter, { target: { value: "nothing like it" } });
    expect(screen.getByText(/no maps match/i)).toBeInTheDocument();
  });

  it("leads to New Map when there are no maps, but not while they are being read", () => {
    const onGoToCreate = vi.fn();
    const { rerender } = render(
      <LibraryView entries={[]} covers={{}} loaded={false} onOpen={vi.fn()} onGoToCreate={onGoToCreate} />,
    );
    expect(screen.queryByText(/haven't generated any maps/i)).not.toBeInTheDocument();
    rerender(
      <LibraryView entries={[]} covers={{}} loaded onOpen={vi.fn()} onGoToCreate={onGoToCreate} />,
    );
    fireEvent.click(screen.getByRole("button", { name: /create first map/i }));
    expect(onGoToCreate).toHaveBeenCalled();
  });
});
