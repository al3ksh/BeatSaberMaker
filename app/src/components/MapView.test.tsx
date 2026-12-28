import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { LibraryEntry } from "../types";
import { MapView } from "./MapView";

const ENTRY: LibraryEntry = {
  id: "e1",
  title: "GHOST",
  artist: "Camellia",
  folder: "C:\\CL\\BSM - GHOST",
  createdAt: "2026-11-16T12:00:00Z",
  bpm: 180,
  levels: [
    { rank: "Hard", nps: 4.0, nNotes: 400, nArcs: 10, nChains: 4, nWalls: 7, nBombs: 1 },
    { rank: "Expert", nps: 5.0, nNotes: 500, nArcs: 11, nChains: 4 },
  ],
  nWalls: 12,
  nBombs: 3,
  nLights: 80,
  environment: "DefaultEnvironment",
  audioCachePath: "C:\\media\\audio.ogg",
  coverCachePath: null,
  config: {
    mode: "pack",
    levels: ["Hard", "Expert"],
    nps: null,
    styles: [],
    ornaments: null,
    lights: 2,
    environment: "DefaultEnvironment",
    seed: 777,
    lightsRules: false,
  },
};

function open() {
  const calls = {
    onBack: vi.fn(),
    onPreview: vi.fn(),
    onRegenerate: vi.fn(),
    onDelete: vi.fn(),
  };
  render(<MapView entry={ENTRY} {...calls} />);
  return calls;
}
const button = (name: RegExp) => screen.getByRole("button", { name });

describe("MapView", () => {
  it("previews, regenerates, exports and asks before deleting", async () => {
    const exportMapZip = vi.fn(async () => "C:\\Exp\\GHOST.zip");
    (window as unknown as { bsm: unknown }).bsm = { exportMapZip };
    const calls = open();
    fireEvent.click(button(/^preview$/i));
    expect(calls.onPreview).toHaveBeenCalledWith(ENTRY.folder);
    fireEvent.click(button(/regenerate/i));
    expect(calls.onRegenerate).toHaveBeenLastCalledWith(ENTRY);
    fireEvent.click(button(/export zip/i));
    await waitFor(() => expect(exportMapZip).toHaveBeenCalledWith(ENTRY.folder, "GHOST"));
    expect(await screen.findByText(/zip archive saved/i)).toBeInTheDocument();

    fireEvent.click(button(/^delete$/i));
    expect(calls.onDelete).not.toHaveBeenCalled();
    fireEvent.click(button(/confirm delete/i));
    expect(calls.onDelete).toHaveBeenCalledWith(ENTRY);
    fireEvent.click(button(/all maps/i));
    expect(calls.onBack).toHaveBeenCalled();
  });

  it("does not ask with Shift", () => {
    const calls = open();
    fireEvent.click(button(/regenerate/i), { shiftKey: true });
    expect(calls.onRegenerate).toHaveBeenCalledWith(ENTRY, true);
    fireEvent.click(button(/^delete$/i), { shiftKey: true });
    expect(calls.onDelete).toHaveBeenCalledWith(ENTRY);
  });

  it("counts what the chosen level has, or the whole map when an old one did not say", async () => {
    open();
    const count = (name: string) => screen.getByText(name).parentElement?.querySelector("b");
    await waitFor(() => expect(count("notes")).toHaveTextContent("500"));
    expect(count("walls")).toHaveTextContent("12");
    fireEvent.click(button(/^hard/i));
    await waitFor(() => expect(count("notes")).toHaveTextContent("400"));
    expect(count("walls")).toHaveTextContent("7");
    expect(count("bombs")).toHaveTextContent("1");
  });
});
