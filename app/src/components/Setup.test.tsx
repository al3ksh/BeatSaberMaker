import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { EN } from "../i18n/en";
import type { EnginePackProgress, StartupState } from "../types";

const T = EN.setup;
const FOLDER = "C:\\Games\\Beat Saber\\Beat Saber_Data\\CustomLevels";

const engineInfo = {
  version: "5",
  cuda_available: true,
  gpu_name: "RTX",
  active_device: "cuda",
  detected_custom_levels: null,
  has_layer_models: true,
  missing_layer_models: [],
  environments: [],
  styles: [],
};

let state: StartupState;
let progress: (ev: EnginePackProgress) => void;
let finish: { ok: () => void; fail: (err: Error) => void };
const bsm = {
  getStartupState: vi.fn(async () => state),
  installEnginePack: vi.fn(
    () => new Promise<void>((ok, fail) => (finish = { ok, fail })),
  ),
  onEnginePackProgress: (cb: typeof progress) => {
    progress = cb;
    return () => {};
  },
  listLibrary: async () => [],
  getQueue: async () => [],
  onQueueChanged: () => () => {},
  onQueueProgress: () => () => {},
  pickFolder: vi.fn(async (): Promise<string | null> => "C:\\Games\\Beat Saber"),
  validateCustomLevels: vi.fn(async (): Promise<{ valid: boolean; resolvedPath: string | null }> => ({
    valid: true,
    resolvedPath: FOLDER,
  })),
  saveSettings: vi.fn(async (partial: object) => ({ ...state.settings, ...partial })),
  pickAudioFile: vi.fn(async () => "C:\\music\\My song.mp3"),
};

function startup(over: { needsEnginePack?: boolean; customLevels?: string; engine?: string | null }): StartupState {
  return {
    needsEnginePack: over.needsEnginePack ?? false,
    engineVersion: "5",
    appVersion: "0.2.0",
    settings: {
      customLevels: over.customLevels ?? "",
      device: "auto",
      exportDir: "D:\\Dl",
      engineVersionInstalled: over.engine ?? null,
    },
    info: over.needsEnginePack ? null : (engineInfo as unknown as StartupState["info"]),
  };
}

const loading = (pct: number): EnginePackProgress => ({
  stage: "downloading",
  pct,
  bytesDownloaded: pct * 5e7,
  totalBytes: 5e9,
  partIndex: 1,
  partCount: 3,
});

describe("Setup inside New Map", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    (window as unknown as { bsm: unknown }).bsm = bsm;
  });

  it("opens on New Map, gets the engine there, then asks for the folder", async () => {
    state = startup({ needsEnginePack: true });
    render(<App />);
    expect(await screen.findByRole("heading", { name: T.engineTitle })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: EN.wizard.song.heading })).toBeInTheDocument();
    expect(screen.getByPlaceholderText(T.searchLater)).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: T.download }));
    act(() => progress(loading(42)));
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "42");
    expect(screen.getByText("2.1 of 5.0 GB")).toBeInTheDocument();
    expect(bsm.installEnginePack).toHaveBeenCalledTimes(1);

    // The download stays in sight on the other pages.
    fireEvent.click(screen.getByRole("button", { name: /My Maps/ }));
    expect(screen.getByTestId("setup-strip")).toHaveTextContent("42%");
    fireEvent.click(screen.getByRole("button", { name: /New Map/ }));

    state = startup({ engine: "5" });
    await act(async () => finish.ok());
    expect(await screen.findByRole("heading", { name: T.folderTitle })).toBeInTheDocument();
    expect(screen.getByPlaceholderText(EN.wizard.song.searchPlaceholder)).toBeEnabled();

    bsm.validateCustomLevels.mockResolvedValueOnce({ valid: false, resolvedPath: null });
    fireEvent.click(screen.getByRole("button", { name: T.folderPick }));
    expect(await screen.findByText(T.folderInvalid)).toBeInTheDocument();
    expect(bsm.saveSettings).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: T.folderPick }));
    await waitFor(() => expect(bsm.saveSettings).toHaveBeenCalledWith({ customLevels: FOLDER }));
    expect(await screen.findByText(EN.wizard.song.first)).toBeInTheDocument();
  });

  it("offers an update when an older engine is here, and to go on after a failure", async () => {
    state = startup({ needsEnginePack: true, customLevels: FOLDER, engine: "4" });
    render(<App />);
    expect(await screen.findByRole("heading", { name: T.engineUpdate })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: T.update }));
    await act(async () => finish.fail(new Error("write ENOSPC")));
    expect(screen.getByRole("alert")).toHaveTextContent(T.errorSpace);
    fireEvent.click(screen.getByRole("button", { name: T.retry }));
    await act(async () => finish.fail(new Error("fetch failed")));
    expect(screen.getByRole("alert")).toHaveTextContent(T.errorDownload);

    state = startup({ customLevels: FOLDER, engine: "5" });
    fireEvent.click(screen.getByRole("button", { name: T.retry }));
    await act(async () => finish.ok());
    expect(await screen.findByText(EN.wizard.song.first)).toBeInTheDocument();
  });

  it("lets a song be set up while the engine is missing", async () => {
    state = startup({ needsEnginePack: true, customLevels: FOLDER });
    render(<App />);
    await screen.findByRole("heading", { name: T.engineTitle });
    fireEvent.click(screen.getByRole("button", { name: /Drop an audio file/ }));
    expect(await screen.findByText(new RegExp(T.startsWhenReady))).toBeInTheDocument();
    expect(screen.getByTestId("setup-strip")).toHaveTextContent(T.engineNeeded);
  });

  it("joins a download that already runs", async () => {
    state = startup({ needsEnginePack: true, customLevels: FOLDER });
    render(<App />);
    await screen.findByRole("heading", { name: T.engineTitle });
    act(() => progress(loading(10)));
    act(() => progress(loading(11)));
    expect(bsm.installEnginePack).toHaveBeenCalledTimes(1);
    expect(screen.getByText("11%")).toBeInTheDocument();
  });
});
