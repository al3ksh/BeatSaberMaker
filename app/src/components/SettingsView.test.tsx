import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Games } from "../types";
import { SettingsView } from "./SettingsView";

describe("SettingsView", () => {
  it("shows CPU note when CUDA unavailable and wires save, updates, and logs", async () => {
    const saveSettings = vi.fn(async (p: { device?: "auto" | "cuda" | "cpu" }) => ({
      customLevels: "C:\\CL",
      device: p.device ?? "auto",
      exportDir: "C:\\Exp",
      engineVersionInstalled: "1",
    }));
    const openLogs = vi.fn(async () => {});
    const checkForUpdates = vi.fn(async () => {});
    (window as unknown as { bsm: unknown }).bsm = {
      saveSettings,
      openLogs,
      checkForUpdates,
      pickFolder: vi.fn(async () => null),
      validateCustomLevels: vi.fn(),
      getInfo: vi.fn(),
      installUpdate: vi.fn(),
    };
    render(
      <SettingsView
        settings={{
          customLevels: "C:\\CL",
          device: "auto",
          exportDir: "C:\\Exp",
          engineVersionInstalled: "1",
        }}
        info={{
          version: "0.1.0",
          cuda_available: false,
          gpu_name: null,
          active_device: "cpu",
          detected_custom_levels: null,
          has_layer_models: true,
          missing_layer_models: [],
          environments: [],
          styles: [],
        }}
        appVersion="0.1.0"
        updateStatus={{ state: "idle" }}
        onSettingsSaved={() => {}}
      />,
    );
    expect(screen.getByText(/no nvidia gpu|slower/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /open logs/i }));
    expect(openLogs).toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: /check for updates/i }));
    expect(checkForUpdates).toHaveBeenCalled();
    fireEvent.click(screen.getByRole("combobox", { name: "Generate on" }));
    fireEvent.click(screen.getByRole("button", { name: "CPU" }));
    await waitFor(() => expect(saveSettings).toHaveBeenCalledWith({ device: "cpu" }));
  });
});

describe("SettingsView game version", () => {
  const game = {
    customLevels: "C:\\CL",
    name: "1.37.1 (Steam)",
    version: "1.37.1",
    environments: null,
    noodle: false,
    lastPlayed: null,
  };
  const other = { ...game, customLevels: "C:\\Other", name: "1.40.8", version: "1.40.8" };
  const settings = {
    customLevels: "C:\\CL",
    device: "auto" as const,
    exportDir: "C:\\Exp",
    engineVersionInstalled: "1",
  };
  const view = (games?: Games) => (
    <SettingsView
      settings={settings}
      info={null}
      appVersion="0.1.0"
      updateStatus={{ state: "idle" }}
      games={games}
      onSettingsSaved={() => {}}
    />
  );

  it("chooses between the copies of the game", async () => {
    const saveSettings = vi.fn(async () => settings);
    (window as unknown as { bsm: unknown }).bsm = { saveSettings };
    render(view({ current: game, games: [game, other] }));
    expect(screen.getByText("No Noodle Extensions, so no wall art")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("combobox", { name: "Game version" }));
    fireEvent.click(screen.getByRole("button", { name: "1.40.8" }));
    await waitFor(() => expect(saveSettings).toHaveBeenCalledWith({ customLevels: "C:\\Other" }));
  });

  it("only names the one there is, or nothing", () => {
    const { rerender } = render(view({ current: { ...game, noodle: true }, games: [game] }));
    expect(screen.getByText("Wall art mod installed")).toBeInTheDocument();
    expect(screen.getByText("1.37.1")).toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Game version" })).toBeNull();
    rerender(view());
    expect(screen.queryByText(/noodle|wall art mod/i)).toBeNull();
  });
});
