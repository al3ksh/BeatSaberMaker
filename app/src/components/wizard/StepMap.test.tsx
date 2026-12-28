import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ENVIRONMENT_LABELS_EN } from "../../i18n/en";
import { PACK_DEFAULT_CONFIG, StepMap } from "./StepMap";
import type { SongDraft } from "./StepSong";

const SONG: SongDraft = {
  sourceType: "youtube",
  sourcePathOrUrl: "https://youtu.be/1",
  title: "GHOST",
  artist: "Camellia",
  coverPath: null,
  thumbnailUrl: null,
};
const PROPS = { song: SONG, onSongChange: () => {} };

describe("StepMap", () => {
  it("holds seed and rule-based lights under Advanced and shows the saved seed", () => {
    const onChange = vi.fn();
    const onGenerate = vi.fn();
    render(
      <StepMap
        config={{ ...PACK_DEFAULT_CONFIG, mode: "custom", seed: 12345 }}
        isRegenerate
        onChange={onChange}
        {...PROPS}
        onGenerate={onGenerate}
      />,
    );
    expect(screen.getByDisplayValue("12345")).toBeInTheDocument();
    expect(screen.getByText(/recycle bin/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /advanced/i }));
    fireEvent.click(screen.getByLabelText(/rule-based lights/i));
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ lightsRules: true }));

    fireEvent.click(screen.getByRole("button", { name: /queue regeneration/i }));
    expect(onGenerate).toHaveBeenCalled();
  });

  it("defaults environment and colors to auto, listed first", () => {
    expect(PACK_DEFAULT_CONFIG.environment).toBe("auto");
    expect(PACK_DEFAULT_CONFIG.colors).toBe("auto");
    expect(Object.keys(ENVIRONMENT_LABELS_EN)[0]).toBe("auto");
  });

  it("offers engine palettes with swatches and reports the chosen one", () => {
    const onChange = vi.fn();
    render(
      <StepMap
        config={{ ...PACK_DEFAULT_CONFIG, mode: "custom" }}
        isRegenerate={false}
        palettes={[{ id: "mono", label: "White and black", left: "#ffffff", right: "#101010" }]}
        onChange={onChange}
        {...PROPS}
        onGenerate={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole("combobox", { name: "Colors" }));
    expect(screen.getAllByRole("option")).toHaveLength(3);
    expect(screen.getAllByTestId("swatch")).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: "White and black" }));
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ colors: "mono" }));
  });

  it("offers only Auto and Game default without engine palettes or saved colors", () => {
    const { colors: _colors, ...saved } = PACK_DEFAULT_CONFIG;
    render(
      <StepMap
        config={{ ...saved, mode: "custom" }}
        isRegenerate={false}
        onChange={vi.fn()}
        {...PROPS}
        onGenerate={vi.fn()}
      />,
    );
    const select = screen.getByRole("combobox", { name: "Colors" });
    expect(select).toHaveTextContent("ColorsAuto");
    fireEvent.click(select);
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual([
      "Auto, varies by song",
      "Game default (red / blue)",
    ]);
  });

  it("offers the engine's environments, naming unknown ones after their key", () => {
    render(
      <StepMap
        config={PACK_DEFAULT_CONFIG}
        environments={["NiceEnvironment", "PyroEnvironment", "FutureEnvironment"]}
        isRegenerate={false}
        onChange={vi.fn()}
        {...PROPS}
        onGenerate={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole("combobox", { name: "Background" }));
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual([
      "Auto, varies by song",
      "Nice",
      "Fall Out Boy",
      "Future",
    ]);
  });

  it("ticks Hard, Expert and Expert+ at first and keeps at least one level", () => {
    const onChange = vi.fn();
    const { rerender } = render(
      <StepMap
        config={PACK_DEFAULT_CONFIG}
        isRegenerate={false}
        onChange={onChange}
        {...PROPS}
        onGenerate={vi.fn()}
      />,
    );
    const pressed = screen
      .getAllByRole("button", { pressed: true })
      .filter((b) => b.classList.contains("tile"))
      .map((b) => b.querySelector("b")?.textContent);
    expect(pressed).toEqual(["Hard", "Expert", "Expert+"]);

    rerender(
      <StepMap
        config={{ ...PACK_DEFAULT_CONFIG, levels: ["Hard"] }}
        isRegenerate={false}
        onChange={onChange}
        {...PROPS}
        onGenerate={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /^hard/i }));
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByText("Keep at least one level")).toBeInTheDocument();
  });

  it("lets the title, the artist and the cover be changed", async () => {
    const pickCoverImage = vi.fn(async () => ({
      path: "C:\\covers\\ghost.png",
      dataUrl: "data:image/png;base64,abc",
    }));
    (window as unknown as { bsm: unknown }).bsm = { pickCoverImage };
    const onSongChange = vi.fn();
    render(
      <StepMap
        config={PACK_DEFAULT_CONFIG}
        song={SONG}
        isRegenerate={false}
        onChange={vi.fn()}
        onSongChange={onSongChange}
        onGenerate={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText("Title"), { target: { value: "GHOST\nVIP" } });
    expect(onSongChange).toHaveBeenLastCalledWith({ ...SONG, title: "GHOST VIP" });
    fireEvent.change(screen.getByLabelText("Artist"), { target: { value: "Someone" } });
    expect(onSongChange).toHaveBeenLastCalledWith({ ...SONG, artist: "Someone" });
    fireEvent.click(screen.getByRole("button", { name: /map cover/i }));
    await waitFor(() =>
      expect(onSongChange).toHaveBeenLastCalledWith({
        ...SONG,
        coverPath: "C:\\covers\\ghost.png",
        thumbnailUrl: "data:image/png;base64,abc",
      }),
    );
  });

  it("turns walls and lights up with each click and starts over after the most", () => {
    const onChange = vi.fn();
    const at = (ornaments: number | null, lights: number) => (
      <StepMap
        config={{ ...PACK_DEFAULT_CONFIG, ornaments, lights }}
        isRegenerate={false}
        onChange={onChange}
        {...PROPS}
        onGenerate={vi.fn()}
      />
    );
    const { rerender } = render(at(null, 3));
    const click = (name: RegExp) => fireEvent.click(screen.getByRole("button", { name }));
    click(/walls and arcs: auto/i);
    expect(onChange).toHaveBeenLastCalledWith(expect.objectContaining({ ornaments: 0 }));
    click(/lights: 3/i);
    expect(onChange).toHaveBeenLastCalledWith(expect.objectContaining({ lights: 0 }));
    rerender(at(3, 0));
    click(/walls and arcs: 3/i);
    expect(onChange).toHaveBeenLastCalledWith(expect.objectContaining({ ornaments: null }));
    click(/lights: 0/i);
    expect(onChange).toHaveBeenLastCalledWith(expect.objectContaining({ lights: 1 }));
  });

  it("says how many levels are made and what is in front of them", () => {
    render(
      <StepMap
        config={PACK_DEFAULT_CONFIG}
        isRegenerate={false}
        queued={2}
        onChange={vi.fn()}
        {...PROPS}
        onGenerate={vi.fn()}
      />,
    );
    expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled();
    expect(screen.getByText("3 levels, starts after 2 in the queue")).toBeInTheDocument();
  });
});

describe("StepMap wall art", () => {
  const view = (wallArt?: boolean, onChange = vi.fn()) => (
    <StepMap
      config={{ ...PACK_DEFAULT_CONFIG, wallArt }}
      isRegenerate={false}
      onChange={onChange}
      {...PROPS}
      onGenerate={vi.fn()}
    />
  );

  it("is off by default, and says which mod it needs once it is on", () => {
    const onChange = vi.fn();
    const { rerender } = render(view(undefined, onChange));
    const box = screen.getByRole("switch", { name: "Wall art" });
    expect(box).not.toBeChecked();
    expect(screen.queryByText(/noodle extensions mod/i)).toBeNull();
    fireEvent.click(box);
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ wallArt: true }));
    rerender(view(true, onChange));
    expect(screen.getByText(/noodle extensions mod/i)).toBeVisible();
    fireEvent.click(screen.getByRole("switch", { name: "Wall art" }));
    expect(onChange).toHaveBeenLastCalledWith(expect.objectContaining({ wallArt: false }));
  });
});
