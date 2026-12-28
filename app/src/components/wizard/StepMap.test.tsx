import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ENVIRONMENT_LABELS_EN } from "../../i18n/en";
import { PACK_DEFAULT_CONFIG, StepMap } from "./StepMap";

describe("StepMap", () => {
  it("holds seed and rule-based lights under Advanced and shows the saved seed", () => {
    const onChange = vi.fn();
    const onGenerate = vi.fn();
    render(
      <StepMap
        config={{ ...PACK_DEFAULT_CONFIG, mode: "custom", seed: 12345 }}
        isRegenerate
        onChange={onChange}
        onBack={() => {}}
        onGenerate={onGenerate}
      />,
    );
    expect(screen.getByDisplayValue("12345")).toBeInTheDocument();
    expect(screen.getByText(/recycle bin/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /advanced/i }));
    fireEvent.click(screen.getByLabelText(/rule-based lights/i));
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ lightsRules: true }));

    fireEvent.click(screen.getByRole("button", { name: /add to queue|queue regeneration/i }));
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
        onBack={vi.fn()}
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
        onBack={vi.fn()}
        onGenerate={vi.fn()}
      />,
    );
    const select = screen.getByRole("combobox", { name: "Colors" });
    expect(select).toHaveTextContent("Auto, varies by song");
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
        onBack={vi.fn()}
        onGenerate={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole("combobox", { name: "Environment" }));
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
        onBack={vi.fn()}
        onGenerate={vi.fn()}
      />,
    );
    const pressed = screen
      .getAllByRole("button", { pressed: true })
      .filter((b) => b.classList.contains("lv"))
      .map((b) => b.querySelector(".t")?.textContent);
    expect(pressed).toEqual(["Hard", "Expert", "Expert+"]);

    rerender(
      <StepMap
        config={{ ...PACK_DEFAULT_CONFIG, levels: ["Hard"] }}
        isRegenerate={false}
        onChange={onChange}
        onBack={vi.fn()}
        onGenerate={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /^hard/i }));
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByText("Keep at least one level")).toBeInTheDocument();
  });

  it("shows Add to Queue when not regenerating", () => {
    render(
      <StepMap
        config={PACK_DEFAULT_CONFIG}
        isRegenerate={false}
        onChange={vi.fn()}
        onBack={vi.fn()}
        onGenerate={vi.fn()}
      />,
    );
    expect(screen.getByRole("button", { name: /add to queue/i })).toBeInTheDocument();
  });
});
