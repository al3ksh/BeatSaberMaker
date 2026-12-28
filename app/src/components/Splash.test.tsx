import { act, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Splash } from "./Splash";

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  delete (Element.prototype as { animate?: unknown }).animate;
});

describe("Splash", () => {
  it("stays until the app is ready, then goes at once where nothing may move", () => {
    const { rerender } = render(<Splash />);
    expect(screen.getByRole("status")).toBeInTheDocument();
    rerender(<Splash ready />);
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("is cut open, does not block the app meanwhile, and is gone afterwards", () => {
    vi.useFakeTimers();
    vi.stubGlobal("matchMedia", () => ({ matches: false }));
    const animate = vi.fn();
    (Element.prototype as { animate?: unknown }).animate = animate;
    const { rerender } = render(<Splash />);
    rerender(<Splash ready />);
    expect(screen.getByRole("status")).toHaveClass("open");
    act(() => vi.advanceTimersByTime(750));
    expect(animate).toHaveBeenCalledTimes(3);
    act(() => vi.advanceTimersByTime(900));
    expect(screen.queryByRole("status")).toBeNull();
  });
});
