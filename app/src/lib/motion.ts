import { useEffect, useRef } from "react";
import type React from "react";

export const OUT = "cubic-bezier(.23,1,.32,1)";
export const CUT = "cubic-bezier(.7,0,.2,1)";
export const POP = "cubic-bezier(.34,1.5,.5,1)";

const REDUCED = "(prefers-reduced-motion: reduce)";

/** True when nothing should move: the user asked for that, or the page cannot animate (tests). */
export function calm(): boolean {
  return (
    typeof window.matchMedia !== "function" ||
    window.matchMedia(REDUCED).matches ||
    typeof Element.prototype.animate !== "function"
  );
}

export function move(
  node: Element | null | undefined,
  frames: Keyframe[],
  duration: number,
  options: KeyframeAnimationOptions = {},
): Animation | null {
  if (!node || calm()) return null;
  return node.animate(frames, { duration, easing: OUT, fill: "backwards", ...options });
}

/** Fits a canvas to its place on the page and clears it; null when there is nothing to draw on. */
export function fitCanvas(
  canvas: HTMLCanvasElement | null,
  most = Infinity,
): [g: CanvasRenderingContext2D, w: number, h: number] | null {
  // jsdom has neither a 2d context nor ResizeObserver.
  if (!canvas || typeof ResizeObserver === "undefined") return null;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const g = w && h ? canvas.getContext("2d") : null;
  if (!g) return null;
  const ratio = Math.min(window.devicePixelRatio || 1, Math.sqrt(most / (w * h)));
  const [pw, ph] = [Math.round(w * ratio), Math.round(h * ratio)];
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, w, h);
  return [g, w, h];
}

let paused = false;

/** Stops everything `useFrames` draws, for a page that covers the whole window. */
export function pauseFrames(next: boolean) {
  paused = next;
  window.dispatchEvent(new Event("frames"));
}

/**
 * Draws on every frame with the seconds that have passed. Nothing moves while the window is in the
 * background: the PC may be running the game. Then, and with reduced motion, it draws once.
 */
export function useFrames(
  box: React.RefObject<HTMLElement | null>,
  draw: (seconds: number) => void,
  running = true,
  /** Draws again when this changes, also while nothing moves. */
  key?: unknown,
) {
  const latest = useRef(draw);
  latest.current = draw;
  const clock = useRef(0);
  useEffect(() => {
    if (!running || !box.current || typeof ResizeObserver === "undefined") return;
    const still = window.matchMedia(REDUCED);
    let frame = 0;
    let last = 0;
    const tick = (ms: number) => {
      if (last) clock.current += Math.min(0.1, (ms - last) / 1000);
      last = ms;
      latest.current(clock.current);
      frame = requestAnimationFrame(tick);
    };
    const update = () => {
      cancelAnimationFrame(frame);
      last = 0;
      latest.current(clock.current);
      if (!paused && !still.matches && !document.hidden && document.hasFocus()) {
        frame = requestAnimationFrame(tick);
      }
    };
    const observer = new ResizeObserver(update);
    observer.observe(box.current);
    window.addEventListener("focus", update);
    window.addEventListener("blur", update);
    window.addEventListener("frames", update);
    document.addEventListener("visibilitychange", update);
    still.addEventListener("change", update);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("focus", update);
      window.removeEventListener("blur", update);
      window.removeEventListener("frames", update);
      document.removeEventListener("visibilitychange", update);
      still.removeEventListener("change", update);
    };
  }, [box, running, key]);
}
