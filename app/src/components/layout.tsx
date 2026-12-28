import { useEffect, useMemo, useRef, useState } from "react";
import type React from "react";
import { blockCover } from "../lib/blockCover";
import { parseCustom } from "../lib/coverColors";
import { calm, fitCanvas } from "../lib/motion";
import type { ColorPalette, MapDensity, MapSample } from "../types";

/** The panel with the leaning edge on the left, and what is about the song on the right. */
export function Screen({
  panel,
  children,
  ...rest
}: React.HTMLAttributes<HTMLDivElement> & { panel?: React.ReactNode }) {
  return (
    <div className="screen" {...rest}>
      <aside className="panel">{panel}</aside>
      <main className="stage">{children}</main>
    </div>
  );
}

export type SaberColors = { left: string; right: string };

export const DEFAULT_COLORS: SaberColors = { left: "#e2454c", right: "#3f9ce2" };

/** Dark map colours are lifted so they stay visible on the dark background. */
export function lighten(hex: string): string {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  if ([r, g, b].some(Number.isNaN)) return hex;
  const t = 0.3 * r + 0.59 * g + 0.11 * b < 70 ? 0.42 : 0;
  const [x, y, z] = [r, g, b].map((v) => Math.round(v + (200 - v) * t));
  return `rgb(${x},${y},${z})`;
}

export function mapColors(
  density?: MapDensity | null,
  paletteId?: string,
  palettes?: ColorPalette[],
): SaberColors {
  const own =
    density?.colors ?? parseCustom(paletteId) ?? palettes?.find((p) => p.id === paletteId) ?? DEFAULT_COLORS;
  return { left: lighten(own.left), right: lighten(own.right) };
}

/** The song's picture; a map without one gets a picture made of its own notes. */
export function Cover({
  src,
  alt = "",
  colors = DEFAULT_COLORS,
  sample,
}: {
  src: string | null | undefined;
  alt?: string;
  colors?: SaberColors;
  sample?: MapSample | null;
}) {
  const { left, right } = colors;
  const own = useMemo(
    () => (src || !sample ? null : blockCover(sample, { left, right })),
    [src, sample, left, right],
  );
  if (src || own) {
    // Loaded the way its colours are read later: a copy cached without it would be refused then.
    const shared = src?.startsWith("https://i.ytimg.com/") ? "anonymous" : undefined;
    return <img src={src || own!} crossOrigin={shared} alt={alt} draggable={false} />;
  }
  return (
    <svg viewBox="0 0 160 90" preserveAspectRatio="none" aria-hidden="true">
      <rect width="160" height="90" fill={left} />
      <path d="M111 0H160V90H64Z" fill={right} />
    </svg>
  );
}

/** A small cover in a list; `over` appears on it when the row is pointed at or chosen. */
export function Thumb({ over, ...cover }: Parameters<typeof Cover>[0] & { over?: React.ReactNode }) {
  return (
    <span className="th">
      <Cover {...cover} />
      {over && <em>{over}</em>}
    </span>
  );
}

/** The song's name, as large as its length allows. */
export function titleSize(title: string): string {
  const n = title.length;
  const [min, vw, max] =
    n > 60 ? [20, 2.3, 32] : n > 36 ? [23, 2.9, 40] : n > 18 ? [30, 4.3, 58] : [34, 6, 84];
  return `clamp(${min}px, min(${vw}vw, ${vw * 2}vh), ${max}px)`;
}

export function Facts({ children }: { children: React.ReactNode }) {
  return <div className="facts">{children}</div>;
}

/** Loads the notes over time of a map folder; stays null until (and unless) it arrives. */
export function useDensity(folder: string | null | undefined): MapDensity | null {
  const [loaded, setLoaded] = useState<{ folder: string; density: MapDensity } | null>(null);
  useEffect(() => {
    if (!folder) return;
    let active = true;
    window.bsm
      ?.readMapDensity?.(folder)
      ?.then((density) => {
        if (active && density) setLoaded({ folder, density });
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [folder]);
  return loaded && loaded.folder === folder ? loaded.density : null;
}

/** Notes per hand over the song: left hand above the middle line, right hand below. */
export function Strip({
  density,
  rank,
  colors,
  label,
  className = "",
}: {
  density: MapDensity | null;
  rank?: string;
  colors: SaberColors;
  label?: string;
  className?: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { left, right } = colors;
  useEffect(() => {
    const canvas = ref.current;
    const densest = density?.levels[density.levels.length - 1];
    const level = density?.levels.find((l) => l.rank === rank) ?? densest;
    if (!canvas || !level || !densest || typeof ResizeObserver === "undefined") return;
    const slices = level.left.length;
    const max = Math.max(1, ...densest.left, ...densest.right) * 2 * 0.92;

    const paint = (grown: number) => {
      const fitted = fitCanvas(canvas);
      if (!fitted) return;
      const [g, w, h] = fitted;
      const bars = Math.floor(slices / 2);
      const width = w / bars;
      [level.left, level.right].forEach((hand, side) => {
        g.fillStyle = side ? right : left;
        for (let i = 0; i < bars; i++) {
          const n = (hand[2 * i] ?? 0) + (hand[2 * i + 1] ?? 0);
          const own = Math.max(0, Math.min(1, (grown * (bars + 8) - i) / 8));
          const y = Math.max(0.75, Math.min(1, n / max) * (h / 2 - 1) * own);
          g.globalAlpha = n ? 1 : 0.35;
          g.fillRect(i * width, side ? h / 2 + 0.5 : h / 2 - 0.5 - y, Math.max(1, width - 1.5), y);
        }
      });
    };

    let frame = 0;
    const start = performance.now();
    const grow = (now: number) => {
      const p = calm() ? 1 : Math.min(1, (now - start) / 560);
      paint(1 - (1 - p) ** 3);
      if (p < 1) frame = requestAnimationFrame(grow);
    };
    frame = requestAnimationFrame(grow);
    // The first call comes at once and would skip the growing.
    let first = true;
    const resized = new ResizeObserver(() => {
      if (first) first = false;
      else paint(1);
    });
    resized.observe(canvas);
    return () => {
      cancelAnimationFrame(frame);
      resized.disconnect();
    };
  }, [density, rank, left, right]);
  return (
    <canvas
      ref={ref}
      className={`strip ${className}`}
      {...(label && density ? { role: "img", "aria-label": label } : { "aria-hidden": true })}
    />
  );
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) {
    return "";
  }
  const total = Math.round(seconds);
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}
