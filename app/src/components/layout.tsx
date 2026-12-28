import { createContext, useContext, useEffect, useRef, useState } from "react";
import type React from "react";
import { coverTint, saberTint } from "../lib/coverTint";
import type { ColorPalette, MapDensity } from "../types";

const NO_TINT: React.CSSProperties = {};

/** Lets the cover in the right panel colour that panel. */
const PanelTint = createContext<((tint: React.CSSProperties) => void) | null>(null);

/** A list on the left and the panel about the chosen song on the right. */
export function Screen({
  aside,
  children,
  ...rest
}: React.HTMLAttributes<HTMLDivElement> & { aside?: React.ReactNode }) {
  const [tint, setTint] = useState(NO_TINT);
  return (
    <div className="screen" {...rest}>
      <main className="page">{children}</main>
      <aside className="side" style={tint}>
        <PanelTint.Provider value={setTint}>{aside}</PanelTint.Provider>
      </aside>
    </div>
  );
}

export type SaberColors = { left: string; right: string };

const DEFAULT_COLORS: SaberColors = { left: "#e2454c", right: "#3f9ce2" };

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
  const own = density?.colors ?? palettes?.find((p) => p.id === paletteId) ?? DEFAULT_COLORS;
  return { left: lighten(own.left), right: lighten(own.right) };
}

/** The song's picture, or the map's two saber colours when it has none. */
export function Cover({
  src,
  alt = "",
  colors = DEFAULT_COLORS,
  fit,
  style,
}: {
  src: string | null | undefined;
  alt?: string;
  colors?: SaberColors;
  /** Shrinks with the window height. */
  fit?: boolean;
  style?: React.CSSProperties;
}) {
  const setTint = useContext(PanelTint);
  useEffect(() => {
    if (!setTint) return;
    if (!src) {
      setTint(colors.left === DEFAULT_COLORS.left ? NO_TINT : saberTint(colors.left));
      return;
    }
    let active = true;
    void coverTint(src).then((tint) => active && setTint(tint));
    return () => {
      active = false;
    };
  }, [setTint, src, colors.left]);
  useEffect(() => () => setTint?.(NO_TINT), [setTint]);
  const className = fit ? "cov fit" : "cov";
  if (src) return <img key={src} className={className} style={style} src={src} alt={alt} />;
  return (
    <svg className={className} style={style} viewBox="0 0 100 100" aria-hidden="true">
      <rect width="100" height="100" fill={colors.left} />
      <path d="M100 0V100H0Z" fill={colors.right} />
    </svg>
  );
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

export function useCanvas(draw: (g: CanvasRenderingContext2D, w: number, h: number) => void) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    // jsdom has neither a 2d context nor ResizeObserver.
    if (!canvas || typeof ResizeObserver === "undefined") return;
    const paint = () => {
      const ratio = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      const g = canvas.getContext("2d");
      if (!g || !w || !h) return;
      canvas.width = w * ratio;
      canvas.height = h * ratio;
      g.scale(ratio, ratio);
      draw(g, w, h);
    };
    const observer = new ResizeObserver(paint);
    observer.observe(canvas);
    return () => observer.disconnect();
  });
  return ref;
}

/** Notes per hand over the song: left hand above the middle line, right hand below. */
export function Strip({
  density,
  rank,
  height,
  colors,
  label,
}: {
  density: MapDensity | null;
  rank?: string;
  height: number;
  colors: SaberColors;
  label?: string;
}) {
  const ref = useCanvas((g, w, h) => {
    const densest = density?.levels[density.levels.length - 1];
    const level = density?.levels.find((l) => l.rank === rank) ?? densest;
    if (!level || !densest) return;
    const slices = level.left.length;
    const group = w > 240 ? 1 : 2;
    const bars = Math.floor(slices / group);
    const max = Math.max(1, ...densest.left, ...densest.right) * group * 0.92;
    const width = w / bars;
    [level.left, level.right].forEach((hand, s) => {
      g.fillStyle = s ? colors.right : colors.left;
      for (let i = 0; i < bars; i++) {
        let n = 0;
        for (let j = 0; j < group; j++) n += hand[i * group + j] ?? 0;
        if (!n) continue;
        const y = Math.min(1, n / max) * (h / 2 - 1);
        g.fillRect(i * width, s ? h / 2 + 0.5 : h / 2 - 0.5 - y, Math.max(1, width - 1), y);
      }
    });
  });
  if (!density) return <span className="strip" style={{ height }} />;
  return (
    <canvas
      ref={ref}
      className="strip"
      style={{ height }}
      {...(label ? { role: "img", "aria-label": label } : { "aria-hidden": true })}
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
