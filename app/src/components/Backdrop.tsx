import { createContext, useContext, useEffect, useRef, useState } from "react";
import type React from "react";
import { EXAMPLE_TRACK } from "../lib/exampleTrack";
import { blockCover } from "../lib/blockCover";
import { coverBars, coverTint, saberTint } from "../lib/coverTint";
import { CUT, calm, fitCanvas, move, useFrames } from "../lib/motion";
import { panelLean, panelWidth } from "../lib/panel";
import { sharpCover } from "../lib/picture";
import type { StageKind } from "../scene/stages";
import { paintScene } from "../scene/track";
import type { MapSample } from "../types";
import { DEFAULT_COLORS, type SaberColors } from "./layout";

/** What fills the window behind everything: a picture, or a map being played. */
export interface BackdropState {
  cover?: string | null;
  colors?: SaberColors;
  /** 0 shows the picture as it is, 1 hides it. */
  dark?: number;
  /** The map on the track; it covers the picture. */
  track?: { sample: MapSample; bpm: number; stage: StageKind } | null;
}

interface Shown extends BackdropState {
  paused?: boolean;
}

const Context = createContext<React.Dispatch<React.SetStateAction<Shown | null>>>(() => {});

/** Shows this behind the page while `active`; "same" keeps what is there, "paused" also stops it. */
export function useBackdrop(active: boolean, next: BackdropState | "same" | "paused") {
  const show = useContext(Context);
  const keep = typeof next === "string" ? next : null;
  const { cover, colors, dark, track }: BackdropState = typeof next === "string" ? {} : next;
  useEffect(() => {
    if (!active) return;
    if (keep) show((shown) => ({ ...shown, paused: keep === "paused" }));
    else show({ cover, colors, dark, track });
    // The parts, not the objects: those are new on every render.
  }, [active, show, keep, cover, colors?.left, colors?.right, dark, track?.sample, track?.bpm, track?.stage]);
}

function pictureOf(src: string, bars: number): HTMLElement {
  const art = document.createElement("div");
  art.className = "art";
  art.style.backgroundImage = `url("${src}")`;
  if (bars) art.style.scale = String(1 / (1 - 2 * bars));
  return art;
}

/** The old picture is cut in two along the panel's edge and falls away from the new one. */
function cutTo(box: HTMLElement, blade: HTMLElement | null, next: HTMLElement) {
  const old = box.lastElementChild as HTMLElement | null;
  // Under the picture that grows out of its card there is nothing to cut.
  if (!old || calm() || document.querySelector(".grow .zoom")) {
    box.replaceChildren(next);
    return;
  }
  const [w, h] = [window.innerWidth, window.innerHeight];
  const middle = panelWidth() + (w - panelWidth()) * 0.52;
  const lean = panelLean() / 2;
  const [top, bottom] = [middle + lean, middle - lean];
  while (box.children.length > 1) box.firstElementChild!.remove();
  box.prepend(next);
  move(next, [{ transform: "scale(1.1)" }, { transform: "none" }], 1000);
  for (const side of [-1, 1]) {
    const half = old.cloneNode() as HTMLElement;
    half.style.clipPath =
      side < 0
        ? `polygon(0 0,${top}px 0,${bottom}px 100%,0 100%)`
        : `polygon(${top}px 0,100% 0,100% 100%,${bottom}px 100%)`;
    box.append(half);
    const fall = half.animate(
      [
        { transform: "none" },
        { transform: `translate(${-side * lean * 0.16}px,${side * 14}px)`, offset: 0.22, easing: CUT },
        { transform: `translate(${side * w * 0.72}px,${side * 60}px)` },
      ],
      { duration: 620, fill: "forwards" },
    );
    fall.onfinish = () => half.remove();
  }
  old.remove();
  if (!blade) return;
  blade.style.clipPath = `polygon(${top - 1}px 0,${top + 3}px 0,${bottom + 3}px 100%,${bottom - 1}px 100%)`;
  move(
    blade,
    [
      { opacity: 1, transform: "translate(8%,-100%)" },
      { opacity: 1, transform: "none", offset: 0.6 },
      { opacity: 0, transform: "none" },
    ],
    260,
  );
}

function Track({
  track,
  colors,
  paused,
}: {
  track: BackdropState["track"];
  colors: SaberColors;
  paused?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  // The last map stays while the track fades out.
  const kept = useRef({ track, colors });
  if (track) kept.current = { track, colors };
  useFrames(
    ref,
    (time) => {
      const now = kept.current;
      const fitted = now.track && fitCanvas(ref.current, 2_600_000);
      if (!now.track || !fitted) return;
      const [g, w, h] = fitted;
      const free = w - panelWidth();
      paintScene(
        { g, x: panelWidth() + free * 0.52, y: h * 0.3, f: Math.min(h * 0.68, free * 0.8) },
        w,
        h,
        time,
        { ...now.track, colors: now.colors },
      );
    },
    Boolean(track) && !paused,
    track?.sample,
  );
  return <canvas ref={ref} className={track ? "track on" : "track"} aria-hidden="true" />;
}

/** The window: the backdrop and the page over it, in the colours of what the backdrop shows. */
export function Shell({ children }: { children: React.ReactNode }) {
  const [state, setState] = useState<Shown | null>(null);
  const [tint, setTint] = useState<React.CSSProperties>({});
  const arts = useRef<HTMLDivElement>(null);
  const blade = useRef<HTMLDivElement>(null);
  const shown = useRef<string | null>(null);
  const { cover, colors = DEFAULT_COLORS, dark = 0, track, paused } = state ?? {};
  const empty = state === null;

  useEffect(() => {
    if (empty) return;
    let active = true;
    const src = cover || blockCover(track?.sample ?? EXAMPLE_TRACK, colors);
    if (!src) return;
    void coverTint(src).then((next) => {
      if (active) setTint(cover ? next : colors.left === DEFAULT_COLORS.left ? {} : saberTint(colors.left));
    });
    void sharpCover(src).then(async (sharp) => {
      const bars = cover ? await coverBars(sharp) : 0;
      if (!active || !arts.current || shown.current === sharp) return;
      shown.current = sharp;
      cutTo(arts.current, blade.current, pictureOf(sharp, bars));
    });
    return () => {
      active = false;
    };
  }, [empty, cover, track?.sample, colors.left, colors.right]);

  // The picture leans a little after the pointer.
  function lean(e: React.PointerEvent) {
    if (!arts.current || track || calm()) return;
    const x = (0.5 - e.clientX / window.innerWidth) * 22;
    const y = (0.5 - e.clientY / window.innerHeight) * 14;
    arts.current.style.transform = `translate(${x}px,${y}px)`;
  }

  return (
    <div className="shell" style={tint} onPointerMove={lean}>
      <div className="backdrop" aria-hidden="true">
        <div className="arts" ref={arts} />
        <div className="shade" style={{ opacity: dark }} />
        <div className="foot soft" />
        <Track track={track} colors={colors} paused={paused} />
        <div className="foot" />
        <div className="blade" ref={blade} />
      </div>
      <Context.Provider value={setState}>{children}</Context.Provider>
    </div>
  );
}
