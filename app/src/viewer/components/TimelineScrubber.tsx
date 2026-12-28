import { useMemo, useRef, useState } from "react";
import { cn } from "../../components/ui/primitives";
import type { LoopRange } from "../playback";

function formatTooltipTime(sec: number): string {
  const safe = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const mins = Math.floor(safe / 60);
  const whole = Math.floor(safe - mins * 60);
  return `${mins}:${String(whole).padStart(2, "0")}`;
}

export interface TimelineScrubberProps {
  currentTime: number;
  duration: number;
  disabled?: boolean;
  /** Notes per slice of the song, 0..1: the preview strip. */
  density: readonly number[];
  loop: LoopRange | null;
  onSeek: (timeSec: number) => void;
}

export function TimelineScrubber({
  currentTime,
  duration,
  disabled = false,
  density,
  loop,
  onSeek,
}: TimelineScrubberProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const [hoverFrac, setHoverFrac] = useState<number | null>(null);

  const safeDuration = Math.max(1, duration);
  const progressFrac = Math.max(0, Math.min(1, currentTime / safeDuration));
  const pct = (sec: number) => `${Math.max(0, Math.min(1, sec / safeDuration)) * 100}%`;

  // one path for the whole strip, so it can be drawn twice (played and ahead) cheaply
  const bars = useMemo(
    () =>
      density
        .map((v, i) => (v > 0 ? `M${i + 0.1} 100v${-Math.max(8, v * 100)}h0.8v${Math.max(8, v * 100)}z` : ""))
        .join(""),
    [density],
  );
  const strip = (fill: string) => (
    <svg
      className="absolute inset-0 h-full w-full"
      viewBox={`0 0 ${Math.max(1, density.length)} 100`}
      preserveAspectRatio="none"
    >
      <path d={bars} fill={fill} />
    </svg>
  );

  function updateHover(clientX: number) {
    const el = trackRef.current;
    if (!el || disabled) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    setHoverFrac(Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)));
  }

  return (
    <div
      ref={trackRef}
      onMouseMove={(e) => updateHover(e.clientX)}
      onMouseLeave={() => setHoverFrac(null)}
      className={cn(
        "relative h-9 w-full shrink-0 select-none rounded border border-[#3d3a47] bg-[#25232c]",
        disabled && "pointer-events-none opacity-40",
      )}
    >
      {hoverFrac !== null && (
        <div
          data-testid="viewer-seek-tooltip"
          style={{ left: `${hoverFrac * 100}%` }}
          className="pointer-events-none absolute -top-7 z-10 -translate-x-1/2 whitespace-nowrap rounded border border-[#3d3a47] bg-[#34313e] px-1.5 py-0.5 text-[11px] tabular-nums text-[#f3f1f7]"
        >
          {formatTooltipTime(hoverFrac * safeDuration)}
        </div>
      )}

      {loop && (
        <div
          data-testid="viewer-loop-range"
          style={{ left: pct(loop.start), width: pct(loop.end - loop.start) }}
          className="pointer-events-none absolute inset-y-0 border-x-2 border-[#e2454c] bg-[#34313e]"
        />
      )}
      <div className="pointer-events-none absolute inset-0">{strip("#5b5768")}</div>
      <div
        className="pointer-events-none absolute inset-0"
        style={{ clipPath: `inset(0 ${(1 - progressFrac) * 100}% 0 0)` }}
      >
        {strip("#3f9ce2")}
      </div>
      <div
        style={{ left: `${progressFrac * 100}%` }}
        className="pointer-events-none absolute -inset-y-0.5 w-0.5 -translate-x-1/2 bg-white"
      />

      {/* Native range input overlay for drag, keyboard, a11y, and E2E control */}
      <input
        data-testid="viewer-seek"
        type="range"
        aria-label="Seek timeline"
        min={0}
        max={safeDuration}
        step={0.01}
        value={Math.min(currentTime, safeDuration)}
        disabled={disabled}
        onChange={(e) => onSeek(Number(e.target.value))}
        className="absolute inset-0 m-0 h-full w-full cursor-pointer opacity-0"
      />
    </div>
  );
}
