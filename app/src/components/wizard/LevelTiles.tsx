import { Check } from "lucide-react";
import { useRef } from "react";
import { EN, RANK_LABELS_EN } from "../../i18n/en";
import { EXAMPLE_NOTES } from "../../lib/exampleNotes";
import { POP, fitCanvas, move, useFrames } from "../../lib/motion";
import type { SaberColors } from "../layout";

export const ALL_RANKS = ["Easy", "Normal", "Hard", "Expert", "ExpertPlus"] as const;
/** How many seconds of notes a tile shows. */
const AHEAD_S = 1.7;

/** The levels as tiles with notes of a real map of that level coming down. */
export function LevelTiles({
  selected,
  colors,
  onToggle,
}: {
  selected: readonly string[];
  colors: SaberColors;
  /** Returns false when the level has to stay. */
  onToggle: (rank: string) => boolean;
}) {
  const box = useRef<HTMLDivElement>(null);
  useFrames(
    box,
    (time) => {
      box.current?.querySelectorAll("canvas").forEach((canvas) => {
        const fitted = fitCanvas(canvas);
        if (!fitted) return;
        const [g, w, h] = fitted;
        const rank = canvas.dataset.rank ?? "";
        const size = w / 5.4;
        const high = size * 0.52;
        g.globalAlpha = selected.includes(rank) ? 1 : 0.38;
        for (const [t, hand, lane] of EXAMPLE_NOTES[rank].notes) {
          const ahead = (((t - time) % 8) + 8) % 8;
          if (ahead > AHEAD_S) continue;
          g.fillStyle = hand ? colors.right : colors.left;
          g.beginPath();
          const y = h - (ahead / AHEAD_S) * (h + high);
          g.roundRect((w * (lane + 0.5)) / 4 - size / 2, y, size, high, high * 0.32);
          g.fill();
        }
      });
    },
    true,
    `${selected.join()}${colors.left}${colors.right}`,
  );
  return (
    <div className="tiles" ref={box}>
      {ALL_RANKS.map((rank) => (
        <button
          key={rank}
          type="button"
          className="tile"
          aria-pressed={selected.includes(rank)}
          onClick={(e) => {
            const tile = e.currentTarget;
            if (onToggle(rank)) {
              move(tile, [{ transform: "scale(.93)" }, { transform: "none" }], 300, { easing: POP });
            } else {
              const shake = [0, -5, 5, 0].map((x) => ({ transform: `translateX(${x}px)` }));
              move(tile, shake, 220);
            }
          }}
        >
          <canvas data-rank={rank} aria-hidden="true" />
          <u aria-hidden="true">
            <Check />
          </u>
          <b>{RANK_LABELS_EN[rank]}</b>
          <small>~{EN.wizard.map.perSecond(EXAMPLE_NOTES[rank].nps)}</small>
        </button>
      ))}
    </div>
  );
}
