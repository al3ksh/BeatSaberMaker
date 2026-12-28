import { useEffect, useRef, useState } from "react";
import { EN } from "../i18n/en";
import { CUT, calm, move } from "../lib/motion";

/** Shorter than this the first screen would only blink. */
const LEAST_MS = 700;

/** The first screen while the engine starts; one cut opens the app behind it. */
export function Splash({ ready = false }: { ready?: boolean }) {
  const [gone, setGone] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const since = useRef(performance.now());

  useEffect(() => {
    if (!ready) return;
    if (calm()) {
      setGone(true);
      return;
    }
    // The app is drawn for the first time now; the cut waits until that is over.
    const wait = Math.max(140, LEAST_MS - (performance.now() - since.current));
    let end: ReturnType<typeof setTimeout>;
    const start = setTimeout(() => {
      const [left, right, blade] = box.current?.children ?? [];
      move(
        blade,
        [
          { opacity: 1, transform: "translate(6%,-100%)" },
          { opacity: 1, transform: "none", offset: 0.55 },
          { opacity: 0, transform: "none" },
        ],
        300,
        { easing: "linear" },
      );
      for (const [half, side] of [[left, -1], [right, 1]] as const) {
        move(
          half,
          [
            { transform: "none" },
            { transform: `translate(${side * 14}px,${side * 10}px)`, offset: 0.2, easing: CUT },
            { transform: `translate(${side * 62}vw,${side * 40}px)` },
          ],
          680,
          { delay: 130, fill: "both", easing: "linear" },
        );
      }
      end = setTimeout(() => setGone(true), 810);
    }, wait);
    return () => {
      clearTimeout(start);
      clearTimeout(end);
    };
  }, [ready]);

  if (gone) return null;
  const side = (hidden: boolean) => (
    <div aria-hidden={hidden || undefined}>
      <span className="pair" aria-hidden="true">
        <i />
        <i />
      </span>
      <p>{EN.common.startingEngine}</p>
    </div>
  );
  return (
    <div ref={box} className={ready ? "splash open" : "splash"} role="status">
      {side(false)}
      {side(true)}
      <i aria-hidden="true" />
    </div>
  );
}
