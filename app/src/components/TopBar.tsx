import { LayoutGrid, ListMusic } from "lucide-react";
import { useLayoutEffect, useRef } from "react";
import type React from "react";
import { EN } from "../i18n/en";
import { POP, move, useFrames } from "../lib/motion";
import { NoteIcon } from "./icons";

export type Tab = "create" | "queue" | "library" | "settings";

const TABS = [
  ["create", EN.nav.create, NoteIcon],
  ["queue", EN.nav.queue, ListMusic],
  ["library", EN.nav.library, LayoutGrid],
] as const;

/** The two blocks of the logo hop in turns, on the beat of the map behind the page. */
export function Logo({ bpm = 120, onClick, title }: { bpm?: number; onClick?: () => void; title?: string }) {
  const ref = useRef<HTMLButtonElement>(null);
  useFrames(ref, (time) => {
    const beat = (time * (bpm > 150 ? bpm / 2 : bpm)) / 60;
    const up = -4 * Math.max(0, 1 - (beat % 1) * 3.2);
    ref.current?.querySelectorAll("i").forEach((block, i) => {
      block.style.transform = Math.floor(beat) % 2 === i && up ? `translateY(${up}px)` : "";
    });
  });
  return (
    <button ref={ref} type="button" className="logo" aria-label={EN.appName} title={title} onClick={onClick}>
      <i />
      <i />
    </button>
  );
}

export function TopBar({
  tab,
  bpm,
  queued,
  failed,
  onTab,
  onLogo,
  logoTitle,
  children,
}: {
  tab: Tab;
  bpm?: number;
  queued: number;
  failed: boolean;
  onTab: (tab: Tab) => void;
  onLogo: () => void;
  logoTitle: string;
  children?: React.ReactNode;
}) {
  const nav = useRef<HTMLElement>(null);
  const mark = useRef<HTMLElement>(null);
  const count = useRef<HTMLSpanElement>(null);
  const before = useRef(queued);

  // A block slides under the open tab, turning as it goes.
  useLayoutEffect(() => {
    const place = () => {
      const open = nav.current?.querySelector<HTMLElement>('[aria-current="page"]');
      if (!mark.current) return;
      mark.current.style.opacity = open ? "1" : "0";
      if (!open) return;
      const turn = TABS.findIndex(([key]) => key === tab) * 90;
      mark.current.style.transform = `translateX(${open.offsetLeft + open.offsetWidth / 2 - 5}px) rotate(${turn}deg)`;
    };
    place();
    void document.fonts?.ready.then(place);
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [tab, queued]);

  useLayoutEffect(() => {
    if (queued !== before.current) {
      move(count.current, [{ transform: "scale(1.9)" }, { transform: "none" }], 340, { easing: POP });
    }
    before.current = queued;
  }, [queued]);

  return (
    <header className="top">
      <Logo bpm={bpm} title={logoTitle} onClick={onLogo} />
      <nav ref={nav} aria-label={EN.nav.label}>
        {TABS.map(([key, label, Icon]) => (
          <button
            key={key}
            type="button"
            className="tab"
            data-tab={key}
            aria-current={tab === key ? "page" : undefined}
            onClick={() => onTab(key)}
          >
            <Icon />
            {label}
            {key === "queue" && queued > 0 && (
              <span ref={count} className="count" data-testid="queue-tab-count">
                {queued}
              </span>
            )}
            {key === "queue" && failed && (
              <span
                data-testid="queue-tab-failed-dot"
                aria-hidden="true"
                className="alert bg-[color:var(--red)]"
              />
            )}
          </button>
        ))}
        <i ref={mark} className="mark" aria-hidden="true" />
      </nav>
      <div className="right">{children}</div>
    </header>
  );
}
