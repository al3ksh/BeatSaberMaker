import { Trash2 } from "lucide-react";
import { useRef } from "react";
import type React from "react";
import { EN } from "../i18n/en";
import { Thumb } from "./layout";

const L = EN.library;

/** Asks before a map is deleted. */
export function ConfirmDelete({
  title,
  cover,
  onCancel,
  onConfirm,
}: {
  title: string;
  cover?: string;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const box = useRef<HTMLDivElement>(null);

  function onKeyDown(e: React.KeyboardEvent) {
    e.stopPropagation();
    if (e.key === "Escape") onCancel();
    if (e.key !== "Tab") return;
    // Focus stays on the two buttons.
    e.preventDefault();
    const all = [...box.current!.querySelectorAll("button")];
    all[(all.indexOf(document.activeElement as HTMLButtonElement) + 1) % all.length].focus();
  }

  return (
    <div className="veil" onPointerDown={(e) => e.target === e.currentTarget && onCancel()} onKeyDown={onKeyDown}>
      <div
        ref={box}
        className="ask"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="ask-title"
        aria-describedby="ask-text"
      >
        <Thumb src={cover} />
        <span>
          <b id="ask-title">{L.deleteTitle(title)}</b>
          <small id="ask-text">{L.deleteText}</small>
        </span>
        <div>
          <button type="button" autoFocus className="btn" onClick={onCancel}>
            {EN.common.cancel}
          </button>
          <button type="button" className="btn danger" onClick={onConfirm}>
            <Trash2 />
            {L.confirmDelete}
          </button>
        </div>
      </div>
    </div>
  );
}
