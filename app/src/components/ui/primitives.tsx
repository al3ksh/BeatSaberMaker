import React, { useEffect, useRef, useState } from "react";
import { clsx } from "clsx";
import { twMerge } from "tailwind-merge";
import { Check, ChevronDown } from "lucide-react";

export function cn(...inputs: Array<string | undefined | null | false>): string {
  return twMerge(clsx(inputs));
}

export interface SelectOption {
  value: string;
  label: string;
  /** Shown when it is the chosen one, where there is less room. */
  short?: string;
  /** CSS colours shown as small dots before the label. */
  swatches?: string[];
  /** Shown beside the list while the option is pointed at. */
  picture?: string;
  /** Why it cannot be chosen; it can still be pointed at. */
  disabled?: string;
}

/** Where the picture starts, counted from the list's left edge, and the room kept to the window's edge. */
const PICTURE_LEFT = 258;
const PICTURE_MARGIN = 14;
const PICTURE_WIDTH = 320;

function Swatches({ colors }: { colors: string[] }) {
  return (
    <span aria-hidden="true" className="two">
      {colors.map((color, idx) => (
        <span
          key={idx}
          data-testid="swatch"
          style={{ backgroundColor: color }}
        />
      ))}
    </span>
  );
}

export function Select({
  value,
  options,
  onChange,
  ariaLabel,
  className,
  icon,
  caption,
}: {
  value: string;
  options: SelectOption[];
  onChange: (next: string) => void;
  ariaLabel?: string;
  className?: string;
  icon?: React.ReactNode;
  /** Shows the label above the value. */
  caption?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [pointed, setPointed] = useState<string | null>(null);
  const [pictureWidth, setPictureWidth] = useState(PICTURE_WIDTH);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const selected = options.find((o) => o.value === value) ?? options[0];
  const shown = open ? options.find((o) => o.value === pointed && o.picture) : undefined;

  useEffect(() => {
    if (!open) return;
    const left = rootRef.current?.getBoundingClientRect().left ?? 0;
    setPictureWidth(
      Math.min(PICTURE_WIDTH, window.innerWidth - left - PICTURE_LEFT - PICTURE_MARGIN),
    );
    rootRef.current?.querySelector<HTMLElement>('li[aria-selected="true"] button')?.focus();
    function onPointerDown(ev: MouseEvent) {
      if (!rootRef.current?.contains(ev.target as Node)) setOpen(false);
    }
    document.addEventListener("mousedown", onPointerDown);
    return () => document.removeEventListener("mousedown", onPointerDown);
  }, [open]);

  function close() {
    setOpen(false);
    triggerRef.current?.focus();
  }

  function onKeyDown(ev: React.KeyboardEvent) {
    if (!open) return;
    if (ev.key === "Escape") {
      ev.preventDefault();
      close();
    } else if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      const list = Array.from(rootRef.current?.querySelectorAll<HTMLElement>("li button") ?? []);
      const at = list.indexOf(document.activeElement as HTMLElement);
      const next = at + (ev.key === "ArrowDown" ? 1 : -1);
      list[(next + list.length) % list.length]?.focus();
    } else if (ev.key === "Tab") {
      setOpen(false);
    }
  }

  return (
    <div ref={rootRef} className={cn("select", className)} onKeyDown={onKeyDown}>
      <button
        ref={triggerRef}
        type="button"
        role="combobox"
        aria-label={ariaLabel}
        title={selected?.label}
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={() => setOpen((v) => !v)}
      >
        {icon}
        <span>
          {caption && <small>{ariaLabel}</small>}
          <b>
            {selected?.swatches && <Swatches colors={selected.swatches} />}
            {/* Under a caption the two colours say enough. */}
            {!(caption && selected?.swatches) && (
              <span className="truncate">{selected?.short ?? selected?.label ?? value}</span>
            )}
          </b>
        </span>
        <ChevronDown aria-hidden="true" className="chev" />
      </button>
      {open && (
        <ul role="listbox" aria-label={ariaLabel}>
          {options.map((opt) => (
            <li key={opt.value} role="option" aria-selected={opt.value === value}>
              <button
                type="button"
                onMouseEnter={() => setPointed(opt.value)}
                onFocus={() => setPointed(opt.value)}
                aria-disabled={opt.disabled ? true : undefined}
                onClick={() => {
                  if (opt.disabled) return;
                  onChange(opt.value);
                  close();
                }}
              >
                {opt.swatches && <Swatches colors={opt.swatches} />}
                {opt.disabled ? (
                  <span className="why">
                    <span className="truncate">{opt.label}</span>
                    <small>{opt.disabled}</small>
                  </span>
                ) : (
                  <span className="truncate">{opt.label}</span>
                )}
                {opt.value === value && <Check aria-hidden="true" />}
              </button>
            </li>
          ))}
        </ul>
      )}
      {shown && (
        <figure className="peek" style={{ left: PICTURE_LEFT, width: pictureWidth }} aria-hidden="true">
          <img key={shown.value} src={shown.picture} alt="" />
          <figcaption>{shown.label}</figcaption>
        </figure>
      )}
    </div>
  );
}
