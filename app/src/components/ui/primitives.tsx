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
}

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
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const selected = options.find((o) => o.value === value) ?? options[0];

  useEffect(() => {
    if (!open) return;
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
                onClick={() => {
                  onChange(opt.value);
                  close();
                }}
              >
                {opt.swatches && <Swatches colors={opt.swatches} />}
                <span className="truncate">{opt.label}</span>
                {opt.value === value && <Check aria-hidden="true" />}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
