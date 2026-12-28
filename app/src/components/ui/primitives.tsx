import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { clsx } from "clsx";
import { twMerge } from "tailwind-merge";
import { motion } from "framer-motion";
import { ChevronDown } from "lucide-react";

export function cn(...inputs: Array<string | undefined | null | false>): string {
  return twMerge(clsx(inputs));
}

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "danger" | "ghost";
  size?: "sm" | "md" | "lg";
}

export function Button({
  variant = "primary",
  size = "md",
  className,
  children,
  type = "button",
  ...rest
}: ButtonProps) {
  const variants = {
    primary:
      "bg-zinc-100 text-zinc-950 border border-zinc-100 hover:bg-white hover:border-white active:bg-zinc-200 active:border-zinc-200",
    secondary:
      "bg-transparent text-zinc-200 border border-zinc-700 hover:bg-zinc-800/70 hover:border-zinc-600 hover:text-zinc-50 active:bg-zinc-800",
    danger:
      "bg-transparent text-red-300 border border-red-500/50 hover:bg-red-500/10 hover:border-red-400/70 hover:text-red-200 active:bg-red-500/15",
    ghost:
      "bg-transparent text-zinc-400 border border-transparent hover:bg-zinc-800/60 hover:text-zinc-100 active:bg-zinc-800",
  };
  const sizes = {
    sm: "h-8 px-3 text-xs rounded-md [&_svg]:h-3.5 [&_svg]:w-3.5",
    md: "h-9 px-3.5 text-sm rounded-lg [&_svg]:h-4 [&_svg]:w-4",
    lg: "h-10 px-4 text-sm rounded-lg [&_svg]:h-4 [&_svg]:w-4",
  };

  return (
    <button
      type={type}
      className={cn(
        "inline-flex items-center justify-center gap-2 font-medium whitespace-nowrap transition-colors duration-150 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2 focus-visible:ring-offset-zinc-900 disabled:opacity-40 disabled:pointer-events-none cursor-pointer",
        variants[variant],
        sizes[size],
        className,
      )}
      {...rest}
    >
      {children}
    </button>
  );
}

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  icon?: React.ReactNode;
  badge?: React.ReactNode;
  accent?: "blue" | "red" | "gradient";
}

function accentIndicatorClass(accent?: "blue" | "red" | "gradient"): string {
  if (accent === "red") {
    return "bg-gradient-to-r from-red-600 to-rose-500 border-red-400/35 shadow-md shadow-red-950/50";
  }
  if (accent === "gradient") {
    return "bg-gradient-to-r from-red-500/90 via-purple-500/90 to-blue-600/95 border-white/20 shadow-md shadow-blue-950/40";
  }
  return "bg-gradient-to-r from-blue-600 to-indigo-500 border-blue-400/35 shadow-md shadow-blue-950/50";
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  equalWidth = false,
  size = "md",
  className,
}: {
  options: Array<SegmentedOption<T>>;
  value: T;
  onChange: (next: T) => void;
  equalWidth?: boolean;
  size?: "sm" | "md";
  className?: string;
}) {
  const activeIdx = Math.max(
    0,
    options.findIndex((o) => o.value === value),
  );
  const activeOpt = options[activeIdx];
  const btnRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const [indicator, setIndicator] = useState<{ left: number; width: number }>({
    left: 0,
    width: 0,
  });

  useLayoutEffect(() => {
    if (equalWidth) return;
    function measure() {
      const btn = btnRefs.current[activeIdx];
      if (!btn) return;
      const nextLeft = btn.offsetLeft;
      const nextWidth = btn.offsetWidth;
      setIndicator((prev) =>
        prev.left === nextLeft && prev.width === nextWidth
          ? prev
          : { left: nextLeft, width: nextWidth },
      );
    }
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [activeIdx, equalWidth, options]);

  const padClass = size === "sm" ? "px-3 py-1 text-xs" : "px-4 py-1.5 text-xs sm:text-sm";
  const radiusContainer = size === "sm" ? "rounded-xl" : "rounded-2xl";
  const radiusPill = size === "sm" ? "rounded-lg" : "rounded-xl";

  return (
    <div
      className={cn(
        "relative bg-zinc-900/90 border border-zinc-800/90 p-1 shadow-inner shadow-black/40",
        radiusContainer,
        equalWidth ? "grid w-full" : "inline-flex items-center gap-1",
        className,
      )}
      style={
        equalWidth
          ? { gridTemplateColumns: `repeat(${options.length}, minmax(0, 1fr))` }
          : undefined
      }
    >
      {equalWidth ? (
        <motion.div
          aria-hidden="true"
          className={cn(
            "pointer-events-none absolute top-1 bottom-1 border",
            radiusPill,
            accentIndicatorClass(activeOpt?.accent),
          )}
          style={{ width: `calc(${100 / options.length}% - 8px)` }}
          initial={false}
          animate={{ left: `calc(${(activeIdx * 100) / options.length}% + 4px)` }}
          transition={{ type: "spring", stiffness: 480, damping: 36 }}
        />
      ) : (
        indicator.width > 0 && (
          <motion.div
            aria-hidden="true"
            className={cn(
              "pointer-events-none absolute top-1 bottom-1 left-0 border",
              radiusPill,
              accentIndicatorClass(activeOpt?.accent),
            )}
            initial={false}
            animate={{ x: indicator.left, width: indicator.width }}
            transition={{ type: "spring", stiffness: 480, damping: 36 }}
          />
        )
      )}

      {options.map((opt, idx) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            ref={(el) => {
              btnRefs.current[idx] = el;
            }}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(opt.value)}
            className={cn(
              "relative z-10 inline-flex items-center justify-center gap-1.5 font-medium transition-colors duration-150 cursor-pointer select-none focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500",
              radiusPill,
              padClass,
              active
                ? "text-white"
                : "text-zinc-400 hover:text-zinc-200",
              !equalWidth && active && indicator.width === 0
                ? accentIndicatorClass(opt.accent)
                : "",
            )}
          >
            {opt.icon}
            <span>{opt.label}</span>
            {opt.badge}
          </button>
        );
      })}
    </div>
  );
}

export interface SelectOption {
  value: string;
  label: string;
  /** CSS colours shown as small dots before the label. */
  swatches?: string[];
}

function Swatches({ colors }: { colors: string[] }) {
  return (
    <span aria-hidden="true" className="inline-flex shrink-0 gap-1">
      {colors.map((color, idx) => (
        <span
          key={idx}
          data-testid="swatch"
          className="h-3 w-3 rounded-full border border-zinc-500/70"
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
}: {
  value: string;
  options: SelectOption[];
  onChange: (next: string) => void;
  ariaLabel?: string;
  className?: string;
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
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={() => setOpen((v) => !v)}
      >
        {selected?.swatches && <Swatches colors={selected.swatches} />}
        <span className="truncate">{selected?.label ?? value}</span>
        <ChevronDown aria-hidden="true" className="h-3.5 w-3.5 shrink-0" />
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
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
