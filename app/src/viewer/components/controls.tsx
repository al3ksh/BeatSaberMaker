import type { ButtonHTMLAttributes } from "react";
import { cn } from "../../components/ui/primitives";

export const VIEWER_FONT = { fontFamily: "Bahnschrift, 'Segoe UI', sans-serif" };
/** Flat dark box over the 3D picture. */
export const PANEL = "rounded-md border border-[#3d3a47] bg-[#1c1a22] text-[#f3f1f7]";

export interface ControlProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  active?: boolean;
  primary?: boolean;
}

export function Control({ active, primary, className, ...props }: ControlProps) {
  return (
    <button
      type="button"
      {...props}
      className={cn(
        "inline-flex h-7 shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded border px-2 text-xs transition-colors disabled:cursor-default disabled:opacity-40",
        primary
          ? "border-white bg-white text-[#1c1a22] hover:bg-[#f3f1f7]"
          : active
            ? "border-transparent bg-[#4a4658] text-[#f3f1f7]"
            : "border-transparent bg-transparent text-[#aca7b9] hover:bg-[#34313e] hover:text-[#f3f1f7]",
        className,
      )}
    />
  );
}
