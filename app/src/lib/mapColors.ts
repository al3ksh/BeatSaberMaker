import type { SelectOption } from "../components/ui/primitives";
import { EN } from "../i18n/en";
import type { ColorPalette } from "../types";
import { type HandColors, parseCustom } from "./coverColors";

const HEX_COLOR = /^#[0-9a-f]{6}$/i;

/** The value of the entry that opens the two colour fields. */
export const OWN_COLORS = "own";

/** Choices for the colour select; `current` stays listed even if the engine no longer offers it. */
export function colorOptions(
  palettes?: ColorPalette[],
  current?: string,
  fromCover?: HandColors | null,
): SelectOption[] {
  const options: SelectOption[] = [
    fromCover
      ? { value: "auto", label: EN.wizard.map.colorsCover, swatches: [fromCover.left, fromCover.right] }
      : { value: "auto", label: EN.wizard.map.colorsAuto, short: EN.wizard.map.ornamentsAuto },
    {
      value: "default",
      label: EN.wizard.map.colorsDefault,
      short: EN.wizard.map.colorsDefaultShort,
    },
  ];
  for (const p of palettes ?? []) {
    if (options.some((o) => o.value === p.id)) continue;
    const swatches = [p.left, p.right].filter((c) => HEX_COLOR.test(c));
    options.push({
      value: p.id,
      label: p.label,
      ...(swatches.length === 2 ? { swatches } : {}),
    });
  }
  const own = parseCustom(current);
  if (own) {
    options.push({ value: current!, label: EN.wizard.map.colorsOwn, swatches: [own.left, own.right] });
  }
  if (current && !options.some((o) => o.value === current)) {
    options.push({ value: current, label: current });
  }
  return options;
}

export function colorsLabel(id: string, palettes?: ColorPalette[]): string {
  return colorOptions(palettes, id).find((o) => o.value === id)?.label ?? id;
}
