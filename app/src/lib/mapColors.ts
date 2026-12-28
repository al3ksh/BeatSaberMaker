import type { SelectOption } from "../components/ui/primitives";
import { EN } from "../i18n/en";
import type { ColorPalette } from "../types";

const HEX_COLOR = /^#[0-9a-f]{6}$/i;

/** Choices for the colour select; `current` stays listed even if the engine no longer offers it. */
export function colorOptions(palettes?: ColorPalette[], current?: string): SelectOption[] {
  const options: SelectOption[] = [
    { value: "auto", label: EN.wizard.map.colorsAuto, short: EN.wizard.map.ornamentsAuto },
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
  if (current && !options.some((o) => o.value === current)) {
    options.push({ value: current, label: current });
  }
  return options;
}

export function colorsLabel(id: string, palettes?: ColorPalette[]): string {
  return colorOptions(palettes, id).find((o) => o.value === id)?.label ?? id;
}
