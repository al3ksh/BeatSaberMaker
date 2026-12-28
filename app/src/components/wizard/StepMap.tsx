import { useState } from "react";
import { ENVIRONMENT_LABELS_EN, EN, RANK_LABELS_EN, environmentLabel } from "../../i18n/en";
import { EXAMPLE_NOTES } from "../../lib/exampleNotes";
import { colorOptions } from "../../lib/mapColors";
import { DEFAULT_LEVELS, PACK_DEFAULT_CONFIG } from "../../lib/mapConfig";
import type { ColorPalette, MapGenerationConfig } from "../../types";
import { Cover, Screen, useCanvas } from "../layout";
import { Select } from "../ui/primitives";

export { PACK_DEFAULT_CONFIG };

const ALL_RANKS = ["Easy", "Normal", "Hard", "Expert", "ExpertPlus"] as const;
const M = EN.wizard.map;

export interface StepMapProps {
  config: MapGenerationConfig;
  isRegenerate: boolean;
  isSubmitting?: boolean;
  /** The environments the engine offers. */
  environments?: string[];
  palettes?: ColorPalette[];
  title?: string;
  artist?: string;
  cover?: string | null;
  error?: string | null;
  hidden?: boolean;
  onChange: (next: MapGenerationConfig) => void;
  onBack: () => void;
  onGenerate: () => void;
}

/** Eight seconds of a real map: what this level feels like. */
function ExampleNotes({ rank }: { rank: string }) {
  const ref = useCanvas((g, w, h) => {
    for (const [time, hand, lane] of EXAMPLE_NOTES[rank].notes) {
      g.fillStyle = hand ? "#3f9ce2" : "#e2454c";
      g.beginPath();
      g.roundRect((time / 8) * (w - 9), (lane * (h - 7)) / 3, 7, 7, 1.5);
      g.fill();
    }
  });
  return <canvas ref={ref} className="strip" style={{ height: 30 }} aria-hidden="true" />;
}

function Options({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: Array<[value: string, label: string]>;
  onChange: (next: string) => void;
}) {
  return (
    <div className="opt" role="group" aria-label={label}>
      {options.map(([v, text]) => (
        <button key={v} type="button" aria-pressed={v === value} onClick={() => onChange(v)}>
          {text}
        </button>
      ))}
    </div>
  );
}

export function StepMap({
  config,
  isRegenerate,
  isSubmitting = false,
  environments = [],
  palettes,
  title = "",
  artist = "",
  cover,
  error,
  hidden,
  onChange,
  onBack,
  onGenerate,
}: StepMapProps) {
  const [showAdvanced, setShowAdvanced] = useState(config.nps !== null);
  const [levelNotice, setLevelNotice] = useState(false);
  const single = config.nps !== null;
  const selected = single ? [] : (config.levels ?? DEFAULT_LEVELS);

  function toggleLevel(rank: string) {
    const has = selected.includes(rank);
    if (has && selected.length <= 1) {
      setLevelNotice(true);
      return;
    }
    setLevelNotice(false);
    const levels = has
      ? selected.filter((r) => r !== rank)
      : ALL_RANKS.filter((r) => r === rank || selected.includes(r));
    onChange({ ...config, levels, nps: null });
  }

  const environmentKeys = Array.from(
    new Set(["auto", ...environments, config.environment]),
  );
  const environmentOptions = environmentKeys.map((key) => ({
    value: key,
    label: ENVIRONMENT_LABELS_EN[key] ?? environmentLabel(key),
  }));

  return (
    <Screen
      hidden={hidden}
      aside={
        <>
          <Cover src={cover} />
          <span className="t title">{title}</span>
          <span className="d">{artist}</span>
          <div className="end stack">
            {isRegenerate && <p className="d wrap">{M.regenerateNotice}</p>}
            {error && <p className="error" role="alert">{error}</p>}
            <div className="flex gap-2">
              <button type="button" className="btn" onClick={onBack}>
                {EN.common.back}
              </button>
              <button
                type="button"
                className="btn pri grow"
                onClick={onGenerate}
                disabled={isSubmitting}
              >
                {isRegenerate ? M.queueRegenerate : M.addToQueue}
              </button>
            </div>
          </div>
        </>
      }
    >
      <h1>{M.title}</h1>
      {ALL_RANKS.map((rank) => (
        <button
          key={rank}
          type="button"
          className="row lv"
          aria-pressed={selected.includes(rank)}
          onClick={() => toggleLevel(rank)}
        >
          <span className="box" aria-hidden="true" />
          <span className="t">{RANK_LABELS_EN[rank]}</span>
          <ExampleNotes rank={rank} />
          <span className="d text-right">{M.notesPerSecond(EXAMPLE_NOTES[rank].nps)}</span>
        </button>
      ))}
      {levelNotice && <p className="d" role="status">{M.keepOneLevel}</p>}
      {single && <p className="d">{M.singleDensityOn(config.nps!)}</p>}

      <div className="mt-5">
        <div className="set">
          <span>{M.ornamentsLabel}</span>
          <Options
            label={M.ornamentsLabel}
            value={config.ornaments === null ? "auto" : String(config.ornaments)}
            options={[["auto", M.ornamentsAuto], ["0", "0"], ["1", "1"], ["2", "2"], ["3", "3"]]}
            onChange={(v) => onChange({ ...config, ornaments: v === "auto" ? null : Number(v) })}
          />
        </div>
        <div className="set">
          <span>{M.lightsLabel}</span>
          <Options
            label={M.lightsLabel}
            value={String(config.lights)}
            options={[["0", "0"], ["1", "1"], ["2", "2"], ["3", "3"]]}
            onChange={(v) => onChange({ ...config, lights: Number(v) })}
          />
        </div>
        <div className="set">
          <span>{M.environmentLabel}</span>
          <Select
            ariaLabel={M.environmentLabel}
            value={config.environment}
            options={environmentOptions}
            onChange={(environment) => onChange({ ...config, environment })}
          />
        </div>
        <div className="set">
          <span>{M.colorsLabel}</span>
          <Select
            ariaLabel={M.colorsLabel}
            value={config.colors ?? "auto"}
            options={colorOptions(palettes, config.colors)}
            onChange={(colors) => onChange({ ...config, colors })}
          />
        </div>
        <div className="set">
          <button
            type="button"
            className="link col-span-2"
            aria-expanded={showAdvanced}
            onClick={() => setShowAdvanced((v) => !v)}
          >
            {M.advanced}
          </button>
        </div>
        <div hidden={!showAdvanced}>
          <div className="set">
            <span>{M.densityLabel}</span>
            <div className="flex flex-wrap items-center gap-x-4">
              <Options
                label={M.densityLabel}
                value={single ? "single" : "levels"}
                options={[["levels", M.densityByLevel], ["single", M.densitySingle]]}
                onChange={(v) =>
                  onChange(
                    v === "single"
                      ? { ...config, nps: config.nps ?? 4, levels: null }
                      : { ...config, nps: null, levels: config.levels ?? DEFAULT_LEVELS },
                  )
                }
              />
              {single && (
                <label className="flex items-center gap-3">
                  <input
                    type="range"
                    className="accent-[#f3f1f7]"
                    aria-label={M.npsLabel}
                    min={0.5}
                    max={12}
                    step={0.5}
                    value={config.nps!}
                    onChange={(e) => onChange({ ...config, nps: Number(e.target.value) })}
                  />
                  <span>{M.notesPerSecond(config.nps!)}</span>
                </label>
              )}
            </div>
          </div>
          <div className="set">
            <label htmlFor="bsm-seed-input" className="text-[color:var(--dim)]">
              {M.seedLabel}
            </label>
            <div className="flex items-center gap-4">
              <input
                id="bsm-seed-input"
                type="number"
                className="field !h-8 !w-40"
                value={config.seed}
                onChange={(e) => onChange({ ...config, seed: Number(e.target.value) || 0 })}
              />
              <button
                type="button"
                className="link"
                onClick={() =>
                  onChange({ ...config, seed: Math.floor(Math.random() * 2_000_000_000) + 1 })
                }
              >
                {M.randomSeedButton}
              </button>
            </div>
          </div>
          <div className="set">
            <span>{M.lightsLabel}</span>
            <label className="check" title={M.lightsRulesHint}>
              <input
                type="checkbox"
                checked={config.lightsRules}
                onChange={(e) => onChange({ ...config, lightsRules: e.target.checked })}
              />
              <span className="box" aria-hidden="true" />
              {M.lightsRules}
            </label>
          </div>
        </div>
      </div>
    </Screen>
  );
}
