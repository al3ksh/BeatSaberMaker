import {
  Clock,
  Dices,
  ImagePlus,
  Lightbulb,
  Mountain,
  Palette,
  RefreshCw,
  Shapes,
  SlidersHorizontal,
  UserRound,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type React from "react";
import { ENVIRONMENT_LABELS_EN, EN, environmentLabel } from "../../i18n/en";
import { backgroundPicture } from "../../lib/backgroundPictures";
import { type HandColors, customColors, parseCustom, tooAlike } from "../../lib/coverColors";
import { OWN_COLORS, colorOptions } from "../../lib/mapColors";
import { DEFAULT_LEVELS, PACK_DEFAULT_CONFIG } from "../../lib/mapConfig";
import { POP, calm, move } from "../../lib/motion";
import { newerGame } from "../../lib/games";
import type { ColorPalette, Games, MapGenerationConfig } from "../../types";
import { NoteIcon, WallIcon } from "../icons";
import { DEFAULT_COLORS, formatDuration, mapColors, titleSize } from "../layout";
import { Select } from "../ui/primitives";
import { ALL_RANKS, LevelTiles } from "./LevelTiles";
import type { SongDraft } from "./StepSong";

export { PACK_DEFAULT_CONFIG };

const M = EN.wizard.map;
const S = EN.wizard.song;

export interface StepMapProps {
  config: MapGenerationConfig;
  isRegenerate: boolean;
  isSubmitting?: boolean;
  /** The environments the engine offers. */
  environments?: string[];
  palettes?: ColorPalette[];
  /** The copies of the game, to leave out what the chosen one cannot do. */
  games?: Games;
  onUseGame?: (customLevels: string) => void;
  /** What Auto means for this song. */
  fromCover?: HandColors | null;
  song: SongDraft;
  /** Maps in the queue before this one. */
  queued?: number;
  /** What a new map waits for first, instead of the queue. */
  waitsFor?: string | null;
  error?: string | null;
  onChange: (next: MapGenerationConfig) => void;
  onSongChange: (next: SongDraft) => void;
  onGenerate: () => void;
}

/** A value from 0 to 3 as three lamps; each click turns it up, after 3 it starts over. */
function Dial({
  icon,
  label,
  value,
  auto,
  onChange,
}: {
  icon: React.ReactNode;
  label: string;
  value: number | null;
  /** Null is a value too: the engine chooses. */
  auto?: boolean;
  onChange: (next: number | null) => void;
}) {
  const ref = useRef<HTMLButtonElement>(null);
  const next = value === null ? 0 : value < 3 ? value + 1 : auto ? null : 0;
  return (
    <button
      ref={ref}
      type="button"
      className="opt"
      title={M.dialHint}
      aria-label={`${label}: ${value ?? M.ornamentsAuto}`}
      onClick={() => {
        onChange(next);
        requestAnimationFrame(() =>
          ref.current?.querySelectorAll(".pips .on, .auto").forEach((lamp, i) =>
            move(lamp, [{ transform: "scale(.2)" }, { transform: "none" }], 280, {
              delay: i * 45,
              easing: POP,
            }),
          ),
        );
      }}
    >
      {icon}
      <span>
        <small>{label}</small>
        {value === null ? (
          <b className="auto">{M.ornamentsAuto}</b>
        ) : (
          <i className="pips">
            {[1, 2, 3].map((n) => (
              <i key={n} className={n <= value ? "on" : undefined} />
            ))}
          </i>
        )}
      </span>
    </button>
  );
}

/** Two halves of the button fly apart, as if a saber went through it. */
function cutButton(button: HTMLElement) {
  if (calm()) return;
  const r = button.getBoundingClientRect();
  for (const side of [-1, 1]) {
    const half = button.cloneNode(true) as HTMLElement;
    Object.assign(half.style, {
      position: "fixed",
      left: `${r.left}px`,
      top: `${r.top}px`,
      width: `${r.width}px`,
      height: `${r.height}px`,
      margin: "0",
      zIndex: "30",
      pointerEvents: "none",
      clipPath:
        side < 0 ? "polygon(0 0,56% 0,44% 100%,0 100%)" : "polygon(56% 0,100% 0,100% 100%,44% 100%)",
    });
    half.setAttribute("aria-hidden", "true");
    button.closest(".shell")?.append(half);
    half.animate(
      [
        { transform: "none", opacity: 1 },
        { transform: `translate(${side * 46}px,${26 - side * 6}px) rotate(${side * 9}deg)`, opacity: 0 },
      ],
      { duration: 420, easing: "cubic-bezier(.2,.7,.4,1)" },
    ).onfinish = () => half.remove();
  }
}

/** Everything about the chosen song: its name, the levels and how the map should look. */
export function StepMap({
  config,
  isRegenerate,
  isSubmitting = false,
  environments = [],
  palettes,
  games,
  onUseGame,
  fromCover,
  song,
  queued = 0,
  waitsFor,
  error,
  onChange,
  onSongChange,
  onGenerate,
}: StepMapProps) {
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [levelNotice, setLevelNotice] = useState(false);
  const advanced = useRef<HTMLDivElement>(null);
  const [wallNotice, setWallNotice] = useState(false);
  const game = games?.current ?? null;
  const wallBlocked = game !== null && !game.noodle;
  const wallArt = !wallBlocked && (config.wallArt ?? false);
  const newer = games && newerGame(games);
  /** The version says it; two copies of one version need their names. */
  const sameVersion = newer?.version === game?.version;
  const gameTitle = (of: { name: string; version: string | null }) =>
    sameVersion ? of.name : (of.version ?? of.name);
  const lacks = (key: string) =>
    key !== "auto" && game?.environments ? !game.environments.includes(key.toLowerCase()) : false;
  const single = config.nps !== null;
  const selected = single ? [] : (config.levels ?? DEFAULT_LEVELS);
  const auto = (config.colors ?? "auto") === "auto";
  const colors = mapColors(null, auto && fromCover ? customColors(fromCover) : config.colors, palettes);
  const own = parseCustom(config.colors);
  const setOwn = (next: HandColors) => onChange({ ...config, colors: customColors(next) });

  /** Your own colours start from the ones the map would have had. */
  function pickOwn() {
    const chosen = palettes?.find((p) => p.id === config.colors);
    setOwn((auto && fromCover) || (chosen && { left: chosen.left, right: chosen.right }) || DEFAULT_COLORS);
  }

  useEffect(() => {
    if (!showAdvanced) return;
    const close = (e: MouseEvent | KeyboardEvent) => {
      const outside = e instanceof MouseEvent && !advanced.current?.contains(e.target as Node);
      if (outside || (e instanceof KeyboardEvent && e.key === "Escape")) setShowAdvanced(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", close);
    };
  }, [showAdvanced]);

  function toggleLevel(rank: string): boolean {
    const has = selected.includes(rank);
    if (has && selected.length <= 1) {
      setLevelNotice(true);
      return false;
    }
    setLevelNotice(false);
    const levels = has
      ? selected.filter((r) => r !== rank)
      : ALL_RANKS.filter((r) => r === rank || selected.includes(r));
    onChange({ ...config, levels, nps: null });
    return true;
  }

  async function pickCover() {
    const picked = await window.bsm.pickCoverImage?.();
    if (picked) onSongChange({ ...song, coverPath: picked.path, thumbnailUrl: picked.dataUrl });
  }

  const environmentOptions = Array.from(
    new Set(["auto", ...environments, config.environment]),
  ).map((key) => ({
    value: key,
    label: ENVIRONMENT_LABELS_EN[key] ?? environmentLabel(key),
    picture: backgroundPicture(key),
    ...(lacks(key) ? { disabled: M.notInGame(game!.version ?? game!.name) } : {}),
    ...(key === "auto" ? { short: M.ornamentsAuto } : {}),
  }));

  const count = single ? 1 : selected.length;
  const summary = [M.levelCount(count), waitsFor || (queued > 0 && M.startsAfter(queued))].filter(Boolean).join(", ");

  return (
    <>
      <textarea
        className="name"
        rows={1}
        aria-label={S.titleLabel}
        title={S.editHint}
        spellCheck={false}
        style={{ fontSize: titleSize(song.title) }}
        value={song.title}
        onChange={(e) => onSongChange({ ...song, title: e.target.value.replace(/\n/g, " ") })}
        onKeyDown={(e) => e.key === "Enter" && (e.preventDefault(), e.currentTarget.blur())}
      />
      <div className="facts">
        <label>
          <UserRound />
          <input
            className="artist"
            aria-label={S.artistLabel}
            title={S.editHint}
            spellCheck={false}
            value={song.artist}
            onChange={(e) => onSongChange({ ...song, artist: e.target.value })}
          />
        </label>
        {formatDuration(song.durationS) && (
          <span>
            <Clock />
            {formatDuration(song.durationS)}
          </span>
        )}
        <button type="button" aria-label={S.coverLabel} title={S.pickCoverHint} onClick={pickCover}>
          <ImagePlus />
          {S.changeCover}
        </button>
        {song.coverPath && (
          <button
            type="button"
            onClick={() => onSongChange({ ...song, coverPath: null, thumbnailUrl: null })}
          >
            <X />
            {S.clearCoverLabel}
          </button>
        )}
      </div>

      <LevelTiles selected={selected} colors={colors} onToggle={toggleLevel} />
      {levelNotice && <p className="hint" role="status">{M.keepOneLevel}</p>}
      {single && <p className="hint">{M.singleDensityOn(config.nps!)}</p>}

      <div className="opts">
        <Select
          icon={<Mountain />}
          caption
          ariaLabel={M.environmentLabel}
          value={lacks(config.environment) ? "auto" : config.environment}
          options={environmentOptions}
          onChange={(environment) => onChange({ ...config, environment })}
        />
        <Select
          icon={<Palette />}
          caption
          ariaLabel={M.colorsLabel}
          value={config.colors ?? "auto"}
          options={[
            ...colorOptions(palettes, config.colors, fromCover),
            ...(own ? [] : [{ value: OWN_COLORS, label: M.colorsPick }]),
          ]}
          onChange={(next) => (next === OWN_COLORS ? pickOwn() : onChange({ ...config, colors: next }))}
        />
        <Dial
          icon={<WallIcon />}
          label={M.ornamentsLabel}
          auto
          value={config.ornaments}
          onChange={(ornaments) => onChange({ ...config, ornaments })}
        />
        <Dial
          icon={<Lightbulb />}
          label={M.lightsLabel}
          value={config.lights}
          onChange={(lights) => onChange({ ...config, lights: lights ?? 0 })}
        />
        <button
          type="button"
          className="opt"
          role="switch"
          aria-label={M.wallArtLabel}
          aria-checked={wallArt}
          aria-disabled={wallBlocked || undefined}
          title={wallBlocked ? M.wallArtBlocked : M.wallArtHint}
          onClick={() =>
            wallBlocked ? setWallNotice(true) : onChange({ ...config, wallArt: !config.wallArt })
          }
        >
          <Shapes />
          <span>
            <small>{M.wallArtLabel}</small>
            <b>{wallBlocked ? M.wallArtNeedsMod : wallArt ? M.wallArtOn : M.wallArtOff}</b>
          </span>
        </button>
      </div>
      {own && (
        <div className="hands">
          {(["left", "right"] as const).map((hand) => (
            <label key={hand}>
              <input
                type="color"
                value={own[hand]}
                onChange={(e) => setOwn({ ...own, [hand]: e.target.value })}
              />
              {hand === "left" ? M.colorLeft : M.colorRight}
            </label>
          ))}
          {tooAlike(own) && <p role="status">{M.colorsAlike}</p>}
        </div>
      )}
      {wallArt && <p className="hint" role="status">{M.wallArtHint}</p>}
      {wallBlocked && wallNotice && <p className="hint" role="status">{M.wallArtBlocked}</p>}
      {game && newer && (
        <p className="hint">
          {M.otherGame(gameTitle(game), gameTitle(newer))}{" "}
          <button type="button" className="link" onClick={() => onUseGame?.(newer.customLevels)}>
            {M.useGame(gameTitle(newer))}
          </button>
        </p>
      )}

      {error && <p className="error" role="alert">{error}</p>}
      <div className="go">
        <button
          type="button"
          className="btn pri big"
          disabled={isSubmitting || !song.title.trim()}
          onClick={(e) => {
            cutButton(e.currentTarget);
            onGenerate();
          }}
        >
          {isRegenerate ? <RefreshCw /> : <NoteIcon />}
          {isRegenerate ? M.queueRegenerate : M.generate}
        </button>
        <div className="more" ref={advanced}>
          <button
            type="button"
            className="opt square"
            aria-label={M.advanced}
            title={M.advanced}
            aria-expanded={showAdvanced}
            onClick={() => setShowAdvanced((v) => !v)}
          >
            <SlidersHorizontal />
          </button>
          <div className="pop" hidden={!showAdvanced}>
            <div className="set">
              <span>{M.densityLabel}</span>
              <div className="pick" role="group" aria-label={M.densityLabel}>
                <button
                  type="button"
                  aria-pressed={!single}
                  onClick={() =>
                    onChange({ ...config, nps: null, levels: config.levels ?? DEFAULT_LEVELS })
                  }
                >
                  {M.densityByLevel}
                </button>
                <button
                  type="button"
                  aria-pressed={single}
                  onClick={() => onChange({ ...config, nps: config.nps ?? 4, levels: null })}
                >
                  {M.densitySingle}
                </button>
              </div>
            </div>
            {single && (
              <label className="set">
                <span>{M.notesPerSecond(config.nps!)}</span>
                <input
                  type="range"
                  aria-label={M.npsLabel}
                  min={0.5}
                  max={12}
                  step={0.5}
                  value={config.nps!}
                  onChange={(e) => onChange({ ...config, nps: Number(e.target.value) })}
                />
              </label>
            )}
            <div className="set">
              <label htmlFor="bsm-seed-input">{M.seedLabel}</label>
              <span className="seed">
                <input
                  id="bsm-seed-input"
                  type="number"
                  value={config.seed}
                  onChange={(e) => onChange({ ...config, seed: Number(e.target.value) || 0 })}
                />
                <button
                  type="button"
                  className="mini"
                  aria-label={M.randomSeedButton}
                  title={M.randomSeedButton}
                  onClick={() =>
                    onChange({ ...config, seed: Math.floor(Math.random() * 2_000_000_000) + 1 })
                  }
                >
                  <Dices />
                </button>
              </span>
            </div>
          </div>
        </div>
        <small>{isRegenerate ? M.regenerateNotice : summary}</small>
      </div>
    </>
  );
}
