import { useEffect, useState } from "react";
import { extractErrorCode, formatErrorEn } from "../../i18n/en";
import { PACK_DEFAULT_CONFIG, finalizeConfig } from "../../lib/mapConfig";
import type { ColorPalette, LibraryEntry, MapGenerationConfig } from "../../types";
import { StepMap } from "./StepMap";
import { EMPTY_SONG, SongDraft, StepSong } from "./StepSong";

const SEED_MAX = 2_000_000_000;

export interface WizardProps {
  regenerateTarget: LibraryEntry | null;
  /** Data URL of the target's cover. */
  regenerateCover?: string | null;
  environments?: string[];
  palettes?: ColorPalette[];
  /** Kept mounted while another tab is shown, so the search and the choices stay. */
  hidden?: boolean;
  latest?: LibraryEntry | null;
  onPreview?: (folder: string) => void;
  onClearRegenerate: () => void;
  onGoToQueue?: () => void;
}

export function Wizard({
  regenerateTarget,
  regenerateCover,
  environments,
  palettes,
  hidden,
  latest,
  onPreview,
  onClearRegenerate,
  onGoToQueue,
}: WizardProps) {
  const [step, setStep] = useState<1 | 2>(regenerateTarget ? 2 : 1);
  const [song, setSong] = useState<SongDraft>(EMPTY_SONG);
  const [config, setConfig] = useState<MapGenerationConfig>(PACK_DEFAULT_CONFIG);
  const [submitting, setSubmitting] = useState(false);
  const [enqueueError, setEnqueueError] = useState<string | null>(null);

  useEffect(() => {
    if (!regenerateTarget) {
      return;
    }
    setSong({
      sourceType: "cached",
      sourcePathOrUrl: regenerateTarget.audioCachePath,
      title: regenerateTarget.title,
      artist: regenerateTarget.artist,
      coverPath: regenerateTarget.coverCachePath,
      thumbnailUrl: regenerateCover ?? null,
    });
    setConfig({ ...regenerateTarget.config, styles: [] });
    setEnqueueError(null);
    setStep(2);
  }, [regenerateTarget]);

  async function handleEnqueue() {
    if (submitting) return;
    const sent = finalizeConfig(config);
    if (sent.seed <= 0) sent.seed = Math.floor(Math.random() * SEED_MAX) + 1;

    setSubmitting(true);
    setEnqueueError(null);

    try {
      await window.bsm.enqueueGeneration({
        sourceType: song.sourceType,
        sourcePathOrUrl: song.sourcePathOrUrl,
        title: song.title,
        artist: song.artist || "Unknown",
        coverPath: song.coverPath,
        thumbnailUrl: song.thumbnailUrl,
        config: sent,
        regenerateId: regenerateTarget?.id,
      });
      onClearRegenerate();
      setSong(EMPTY_SONG);
      setConfig(PACK_DEFAULT_CONFIG);
      setStep(1);
      onGoToQueue?.();
    } catch (err) {
      setEnqueueError(formatErrorEn(extractErrorCode(err)));
    } finally {
      setSubmitting(false);
    }
  }

  if (step === 1) {
    return (
      <StepSong
        latest={latest}
        onPreview={onPreview}
        song={song}
        hidden={hidden}
        onChange={setSong}
        onNext={() => {
          setEnqueueError(null);
          setStep(2);
        }}
      />
    );
  }

  return (
    <StepMap
      config={config}
      environments={environments}
      palettes={palettes}
      title={song.title}
      artist={song.artist}
      cover={song.thumbnailUrl}
      error={enqueueError}
      hidden={hidden}
      isRegenerate={Boolean(regenerateTarget)}
      isSubmitting={submitting}
      onChange={setConfig}
      onBack={() => {
        if (regenerateTarget) {
          onClearRegenerate();
        }
        setEnqueueError(null);
        setStep(1);
      }}
      onGenerate={() => {
        void handleEnqueue();
      }}
    />
  );
}
