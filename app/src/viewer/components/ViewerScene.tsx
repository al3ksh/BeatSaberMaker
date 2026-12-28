import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Environment, Lightformer } from "@react-three/drei";
import { Bloom, EffectComposer, Vignette } from "@react-three/postprocessing";
import type { MapColors } from "../../types";
import type { ParsedDifficultyData } from "../types";
import { resolveViewerColors } from "../colors";
import { jumpStartLayers } from "../motion";
import { CAMERA_PRESETS, type CameraPreset } from "../geometry";
import type { ViewerQualityMode } from "../viewerPrefs";
import { FreeCamera } from "./FreeCamera";
import { NotesLayer } from "./NotesLayer";
import { WallsAndBombsLayer } from "./WallsAndBombsLayer";
import { ArcsAndChainsLayer } from "./ArcsAndChainsLayer";
import { buildStage } from "../stage/stages";
import { StageView } from "./StageView";
import * as THREE from "three";

/**
 * three ignores material.envMapIntensity when the env comes from scene.environment (it uses
 * scene.environmentIntensity instead). Binding the scene env onto each lit material explicitly makes
 * the per-material envMapIntensity values (dark matte decks vs glossy notes) actually take effect.
 */
function EnvMapIntensityBridge() {
  const frameRef = useRef(0);
  useFrame(({ scene }) => {
    frameRef.current += 1;
    const env = scene.environment;
    if (!env || frameRef.current % 20 !== 1) return;
    scene.traverse((obj) => {
      const mat = (obj as THREE.Mesh).material;
      if (!mat || Array.isArray(mat)) return;
      if (mat instanceof THREE.MeshStandardMaterial && mat.envMap !== env) {
        mat.envMap = env;
        mat.needsUpdate = true;
      }
    });
  });
  return null;
}

function FpsProbe() {
  const framesRef = useRef(0);
  const lastSampleRef = useRef(performance.now());

  useFrame(() => {
    framesRef.current += 1;
    const now = performance.now();
    const dt = now - lastSampleRef.current;
    if (dt >= 500) {
      const fps = Math.round((framesRef.current * 1000) / dt);
      (window as unknown as { __bsmViewerFps?: number }).__bsmViewerFps = fps;
      framesRef.current = 0;
      lastSampleRef.current = now;
    }
  });

  return null;
}

export interface ViewerSceneProps {
  difficulty: ParsedDifficultyData;
  colors?: MapColors;
  /** The game background the map asks for. */
  environment?: string;
  njs: number;
  halfJumpDurationSec: number;
  cameraPreset: CameraPreset;
  /** Bumped to put the camera back on the preset. */
  cameraReset: number;
  qualityMode: ViewerQualityMode;
  getTimeS: () => number;
  children?: React.ReactNode;
}

export function ViewerScene({
  difficulty,
  colors,
  environment,
  njs,
  halfJumpDurationSec,
  cameraPreset,
  cameraReset,
  qualityMode,
  getTimeS,
  children,
}: ViewerSceneProps) {
  const initialCam = CAMERA_PRESETS[cameraPreset];
  const startLayers = useMemo(
    () => jumpStartLayers([...difficulty.notes, ...difficulty.bombs]),
    [difficulty],
  );
  const stage = useMemo(() => buildStage(environment), [environment]);
  const viewerColors = useMemo(() => resolveViewerColors(colors), [colors]);

  return (
    <Canvas
      dpr={[1, 2]}
      camera={{ position: initialCam.position, fov: initialCam.fov, near: 0.1, far: 200 }}
      gl={{ antialias: true, powerPreference: "high-performance" }}
      // no tone mapping, the same as inside the composer
      flat
      className="h-full w-full block bg-[#03040a]"
    >
      <color attach="background" args={["#03040a"]} />

      <ambientLight intensity={1.15} />
      <directionalLight position={[3.5, 9, 5]} intensity={1.15} color="#f1f5f9" />
      <directionalLight position={[-4, 5, -3]} intensity={0.45} color="#dbe4f0" />

      {/* Lightweight baked once-at-mount reflection environment for glossy blocks & floor */}
      <Environment resolution={64} frames={1}>
        <Lightformer
          form="rect"
          intensity={1.3}
          color="#e2e8f0"
          position={[0, 9, -4]}
          rotation={[Math.PI / 2, 0, 0]}
          scale={[8, 22, 1]}
        />
        <Lightformer
          form="rect"
          intensity={0.55}
          color="#cbd5e1"
          position={[-9, 5, -10]}
          rotation={[0, Math.PI / 2, 0]}
          scale={[22, 4, 1]}
        />
        <Lightformer
          form="rect"
          intensity={0.55}
          color="#cbd5e1"
          position={[9, 5, -10]}
          rotation={[0, -Math.PI / 2, 0]}
          scale={[22, 4, 1]}
        />
      </Environment>

      <FpsProbe />
      <EnvMapIntensityBridge />
      <FreeCamera preset={cameraPreset} resetKey={cameraReset} />
      <StageView
        stage={stage}
        lightEvents={difficulty.lightEvents}
        colors={viewerColors.lights}
        hands={viewerColors.hands}
        cameraPreset={cameraPreset}
        getTimeS={getTimeS}
      />
      <NotesLayer
        notes={difficulty.notes}
        chains={difficulty.chains}
        startLayers={startLayers}
        hands={viewerColors.hands}
        njs={njs}
        halfJumpDurationSec={halfJumpDurationSec}
        mirror={stage.mirror}
        getTimeS={getTimeS}
      />
      <WallsAndBombsLayer
        bombs={difficulty.bombs}
        obstacles={difficulty.obstacles}
        obstacleColor={viewerColors.obstacle}
        startLayers={startLayers}
        njs={njs}
        halfJumpDurationSec={halfJumpDurationSec}
        getTimeS={getTimeS}
      />
      <ArcsAndChainsLayer
        arcs={difficulty.arcs}
        chains={difficulty.chains}
        hands={viewerColors.hands}
        njs={njs}
        halfJumpDurationSec={halfJumpDurationSec}
        getTimeS={getTimeS}
      />

      {/* switched off instead of removed: a removed composer never frees its buffers */}
      <EffectComposer multisampling={4} enabled={qualityMode === "high"}>
        <Bloom
          mipmapBlur
          luminanceThreshold={0.85}
          luminanceSmoothing={0.3}
          intensity={0.7}
          radius={0.62}
        />
        <Vignette eskil={false} offset={0.3} darkness={0.55} />
      </EffectComposer>

      {children}
    </Canvas>
  );
}
