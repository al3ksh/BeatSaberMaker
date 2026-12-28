import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { queryWindow } from "../parser";
import {
  MOVE_IN_S,
  approachZ,
  jumpProgress,
  jumpY,
  turnProgress,
} from "../motion";
import type { ViewerChain, ViewerNote } from "../types";
import {
  NOTE_SIZE,
  cutDirectionAngleRad,
  gridX,
  gridY,
  isDotDirection,
} from "../geometry";
import {
  CUT_EFFECT_DURATION_S,
  computeSpawnFade,
  cutEffectProgress,
  isHitObjectVisible,
} from "../visibility";
import { createMirroredNoteMaterial } from "../stage/shaders";
import { createSoftGlowTexture } from "../textures";
import { ARROW_TINT_DARK, ARROW_TINT_LIGHT, RIM_COLOR, RIM_SCALE, type HandColors } from "../colors";

const MAX_NOTE_INSTANCES = 512;
const MAX_CUT_HALVES = 256;
const MAX_CUT_FLASHES = 256;
const MAX_CUT_SPARKS = 512;
const SPARKS_PER_CUT = 4;
const HALF_OFFSET = NOTE_SIZE / 4;
const WHITE = new THREE.Color(1, 1, 1);

/** Deterministic per-note pseudo-random in [0, 1): same note always breaks the same way, neighbours differ. */
function noteRand(timeS: number, x: number, y: number, k: number): number {
  const v = Math.sin(timeS * 12.9898 + x * 78.233 + y * 37.719 + k * 4.581) * 43758.5453;
  return v - Math.floor(v);
}

function createArrowGeometry(): THREE.BufferGeometry {
  // Wide flat triangle on the side the saber enters, pointing +Y (the cut direction)
  const S = NOTE_SIZE;
  const shape = new THREE.Shape();
  shape.moveTo(-0.37 * S, -0.38 * S);
  shape.lineTo(0.37 * S, -0.38 * S);
  shape.lineTo(0.37 * S, -0.3 * S);
  shape.lineTo(0, -0.04 * S);
  shape.lineTo(-0.37 * S, -0.3 * S);
  shape.closePath();
  return new THREE.ShapeGeometry(shape);
}

export interface NotesLayerProps {
  notes: readonly ViewerNote[];
  chains: readonly ViewerChain[];
  startLayers: ReadonlyMap<object, number>;
  hands: readonly [HandColors, HandColors];
  njs: number;
  halfJumpDurationSec: number;
  /** Half width of the mirror floor. */
  mirror: number;
  getTimeS: () => number;
}

export function NotesLayer({
  notes,
  chains,
  startLayers,
  hands,
  njs,
  halfJumpDurationSec,
  mirror,
  getTimeS,
}: NotesLayerProps) {
  const bodyMeshRef = useRef<THREE.InstancedMesh>(null);
  const imageMeshRef = useRef<THREE.InstancedMesh>(null);
  const rimMeshRef = useRef<THREE.InstancedMesh>(null);
  const arrowMeshRef = useRef<THREE.InstancedMesh>(null);
  const dotMeshRef = useRef<THREE.InstancedMesh>(null);
  const cutHalfMeshRef = useRef<THREE.InstancedMesh>(null);
  const cutFlashMeshRef = useRef<THREE.InstancedMesh>(null);
  const cutFaceMeshRef = useRef<THREE.InstancedMesh>(null);
  const cutSparkMeshRef = useRef<THREE.InstancedMesh>(null);

  const bodyGeo = useMemo(
    () => new RoundedBoxGeometry(NOTE_SIZE, NOTE_SIZE, NOTE_SIZE, 3, 0.055),
    [],
  );
  const arrowGeo = useMemo(() => createArrowGeometry(), []);
  const dotGeo = useMemo(() => new THREE.CircleGeometry(NOTE_SIZE * 0.13, 24), []);
  const cutHalfGeo = useMemo(
    () =>
      new RoundedBoxGeometry(NOTE_SIZE * 0.5, NOTE_SIZE, NOTE_SIZE, 2, 0.03),
    [],
  );
  const cutFaceGeo = useMemo(() => new THREE.PlaneGeometry(NOTE_SIZE * 0.84, NOTE_SIZE * 0.84), []);
  const cutFlashGeo = useMemo(() => new THREE.PlaneGeometry(0.62, 0.62), []);
  const cutSparkGeo = useMemo(() => new THREE.BoxGeometry(0.016, 0.09, 0.016), []);
  const imageGeo = useMemo(() => new THREE.PlaneGeometry(2, 2), []);
  const imageMat = useMemo(() => createMirroredNoteMaterial(), []);
  const glowTex = useMemo(() => createSoftGlowTexture(), []);

  // Before the first frame: the image's shader needs the colours of the instances.
  useLayoutEffect(() => {
    const dummyColor = new THREE.Color(1, 1, 1);
    for (const ref of [bodyMeshRef, arrowMeshRef, dotMeshRef, cutHalfMeshRef, cutFaceMeshRef, cutFlashMeshRef, cutSparkMeshRef]) {
      const mesh = ref.current;
      if (mesh && !mesh.instanceColor) {
        mesh.setColorAt(0, dummyColor);
        mesh.count = 0;
      }
    }
    // the image in the floor is the same set of blocks, drawn a second time
    const image = imageMeshRef.current;
    const body = bodyMeshRef.current;
    if (image && body) {
      image.instanceMatrix = body.instanceMatrix;
      image.instanceColor = body.instanceColor;
    }
  }, []);

  useEffect(() => {
    return () => {
      imageMat.dispose();
      imageGeo.dispose();
      bodyGeo.dispose();
      arrowGeo.dispose();
      dotGeo.dispose();
      cutHalfGeo.dispose();
      cutFaceGeo.dispose();
      cutFlashGeo.dispose();
      cutSparkGeo.dispose();
      glowTex.dispose();
    };
  }, [bodyGeo, arrowGeo, dotGeo, cutHalfGeo, cutFaceGeo, cutFlashGeo, cutSparkGeo, glowTex, imageGeo, imageMat]);

  const dummy = useMemo(() => {
    const o = new THREE.Object3D();
    // Z then local Y: lets cut halves "open like a book" around the cut line
    o.rotation.order = "ZYX";
    return o;
  }, []);
  const faceLocal = useMemo(() => new THREE.Matrix4(), []);
  const faceWorld = useMemo(() => new THREE.Matrix4(), []);
  const chainHeads = useMemo(
    () => new Set(chains.map((c) => `${c.beat}:${c.x}:${c.y}:${c.color}`)),
    [chains],
  );
  const tmpColor = useMemo(() => new THREE.Color(), []);

  useFrame(() => {
    const bodyMesh = bodyMeshRef.current;
    const arrowMesh = arrowMeshRef.current;
    const dotMesh = dotMeshRef.current;
    const cutHalfMesh = cutHalfMeshRef.current;
    const cutFlashMesh = cutFlashMeshRef.current;
    const cutFaceMesh = cutFaceMeshRef.current;
    const cutSparkMesh = cutSparkMeshRef.current;
    if (!bodyMesh || !arrowMesh || !dotMesh) return;

    const t = getTimeS();
    const lead = halfJumpDurationSec + MOVE_IN_S;
    const visible = queryWindow(notes, t - CUT_EFFECT_DURATION_S, t + lead);

    let bodyCount = 0;
    let rimCount = 0;
    let arrowCount = 0;
    let dotCount = 0;
    let halfCount = 0;
    let flashCount = 0;
    let faceCount = 0;
    let sparkCount = 0;

    const faceOffset = NOTE_SIZE / 2 + 0.0025;

    for (let i = 0; i < visible.length; i += 1) {
      const note = visible[i];
      const wx = gridX(note.x);
      const wy = gridY(note.y);
      const rotZ = cutDirectionAngleRad(note.direction, note.angleOffset);
      const hand = hands[note.color];
      const handColor = hand.body;
      const glowColor = hand.glow;
      const arrowTint = hand.bright ? ARROW_TINT_DARK : ARROW_TINT_LIGHT;

      if (isHitObjectVisible(note.timeS, t, lead)) {
        if (bodyCount >= MAX_NOTE_INSTANCES) continue;
        const timeToHit = note.timeS - t;
        const progress = jumpProgress(timeToHit, halfJumpDurationSec);
        const turn = turnProgress(progress);
        // the shortest way round from upright
        const target = Math.atan2(Math.sin(rotZ), Math.cos(rotZ));
        const scale = 0.2 + 0.8 * computeSpawnFade(t, note.timeS, lead, 0.1);
        const head = chainHeads.has(`${note.beat}:${note.x}:${note.y}:${note.color}`);
        // a chain's head is a shortened block, pushed away from its links
        const shift = head ? -NOTE_SIZE * 0.14 : 0;

        dummy.position.set(
          wx - Math.sin(rotZ) * shift,
          jumpY(wy, progress, startLayers.get(note) ?? 0) + Math.cos(rotZ) * shift,
          approachZ(timeToHit, halfJumpDurationSec, njs),
        );
        dummy.rotation.set(0, 0, target * turn);
        dummy.scale.set(scale, head ? scale * 0.72 : scale, scale);
        dummy.updateMatrix();

        bodyMesh.setMatrixAt(bodyCount, dummy.matrix);
        bodyMesh.setColorAt(bodyCount, handColor);
        bodyCount += 1;

        // The arrow or dot sits on the front face and turns with the block
        faceLocal.makeTranslation(0, 0, faceOffset);
        faceWorld.multiplyMatrices(dummy.matrix, faceLocal);
        const faceTarget = isDotDirection(note.direction) ? dotMesh : arrowMesh;
        const faceIndex = isDotDirection(note.direction) ? dotCount++ : arrowCount++;
        faceTarget.setMatrixAt(faceIndex, faceWorld);
        faceTarget.setColorAt(faceIndex, arrowTint);

        // Near-black blocks would vanish on the dark stage: draw a light edge around them
        const rimMesh = rimMeshRef.current;
        if (rimMesh && hand.dark) {
          dummy.scale.multiplyScalar(RIM_SCALE);
          dummy.updateMatrix();
          rimMesh.setMatrixAt(rimCount, dummy.matrix);
          rimCount += 1;
        }
        continue;
      }

      // Hit cut effect: short, and every note breaks a little differently
      const p = cutEffectProgress(note.timeS, t, CUT_EFFECT_DURATION_S);
      if (p === null) continue;

      const r0 = noteRand(note.timeS, note.x, note.y, 0);
      const r1 = noteRand(note.timeS, note.x, note.y, 1);
      const r2 = noteRand(note.timeS, note.x, note.y, 2);
      const r3 = noteRand(note.timeS, note.x, note.y, 3);
      const r4 = noteRand(note.timeS, note.x, note.y, 4);
      const r5 = noteRand(note.timeS, note.x, note.y, 5);

      // Real swings are never perfectly on the arrow; dots get any angle
      const cutRot = isDotDirection(note.direction)
        ? r0 * Math.PI * 2
        : rotZ + (r0 - 0.5) * 0.6;

      const easeOut = 1 - (1 - p) * (1 - p);
      const fadeOut = (1 - p) * (1 - p);
      const perpX = Math.cos(cutRot);
      const perpY = Math.sin(cutRot);
      const cutX = -perpY;
      const cutY = perpX;

      // Two halves: split along the cut line, fly apart with per-note speed, tumble and drop
      if (cutHalfMesh && halfCount + 1 < MAX_CUT_HALVES) {
        // whole halves fly off; gone before they cover the next blocks
        const shrink = Math.max(0.01, 0.94 * (1 - Math.max(0, (p - 0.2) / 0.8) ** 1.7));
        const fall = (0.35 + r1 * 0.35) * p * p;
        const zCut = -0.02 - easeOut * (0.06 + r2 * 0.16);
        // Whole-note drift along the swing direction
        const drift = (r3 - 0.5) * 0.14 * easeOut;
        for (let side = -1; side <= 1; side += 2) {
          const rs = side < 0 ? r4 : r5;
          const open = 0.01 + easeOut * (0.3 + rs * 0.25);
          const off = (HALF_OFFSET + open) * side;
          dummy.position.set(
            wx + perpX * off + cutX * drift,
            wy + perpY * off + cutY * drift - fall,
            zCut,
          );
          dummy.rotation.set(
            (rs - 0.5) * 0.7 * easeOut,
            side * (0.15 + rs * 0.25) * easeOut,
            cutRot - side * (0.05 + r1 * 0.12) * easeOut,
          );
          dummy.scale.setScalar(shrink);
          dummy.updateMatrix();
          cutHalfMesh.setMatrixAt(halfCount, dummy.matrix);
          cutHalfMesh.setColorAt(halfCount, handColor);
          halfCount += 1;

          // Glowing exposed cut face on the inner side of each half
          if (cutFaceMesh) {
            faceLocal.makeRotationY((-side * Math.PI) / 2);
            faceLocal.setPosition(-side * (HALF_OFFSET + 0.003), 0, 0);
            faceWorld.multiplyMatrices(dummy.matrix, faceLocal);
            cutFaceMesh.setMatrixAt(faceCount, faceWorld);
            tmpColor.copy(glowColor).lerp(WHITE, 0.25 * (1 - p)).multiplyScalar(0.2 + 0.95 * fadeOut);
            cutFaceMesh.setColorAt(faceCount, tmpColor);
            faceCount += 1;
          }
        }
      }

      if (cutFlashMesh && flashCount + 1 < MAX_CUT_FLASHES) {
        // Thin slash streak along the cut direction
        dummy.position.set(wx, wy, -0.01);
        dummy.rotation.set(0, 0, cutRot);
        dummy.scale.set(0.14 * (1 - p * 0.6), 0.8 + easeOut * (1.1 + r2 * 0.8), 1);
        dummy.updateMatrix();
        cutFlashMesh.setMatrixAt(flashCount, dummy.matrix);
        tmpColor.copy(glowColor).lerp(WHITE, 0.35).multiplyScalar(fadeOut * 1.2);
        cutFlashMesh.setColorAt(flashCount, tmpColor);
        flashCount += 1;

        // Small soft bloom at the impact point
        dummy.scale.setScalar(0.5 + easeOut * 0.4);
        dummy.updateMatrix();
        cutFlashMesh.setMatrixAt(flashCount, dummy.matrix);
        tmpColor.copy(glowColor).multiplyScalar(fadeOut * 0.35);
        cutFlashMesh.setColorAt(flashCount, tmpColor);
        flashCount += 1;
      }

      if (cutSparkMesh && sparkCount + SPARKS_PER_CUT <= MAX_CUT_SPARKS) {
        // A few sparks thrown out sideways from the cut line, scattered per note
        for (let k = 0; k < SPARKS_PER_CUT; k += 1) {
          const rk = noteRand(note.timeS, note.x, note.y, 10 + k);
          const side = k % 2 === 0 ? 1 : -1;
          const along = (rk - 0.35) * 1.4;
          const dx = perpX * side + cutX * along;
          const dy = perpY * side + cutY * along;
          const len = Math.hypot(dx, dy);
          const dist = 0.08 + easeOut * (0.22 + rk * 0.26);
          dummy.position.set(
            wx + (dx / len) * dist,
            wy + (dy / len) * dist - 0.12 * p * p,
            -0.02 - easeOut * 0.08,
          );
          dummy.rotation.set(0, 0, Math.atan2(dy, dx) - Math.PI / 2);
          dummy.scale.set(1 - p, 1.2 * (1 - p), 1 - p);
          dummy.updateMatrix();
          cutSparkMesh.setMatrixAt(sparkCount, dummy.matrix);
          tmpColor.copy(glowColor).lerp(WHITE, 0.2).multiplyScalar(fadeOut * 1.5);
          cutSparkMesh.setColorAt(sparkCount, tmpColor);
          sparkCount += 1;
        }
      }
    }

    bodyMesh.count = bodyCount;
    bodyMesh.instanceMatrix.needsUpdate = true;
    if (bodyMesh.instanceColor) bodyMesh.instanceColor.needsUpdate = true;

    if (imageMeshRef.current) imageMeshRef.current.count = bodyCount;
    imageMat.uniforms.uMirrorHalf.value = mirror;

    arrowMesh.count = arrowCount;
    arrowMesh.instanceMatrix.needsUpdate = true;
    if (arrowMesh.instanceColor) arrowMesh.instanceColor.needsUpdate = true;

    const rimMesh = rimMeshRef.current;
    if (rimMesh) {
      rimMesh.count = rimCount;
      rimMesh.instanceMatrix.needsUpdate = true;
    }

    dotMesh.count = dotCount;
    dotMesh.instanceMatrix.needsUpdate = true;
    if (dotMesh.instanceColor) dotMesh.instanceColor.needsUpdate = true;

    if (cutHalfMesh) {
      cutHalfMesh.count = halfCount;
      cutHalfMesh.instanceMatrix.needsUpdate = true;
      if (cutHalfMesh.instanceColor) cutHalfMesh.instanceColor.needsUpdate = true;
    }

    if (cutFaceMesh) {
      cutFaceMesh.count = faceCount;
      cutFaceMesh.instanceMatrix.needsUpdate = true;
      if (cutFaceMesh.instanceColor) cutFaceMesh.instanceColor.needsUpdate = true;
    }

    if (cutFlashMesh) {
      cutFlashMesh.count = flashCount;
      cutFlashMesh.instanceMatrix.needsUpdate = true;
      if (cutFlashMesh.instanceColor) cutFlashMesh.instanceColor.needsUpdate = true;
    }

    if (cutSparkMesh) {
      cutSparkMesh.count = sparkCount;
      cutSparkMesh.instanceMatrix.needsUpdate = true;
      if (cutSparkMesh.instanceColor) cutSparkMesh.instanceColor.needsUpdate = true;
    }
  });

  return (
    <group>
      <instancedMesh
        ref={imageMeshRef}
        args={[imageGeo, imageMat, MAX_NOTE_INSTANCES]}
        count={0}
        frustumCulled={false}
        renderOrder={1}
      />
      <instancedMesh
        ref={bodyMeshRef}
        args={[bodyGeo, undefined, MAX_NOTE_INSTANCES]}
        frustumCulled={false}
      >
        <meshPhysicalMaterial
          roughness={0.34}
          metalness={0.08}
          clearcoat={0.6}
          clearcoatRoughness={0.2}
          envMapIntensity={0.75}
        />
      </instancedMesh>

      <instancedMesh
        ref={rimMeshRef}
        args={[bodyGeo, undefined, MAX_NOTE_INSTANCES]}
        count={0}
        frustumCulled={false}
      >
        <meshBasicMaterial color={RIM_COLOR} side={THREE.BackSide} />
      </instancedMesh>

      <instancedMesh
        ref={arrowMeshRef}
        args={[arrowGeo, undefined, MAX_NOTE_INSTANCES]}
        frustumCulled={false}
      >
        <meshBasicMaterial color={[1.3, 1.3, 1.34]} toneMapped={false} />
      </instancedMesh>

      <instancedMesh
        ref={dotMeshRef}
        args={[dotGeo, undefined, MAX_NOTE_INSTANCES]}
        frustumCulled={false}
      >
        <meshBasicMaterial color={[1.3, 1.3, 1.34]} toneMapped={false} />
      </instancedMesh>

      <instancedMesh
        ref={cutHalfMeshRef}
        args={[cutHalfGeo, undefined, MAX_CUT_HALVES]}
        frustumCulled={false}
      >
        <meshPhysicalMaterial
          roughness={0.34}
          metalness={0.08}
          clearcoat={0.6}
          clearcoatRoughness={0.2}
          envMapIntensity={0.75}
        />
      </instancedMesh>

      <instancedMesh
        ref={cutFaceMeshRef}
        args={[cutFaceGeo, undefined, MAX_CUT_HALVES]}
        frustumCulled={false}
      >
        <meshBasicMaterial color="#ffffff" toneMapped={false} side={THREE.DoubleSide} />
      </instancedMesh>

      <instancedMesh
        ref={cutFlashMeshRef}
        args={[cutFlashGeo, undefined, MAX_CUT_FLASHES]}
        frustumCulled={false}
      >
        <meshBasicMaterial
          color="#ffffff"
          map={glowTex}
          transparent
          opacity={0.9}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
          toneMapped={false}
          side={THREE.DoubleSide}
        />
      </instancedMesh>

      <instancedMesh
        ref={cutSparkMeshRef}
        args={[cutSparkGeo, undefined, MAX_CUT_SPARKS]}
        frustumCulled={false}
      >
        <meshBasicMaterial
          color="#ffffff"
          transparent
          opacity={0.95}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
          toneMapped={false}
        />
      </instancedMesh>
    </group>
  );
}
