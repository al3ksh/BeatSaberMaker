import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { BOMB_RADIUS, gridX, gridY } from "../geometry";
import { querySpanWindow, queryWindow } from "../parser";
import { MOVE_IN_S, approachZ, jumpProgress, jumpY } from "../motion";
import type { ViewerBomb, ViewerObstacle } from "../types";
import { computeSpawnFade, cutEffectProgress, isHitObjectVisible } from "../visibility";
import { createWallPose, prepareWalls, wallPose, type PreparedWall } from "../walls";
import { createSoftGlowTexture } from "../textures";
import type { WallColors } from "../colors";

const MAX_BOMBS = 256;
const MAX_BOMB_PUFFS = 64;
const MAX_WALLS = 768;
const BOMB_PUFF_DURATION_S = 0.16;

function createSpikyBombGeometry(radius: number): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const core = new THREE.IcosahedronGeometry(radius * 0.72, 1).toNonIndexed();
  core.deleteAttribute("uv");
  parts.push(core);

  // 12 evenly distributed icosahedral spike directions
  const phi = (1 + Math.sqrt(5)) / 2;
  const rawDirs: [number, number, number][] = [
    [-1, phi, 0],
    [1, phi, 0],
    [-1, -phi, 0],
    [1, -phi, 0],
    [0, -1, phi],
    [0, 1, phi],
    [0, -1, -phi],
    [0, 1, -phi],
    [phi, 0, -1],
    [phi, 0, 1],
    [-phi, 0, -1],
    [-phi, 0, 1],
  ];
  const up = new THREE.Vector3(0, 1, 0);
  const dir = new THREE.Vector3();
  const quat = new THREE.Quaternion();

  for (const [dx, dy, dz] of rawDirs) {
    dir.set(dx, dy, dz).normalize();
    quat.setFromUnitVectors(up, dir);
    const spike = new THREE.ConeGeometry(radius * 0.21, radius * 0.56, 5).toNonIndexed();
    spike.deleteAttribute("uv");
    spike.applyQuaternion(quat);
    spike.translate(dir.x * radius * 0.72, dir.y * radius * 0.72, dir.z * radius * 0.72);
    parts.push(spike);
  }

  const merged = mergeGeometries(parts, false);
  for (const p of parts) p.dispose();
  return merged ?? new THREE.IcosahedronGeometry(radius, 1);
}

const WALL_VERTEX_SHADER = /* glsl */ `
  attribute float aFade;
  attribute vec3 aColor;
  varying vec3 vBoxPos;
  varying vec3 vBoxSize;
  varying vec3 vColor;
  varying float vFade;
  varying float vDist;

  void main() {
    vFade = aFade;
    vColor = aColor;
    vBoxSize = vec3(
      length(instanceMatrix[0].xyz),
      length(instanceMatrix[1].xyz),
      length(instanceMatrix[2].xyz)
    );
    vBoxPos = position * vBoxSize;
    vec4 mvPosition = modelViewMatrix * instanceMatrix * vec4(position, 1.0);
    vDist = length(mvPosition.xyz);
    gl_Position = projectionMatrix * mvPosition;
  }
`;

// A glass box: a hot frame, a soft glow inside it and a faint fill, so notes behind stay readable.
// Thin walls are bars of light in their own colour.
const WALL_FRAGMENT_SHADER = /* glsl */ `
  varying vec3 vBoxPos;
  varying vec3 vBoxSize;
  varying vec3 vColor;
  varying float vFade;
  varying float vDist;

  void main() {
    vec3 d = max(vec3(0.0), vBoxSize * 0.5 - abs(vBoxPos));
    float minD = min(d.x, min(d.y, d.z));
    float maxD = max(d.x, max(d.y, d.z));
    float midD = d.x + d.y + d.z - minD - maxD;

    float thin = min(vBoxSize.x, vBoxSize.y);
    float bar = 1.0 - smoothstep(0.14, 0.25, thin);

    // the same width in metres on every wall, never thinner than a pixel and a half
    float px = fwidth(midD);
    float width = max(0.035 * clamp(thin / 0.25, 0.0, 1.0), px * 1.5);
    float frame = 1.0 - smoothstep(width, width + px, midD);
    float glow = exp(-max(midD - width, 0.0) / 0.07) * (1.0 - frame);

    float peak = max(vColor.r, max(vColor.g, vColor.b));
    vec3 hue = vColor / max(peak, 0.25);
    // black walls stay black
    float lit = smoothstep(0.0, 0.2, peak);
    vec3 hot = mix(hue * 2.2, vec3(1.8), 0.6) * lit;

    vec3 col = mix(vColor, hue * 1.3, glow);
    col = mix(col, hot, frame);
    float alpha = mix(0.07 + 0.3 * glow, 0.95, frame);
    col = mix(col, mix(hue * 1.8 * lit, hot, frame * 0.5), bar);
    alpha = mix(alpha, 0.9, bar);

    float fogFade = 1.0 - smoothstep(20.0, 68.0, vDist) * 0.9;
    gl_FragColor = vec4(col, alpha * vFade * fogFade);
    #include <colorspace_fragment>
  }
`;

const wallEnd = (item: PreparedWall) => item.endTimeS;

export interface WallsAndBombsLayerProps {
  bombs: readonly ViewerBomb[];
  obstacles: readonly ViewerObstacle[];
  obstacleColor: WallColors;
  startLayers: ReadonlyMap<object, number>;
  njs: number;
  halfJumpDurationSec: number;
  getTimeS: () => number;
}

export function WallsAndBombsLayer({
  bombs,
  obstacles,
  obstacleColor,
  startLayers,
  njs,
  halfJumpDurationSec,
  getTimeS,
}: WallsAndBombsLayerProps) {
  const bombMeshRef = useRef<THREE.InstancedMesh>(null);
  const bombPuffMeshRef = useRef<THREE.InstancedMesh>(null);
  const wallMeshRef = useRef<THREE.InstancedMesh>(null);

  const bombGeo = useMemo(() => createSpikyBombGeometry(BOMB_RADIUS), []);
  const bombPuffGeo = useMemo(() => new THREE.PlaneGeometry(0.55, 0.55), []);
  const puffTex = useMemo(() => createSoftGlowTexture(), []);
  const wallGeo = useMemo(() => {
    const g = new THREE.BoxGeometry(1, 1, 1);
    const fades = new Float32Array(MAX_WALLS).fill(1);
    g.setAttribute("aFade", new THREE.InstancedBufferAttribute(fades, 1));
    const colors = new Float32Array(MAX_WALLS * 3);
    g.setAttribute("aColor", new THREE.InstancedBufferAttribute(colors, 3));
    return g;
  }, []);

  const wallMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: WALL_VERTEX_SHADER,
        fragmentShader: WALL_FRAGMENT_SHADER,
        transparent: true,
        depthWrite: false,
        toneMapped: false,
        side: THREE.DoubleSide,
      }),
    [],
  );

  const dummy = useMemo(() => new THREE.Object3D(), []);
  const tmpColor = useMemo(() => new THREE.Color(), []);
  const pose = useMemo(() => createWallPose(), []);
  const walls = useMemo(
    () => prepareWalls(obstacles, njs, halfJumpDurationSec),
    [obstacles, njs, halfJumpDurationSec],
  );

  useEffect(() => {
    const puffMesh = bombPuffMeshRef.current;
    if (puffMesh && !puffMesh.instanceColor) {
      puffMesh.setColorAt(0, new THREE.Color(1, 1, 1));
      puffMesh.count = 0;
    }
    return () => {
      bombGeo.dispose();
      bombPuffGeo.dispose();
      puffTex.dispose();
      wallGeo.dispose();
      wallMaterial.dispose();
    };
  }, [bombGeo, bombPuffGeo, puffTex, wallGeo, wallMaterial]);

  useFrame(() => {
    const t = getTimeS();
    const lead = halfJumpDurationSec + MOVE_IN_S;

    const bombMesh = bombMeshRef.current;
    const puffMesh = bombPuffMeshRef.current;
    if (bombMesh) {
      const visibleBombs = queryWindow(bombs, t - BOMB_PUFF_DURATION_S, t + lead);
      let count = 0;
      let puffCount = 0;

      for (let i = 0; i < visibleBombs.length; i += 1) {
        const b = visibleBombs[i];
        if (isHitObjectVisible(b.timeS, t, lead)) {
          if (count >= MAX_BOMBS) continue;
          const fade = computeSpawnFade(t, b.timeS, lead, 0.1);
          const progress = jumpProgress(b.timeS - t, halfJumpDurationSec);
          dummy.position.set(
            gridX(b.x),
            jumpY(gridY(b.y), progress, startLayers.get(b) ?? 0),
            approachZ(b.timeS - t, halfJumpDurationSec, njs),
          );
          dummy.rotation.set(t * 1.5, t * 2.2, 0);
          dummy.scale.setScalar(0.05 + 0.95 * fade);
          dummy.updateMatrix();
          bombMesh.setMatrixAt(count, dummy.matrix);
          count += 1;
        } else if (puffMesh && puffCount < MAX_BOMB_PUFFS) {
          const p = cutEffectProgress(b.timeS, t, BOMB_PUFF_DURATION_S);
          if (p !== null) {
            const ease = 1 - (1 - p) * (1 - p);
            dummy.position.set(gridX(b.x), gridY(b.y), -0.02 - ease * 0.08);
            dummy.rotation.set(0, 0, t * 2);
            dummy.scale.setScalar(0.65 + ease * 1.15);
            dummy.updateMatrix();
            puffMesh.setMatrixAt(puffCount, dummy.matrix);
            const alphaScale = (1 - p) * (1 - p);
            tmpColor.setRGB(1.8 * alphaScale, 0.22 * alphaScale, 0.35 * alphaScale);
            puffMesh.setColorAt(puffCount, tmpColor);
            puffCount += 1;
          }
        }
      }
      bombMesh.count = count;
      bombMesh.instanceMatrix.needsUpdate = true;

      if (puffMesh) {
        puffMesh.count = puffCount;
        puffMesh.instanceMatrix.needsUpdate = true;
        if (puffMesh.instanceColor) puffMesh.instanceColor.needsUpdate = true;
      }
    }

    const wallMesh = wallMeshRef.current;
    if (wallMesh) {
      const visibleWalls = querySpanWindow(walls.items, wallEnd, t + 1e-6, t + walls.maxLead);
      const fadeAttr = wallGeo.getAttribute("aFade") as THREE.InstancedBufferAttribute;
      const colorAttr = wallGeo.getAttribute("aColor") as THREE.InstancedBufferAttribute;
      let count = 0;
      for (let i = 0; i < visibleWalls.length && count < MAX_WALLS; i += 1) {
        const item = visibleWalls[i];
        if (!wallPose(item, t, pose)) continue;

        dummy.position.copy(pose.position);
        dummy.rotation.copy(pose.rotation);
        dummy.scale.copy(pose.scale);
        dummy.updateMatrix();
        wallMesh.setMatrixAt(count, dummy.matrix);
        const itemLead = item.halfJumpS + MOVE_IN_S;
        fadeAttr.setX(count, computeSpawnFade(t, item.timeS, itemLead, 0.1) * pose.alpha);
        const color = item.wall.art?.color ?? obstacleColor.fill;
        colorAttr.setXYZ(count, color[0], color[1], color[2]);
        count += 1;
      }
      wallMesh.count = count;
      wallMesh.instanceMatrix.needsUpdate = true;
      fadeAttr.needsUpdate = true;
      colorAttr.needsUpdate = true;
    }
  });

  return (
    <group>
      <instancedMesh
        ref={bombMeshRef}
        args={[bombGeo, undefined, MAX_BOMBS]}
        frustumCulled={false}
      >
        <meshStandardMaterial
          color="#141824"
          emissive="#334155"
          emissiveIntensity={0.22}
          roughness={0.2}
          metalness={0.88}
          envMapIntensity={1.6}
        />
      </instancedMesh>

      <instancedMesh
        ref={bombPuffMeshRef}
        args={[bombPuffGeo, undefined, MAX_BOMB_PUFFS]}
        frustumCulled={false}
      >
        <meshBasicMaterial
          color="#ffffff"
          map={puffTex}
          transparent
          opacity={0.85}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
          toneMapped={false}
          side={THREE.DoubleSide}
        />
      </instancedMesh>

      <instancedMesh
        ref={wallMeshRef}
        args={[wallGeo, wallMaterial, MAX_WALLS]}
        frustumCulled={false}
        renderOrder={3}
      />
    </group>
  );
}
