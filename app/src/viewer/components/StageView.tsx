import { useEffect, useMemo, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { MapColors } from "../../types";
import { LANE_WIDTH, PLAYER_MARKER_Z, BASE_Y, ROW_HEIGHT, type CameraPreset } from "../geometry";
import { channelAt, evaluateLightsAtTime, buildLightTimeline, type LightGroupId } from "../lights";
import type { HandColors } from "../colors";
import type { ViewerLightEvent } from "../types";
import { placeEnds } from "../stage/moves";
import {
  GAP_FAR,
  GAP_NEAR,
  MIRROR_FAR,
  MIRROR_NEAR,
  PLATFORM_NEAR,
  TRACK_HALF,
  createAir,
  createSkyMaterial,
  createSolidMaterial,
  createTubeMaterial,
} from "../stage/shaders";
import { type Beam, type Stage, type Tube } from "../stage/stages";
import { PlayerAvatar } from "./PlayerAvatar";

const PLAYER_HEAD_POS = new THREE.Vector3(0, 1.62, PLAYER_MARKER_Z);
const UP = new THREE.Vector3(0, 0, 1);

/** All lights of the stage as one mesh of camera-facing strips. */
function createTubeGeometry(tubes: readonly Tube[]): THREE.InstancedBufferGeometry {
  const count = tubes.length;
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  const add = (name: string, size: number) => {
    const attr = new THREE.InstancedBufferAttribute(new Float32Array(count * size), size);
    attr.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute(name, attr);
    return attr;
  };
  // where a still tube is and how thick any is never change, so they are written once
  const start = add("aStart", 3);
  const end = add("aEnd", 3);
  add("aLight", 4);
  const radius = add("aRadius", 1);
  tubes.forEach((tube, i) => {
    start.setXYZ(i, ...tube.a);
    end.setXYZ(i, ...tube.b);
    radius.setX(i, tube.r);
  });
  g.instanceCount = count;
  return g;
}

const dir = new THREE.Vector3();
const side = new THREE.Vector3();
const depth = new THREE.Vector3();

/** Stretches a unit box between two points. */
function beamMatrix(beam: Beam, ends: ArrayLike<number>, out: THREE.Matrix4): void {
  dir.set(ends[3] - ends[0], ends[4] - ends[1], ends[5] - ends[2]);
  const len = dir.length();
  dir.divideScalar(len || 1);
  // the box keeps its depth along the track
  side.crossVectors(UP, dir);
  if (side.lengthSq() < 1e-6) side.set(1, 0, 0);
  side.normalize();
  depth.crossVectors(side, dir);
  out.makeBasis(side.multiplyScalar(beam.w), dir.multiplyScalar(len + beam.w * 0.8), depth.multiplyScalar(beam.d));
  out.setPosition((ends[0] + ends[3]) / 2, (ends[1] + ends[4]) / 2, (ends[2] + ends[5]) / 2);
}

function Floor({ stage, solid }: { stage: Stage; solid: THREE.Material }) {
  const wide = stage.mirror >= 2;
  const far = MIRROR_FAR - GAP_FAR;
  if (wide) {
    return (
      <mesh position={[0, -0.05, (MIRROR_FAR + MIRROR_NEAR) / 2]} material={solid}>
        <boxGeometry args={[stage.mirror * 2, 0.1, MIRROR_NEAR - MIRROR_FAR]} />
      </mesh>
    );
  }
  return (
    <group>
      <mesh position={[0, -0.09, (GAP_NEAR + PLATFORM_NEAR) / 2]} material={solid}>
        <boxGeometry args={[TRACK_HALF * 2, 0.18, PLATFORM_NEAR - GAP_NEAR]} />
      </mesh>
      <mesh position={[0, -0.1, GAP_FAR + far / 2]} material={solid}>
        <boxGeometry args={[TRACK_HALF * 2, 0.2, -far]} />
      </mesh>
      {/* legs under the track */}
      {Array.from({ length: 7 }, (_, i) =>
        [-1, 1].map((side) => (
          <mesh key={`${i}:${side}`} position={[side * (TRACK_HALF - 0.12), -4.1, GAP_FAR - 0.12 - i * 9]} material={solid}>
            <boxGeometry args={[0.2, 8, 0.2]} />
          </mesh>
        )),
      )}
    </group>
  );
}

export interface StageViewProps {
  stage: Stage;
  lightEvents: readonly ViewerLightEvent[];
  colors?: MapColors;
  hands: readonly [HandColors, HandColors];
  cameraPreset: CameraPreset;
  getTimeS: () => number;
}

/** The surroundings of the track, lit by the map's light events. */
export function StageView({ stage, lightEvents, colors, hands, cameraPreset, getTimeS }: StageViewProps) {
  const { camera, size } = useThree();
  const timeline = useMemo(() => buildLightTimeline(lightEvents), [lightEvents]);
  const avatarRef = useRef<THREE.Group>(null);
  const beamsRef = useRef<THREE.InstancedMesh>(null);
  const blocksRef = useRef<THREE.InstancedMesh>(null);

  const gpu = useMemo(() => {
    const air = createAir();
    return {
      air,
      sky: createSkyMaterial(air),
      solid: createSolidMaterial(air),
      floor: createSolidMaterial(air, true),
      tubes: createTubeMaterial(false),
      image: createTubeMaterial(true),
    };
  }, []);
  const tubeGeo = useMemo(() => createTubeGeometry(stage.tubes), [stage]);
  const box = useMemo(() => new THREE.BoxGeometry(1, 1, 1), []);
  const skyGeo = useMemo(() => new THREE.SphereGeometry(1, 48, 24), []);

  useEffect(() => () => tubeGeo.dispose(), [tubeGeo]);
  useEffect(
    () => () => {
      box.dispose();
      skyGeo.dispose();
      for (const m of [gpu.sky, gpu.solid, gpu.floor, gpu.tubes, gpu.image]) m.dispose();
    },
    [box, skyGeo, gpu],
  );

  const handLight = useMemo(
    () => hands.map((h) => {
      const c = h.glow.clone();
      const peak = Math.max(c.r, c.g, c.b, 1e-3);
      return { r: c.r / peak, g: c.g / peak, b: c.b / peak, power: h.dark ? 0.35 : 1 };
    }),
    [hands],
  );

  useEffect(() => {
    const m = new THREE.Matrix4();
    const turn = new THREE.Quaternion();
    const blocks = blocksRef.current;
    if (blocks) {
      stage.blocks.forEach((b, i) => {
        turn.setFromAxisAngle(new THREE.Vector3(0, 1, 0), b.turn);
        m.compose(new THREE.Vector3(...b.at), turn, new THREE.Vector3(...b.size));
        blocks.setMatrixAt(i, m);
      });
      blocks.instanceMatrix.needsUpdate = true;
    }
    gpu.image.uniforms.uMirrorHalf.value = stage.mirror;
    gpu.sky.uniforms.uStars.value = stage.stars ? 1 : 0;
    gpu.sky.uniforms.uDisc.value = stage.disc / 40;
  }, [stage, gpu]);

  const scratch = useMemo(() => ({ ends: new Float32Array(6), m: new THREE.Matrix4(), still: new WeakSet<THREE.InstancedMesh>() }), []);

  useFrame(() => {
    const t = getTimeS();
    const lights = evaluateLightsAtTime(timeline, t, colors);

    const start = tubeGeo.getAttribute("aStart") as THREE.InstancedBufferAttribute;
    const end = tubeGeo.getAttribute("aEnd") as THREE.InstancedBufferAttribute;
    const light = tubeGeo.getAttribute("aLight") as THREE.InstancedBufferAttribute;
    const seen = new Map<number, ReturnType<typeof channelAt>>();

    const open = gpu.air.uOpen.value;
    open.set(Math.abs(camera.position.x) > 3.4 ? Math.sign(camera.position.x) : 0, camera.position.y > 6 ? 1 : 0);

    let moved = false;
    stage.tubes.forEach((tube, i) => {
      let power: number;
      let [r, g, b] = [1, 1, 1];
      if (tube.channel === "left" || tube.channel === "right") {
        const hand = handLight[tube.channel === "left" ? 0 : 1];
        [r, g, b, power] = [hand.r, hand.g, hand.b, hand.power];
      } else {
        const key = tube.channel * 1000 + Math.round(tube.delay * 200);
        let state = seen.get(key);
        if (!state) {
          state = channelAt(timeline, tube.channel as LightGroupId, t - tube.delay, colors);
          seen.set(key, state);
        }
        [r, g, b, power] = [state.r, state.g, state.b, state.intensity];
      }
      const { ends } = scratch;
      placeEnds(tube.a, tube.b, tube.move, lights, power, ends);
      if (Math.max(ends[0] * open.x, ends[3] * open.x) > 1.7 || (open.y && Math.max(ends[1], ends[4]) > 3)) power = 0;
      if (tube.move) {
        moved = true;
        start.setXYZ(i, ends[0], ends[1], ends[2]);
        end.setXYZ(i, ends[3], ends[4], ends[5]);
      }
      light.setXYZW(i, r, g, b, Math.min(2, power * tube.gain));
    });
    if (moved) start.needsUpdate = end.needsUpdate = true;
    light.needsUpdate = true;

    const beams = beamsRef.current;
    if (beams) {
      const first = !scratch.still.has(beams);
      stage.beams.forEach((beam, i) => {
        if (!first && !beam.move) return;
        placeEnds(beam.a, beam.b, beam.move, lights, 1, scratch.ends);
        beamMatrix(beam, scratch.ends, scratch.m);
        beams.setMatrixAt(i, scratch.m);
        beams.instanceMatrix.needsUpdate = true;
      });
      scratch.still.add(beams);
    }

    // the lights fill the air; every group adds to it, the back ones the most
    const { groups } = lights;
    const glow = (target: THREE.Vector3, parts: ReadonlyArray<readonly [LightGroupId, number]>) => {
      target.set(0, 0, 0);
      for (const [id, share] of parts) {
        const s = groups[id];
        const k = Math.min(1.5, s.intensity) * share;
        target.x += s.r * k;
        target.y += s.g * k;
        target.z += s.b * k;
      }
    };
    glow(gpu.air.uBack.value, [[0, 0.8], [1, 0.45], [4, 0.45], [2, 0.12], [3, 0.12]]);
    glow(gpu.air.uLeft.value, [[2, 0.9], [1, 0.4], [0, 0.2]]);
    glow(gpu.air.uRight.value, [[3, 0.9], [1, 0.4], [0, 0.2]]);

    const fov = (camera as THREE.PerspectiveCamera).fov ?? 65;
    const pixel = (2 * Math.tan((fov * Math.PI) / 360)) / Math.max(1, size.height);
    gpu.tubes.uniforms.uPixel.value = pixel;
    gpu.image.uniforms.uPixel.value = pixel;
    gpu.sky.uniforms.uTime.value = t;

    const avatar = avatarRef.current;
    if (avatar) {
      avatar.visible = cameraPreset !== "player" || camera.position.distanceTo(PLAYER_HEAD_POS) > 2.3;
    }
  });

  const hitGrid = useMemo(() => {
    const pts: number[] = [];
    const [left, right] = [-2 * LANE_WIDTH, 2 * LANE_WIDTH];
    const [bottom, top] = [BASE_Y - ROW_HEIGHT * 0.5, BASE_Y + ROW_HEIGHT * 2.5];
    for (let c = 0; c <= 4; c += 1) pts.push(left + c * LANE_WIDTH, bottom, 0, left + c * LANE_WIDTH, top, 0);
    for (let r = 0; r <= 3; r += 1) pts.push(left, bottom + r * ROW_HEIGHT, 0, right, bottom + r * ROW_HEIGHT, 0);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    return geo;
  }, []);
  useEffect(() => () => hitGrid.dispose(), [hitGrid]);

  return (
    <group>
      <mesh geometry={skyGeo} material={gpu.sky} frustumCulled={false} renderOrder={-10} />
      <Floor stage={stage} solid={gpu.floor} />
      {stage.blocks.length > 0 && (
        <instancedMesh key={`blocks-${stage.name}`} ref={blocksRef} args={[box, gpu.solid, stage.blocks.length]} frustumCulled={false} />
      )}
      {stage.beams.length > 0 && (
        <instancedMesh key={`beams-${stage.name}`} ref={beamsRef} args={[box, gpu.solid, stage.beams.length]} frustumCulled={false} />
      )}
      <mesh geometry={tubeGeo} material={gpu.image} frustumCulled={false} renderOrder={1} />
      <mesh geometry={tubeGeo} material={gpu.tubes} frustumCulled={false} renderOrder={2} />

      {/* the line where notes are cut */}
      <mesh position={[0, 0.004, 0]}>
        <boxGeometry args={[TRACK_HALF * 2, 0.004, 0.014]} />
        <meshBasicMaterial color="#6b7286" transparent opacity={0.4} />
      </mesh>
      <lineSegments geometry={hitGrid} visible={cameraPreset !== "player"}>
        <lineBasicMaterial color="#8d93a8" transparent opacity={0.34} />
      </lineSegments>
      <group ref={avatarRef} position={[0, 0, PLAYER_MARKER_Z]} visible={cameraPreset !== "player"}>
        <PlayerAvatar hands={hands} />
      </group>
    </group>
  );
}
