import { useEffect, useMemo, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { CAMERA_PRESETS, type CameraPreset } from "../geometry";

const LOOK_SPEED = 0.0035; // radians per pixel
const MOVE_SPEED = 5; // m/s
const WHEEL_STEP = 0.004; // m per wheel unit
const MOVE_KEYS: Record<string, [number, number, number]> = {
  KeyW: [0, 0, -1],
  KeyS: [0, 0, 1],
  KeyA: [-1, 0, 0],
  KeyD: [1, 0, 0],
  KeyE: [0, 1, 0],
  KeyQ: [0, -1, 0],
};

/** Right (or left) drag looks around, WASD / QE fly, the wheel moves along the view. */
export function FreeCamera({ preset, resetKey }: { preset: CameraPreset; resetKey: number }) {
  const { camera, gl } = useThree();
  const held = useRef(new Set<string>());
  const move = useMemo(() => new THREE.Vector3(), []);

  useEffect(() => {
    const cfg = CAMERA_PRESETS[preset];
    camera.rotation.order = "YXZ";
    camera.position.set(...cfg.position);
    camera.lookAt(...cfg.target);
    if (camera instanceof THREE.PerspectiveCamera) {
      camera.fov = cfg.fov;
      camera.updateProjectionMatrix();
    }
  }, [preset, resetKey, camera]);

  useEffect(() => {
    const el = gl.domElement;
    let dragging = false;
    const onDown = (e: PointerEvent) => {
      if (e.button !== 0 && e.button !== 2) return;
      dragging = true;
      el.setPointerCapture?.(e.pointerId);
    };
    const onUp = () => {
      dragging = false;
    };
    const onMove = (e: PointerEvent) => {
      if (!dragging) return;
      camera.rotation.y -= e.movementX * LOOK_SPEED;
      camera.rotation.x = THREE.MathUtils.clamp(
        camera.rotation.x - e.movementY * LOOK_SPEED,
        -1.55,
        1.55,
      );
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      camera.translateZ(e.deltaY * WHEEL_STEP);
    };
    const onMenu = (e: Event) => e.preventDefault();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.code in MOVE_KEYS) held.current.add(e.code);
    };
    const onKeyUp = (e: KeyboardEvent) => held.current.delete(e.code);
    const onBlur = () => held.current.clear();

    el.addEventListener("pointerdown", onDown);
    el.addEventListener("pointerup", onUp);
    el.addEventListener("pointercancel", onUp);
    el.addEventListener("pointermove", onMove);
    el.addEventListener("wheel", onWheel, { passive: false });
    el.addEventListener("contextmenu", onMenu);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      el.removeEventListener("pointerdown", onDown);
      el.removeEventListener("pointerup", onUp);
      el.removeEventListener("pointercancel", onUp);
      el.removeEventListener("pointermove", onMove);
      el.removeEventListener("wheel", onWheel);
      el.removeEventListener("contextmenu", onMenu);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [camera, gl]);

  useFrame((_, delta) => {
    if (held.current.size === 0) return;
    move.set(0, 0, 0);
    for (const code of held.current) {
      const [x, y, z] = MOVE_KEYS[code];
      move.x += x;
      move.y += y;
      move.z += z;
    }
    const step = MOVE_SPEED * Math.min(delta, 0.1);
    camera.translateX(move.x * step);
    camera.translateZ(move.z * step);
    camera.position.y += move.y * step;
  });

  return null;
}
