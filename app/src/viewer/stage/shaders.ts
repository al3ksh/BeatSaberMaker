import * as THREE from "three";
import { LANE_WIDTH, NOTE_SIZE } from "../geometry";

/** Height of the mirror floor. */
export const MIRROR_Y = 0;
/** Half width of the narrow track and the near end of the platform on it. */
export const TRACK_HALF = LANE_WIDTH * 2 + 0.18;
export const PLATFORM_NEAR = 2.6;
/** Where the mirror floor starts and ends along the track. */
export const MIRROR_NEAR = 3;
export const MIRROR_FAR = -90;
/** The hole between the place the player stands on and the track; a wide floor has none. */
export const GAP_NEAR = -0.7;
export const GAP_FAR = -4.6;

/**
 * For things drawn upside down below the floor: keeps only what is seen through the floor's surface
 * and gives it the floor's depth, so everything standing on the floor covers it.
 */
const MIRROR_GLSL = /* glsl */ `
  uniform float uMirrorHalf;
  uniform mat4 projectionMatrix; // three fills it in for both stages, always of this frame

  /** Strength of the reflection of a point under the floor; sets the depth. */
  float mirrored(vec3 world) {
    float drop = cameraPosition.y - world.y;
    if (cameraPosition.y <= ${MIRROR_Y.toFixed(3)} || world.y > ${MIRROR_Y.toFixed(3)}) discard;
    vec3 hit = mix(cameraPosition, world, (cameraPosition.y - ${MIRROR_Y.toFixed(3)}) / drop);
    bool narrow = uMirrorHalf < 2.0;
    float side = narrow ? ${TRACK_HALF.toFixed(3)} : uMirrorHalf;
    float front = narrow ? ${PLATFORM_NEAR.toFixed(1)} : ${MIRROR_NEAR.toFixed(1)};
    if (abs(hit.x) > side || hit.z > front || hit.z < ${MIRROR_FAR.toFixed(1)}) discard;
    if (narrow && hit.z < ${GAP_NEAR.toFixed(1)} && hit.z > ${GAP_FAR.toFixed(1)}) discard;
    // pulled a little to the eye, by the same share of the distance near and far, to win over the floor
    vec4 clip = projectionMatrix * viewMatrix * vec4(mix(hit, cameraPosition, 0.001), 1.0);
    if (clip.w <= 0.0 || clip.z < -clip.w) discard;
    gl_FragDepth = clip.z / clip.w * 0.5 + 0.5;
    vec3 look = normalize(cameraPosition - hit);
    float glance = pow(1.0 - clamp(look.y, 0.0, 1.0), 3.0);
    // a dull floor: the image is lost a few metres above it
    float fade = exp(-(${MIRROR_Y.toFixed(3)} - world.y) * 0.3);
    float edge = 1.0 - smoothstep(uMirrorHalf * 0.72, uMirrorHalf, abs(hit.x)) * step(2.0, uMirrorHalf);
    return (0.08 + 0.4 * glance) * fade * edge;
  }
`;

/** Light hanging in the air. The same sum colours the sky and the haze in front of things. */
const AIR_GLSL = /* glsl */ `
  uniform vec3 uLeft;
  uniform vec3 uRight;
  uniform vec3 uBack;

  vec3 air(vec3 d) {
    vec3 sides = mix(uLeft, uRight, smoothstep(-0.55, 0.55, d.x));
    float ahead = clamp(-d.z, 0.0, 1.0);
    float off = d.x * d.x * 2.1 + (d.y - 0.03) * (d.y - 0.03) * 2.9;
    vec3 col = vec3(0.0016, 0.0019, 0.003);
    col += uBack * (exp(-off * 7.0) * 0.13 + exp(-off * 2.0) * 0.045) * ahead;
    col += sides * (exp(-off * 1.8) * 0.04 * ahead + exp(-abs(d.y) * 4.0) * 0.009);
    return col;
  }
`;

/** The light of the air, shared by everything that shows it. */
export interface AirUniforms {
  /** Side (-1, 1) and top (0, 1) that are open, so the stage never stands between camera and notes. */
  uOpen: { value: THREE.Vector2 };
  uLeft: { value: THREE.Vector3 };
  uRight: { value: THREE.Vector3 };
  uBack: { value: THREE.Vector3 };
}

export function createAir(): AirUniforms {
  return {
    uOpen: { value: new THREE.Vector2() },
    uLeft: { value: new THREE.Vector3() },
    uRight: { value: new THREE.Vector3() },
    uBack: { value: new THREE.Vector3() },
  };
}

/** Everything solid: black up close, sinking into the lit air with the distance. */
export function createSolidMaterial(air: AirUniforms, surface = false): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: { ...air },
    vertexShader: /* glsl */ `
      varying vec3 vWorld;
      varying vec3 vNormalW;
      void main() {
        #ifdef USE_INSTANCING
          mat4 m = modelMatrix * instanceMatrix;
        #else
          mat4 m = modelMatrix;
        #endif
        vec4 world = m * vec4(position, 1.0);
        vWorld = world.xyz;
        vNormalW = mat3(m) * normal;
        gl_Position = projectionMatrix * viewMatrix * world;
      }
    `,
    fragmentShader: /* glsl */ `
      ${AIR_GLSL}
      uniform vec2 uOpen;
      varying vec3 vWorld;
      varying vec3 vNormalW;
      void main() {
        if (vWorld.x * uOpen.x > 1.7 || (uOpen.y > 0.5 && vWorld.y > 3.0)) discard;
        vec3 to = vWorld - cameraPosition;
        float dist = length(to);
        vec3 d = to / dist;
        vec3 n = normalize(vNormalW);
        vec3 haze = air(d);
        // a dull sheen: what the air looks like where the surface mirrors it
        vec3 seen = air(reflect(d, n));
        float rim = 0.05 + 0.3 * pow(1.0 - abs(dot(d, n)), 4.0);
        vec3 col = vec3(0.0012) + seen * rim;
        ${surface ? `
        // plates of the track
        vec2 plate = vec2(vWorld.x / 0.6, vWorld.z / 1.2);
        vec2 w = fwidth(plate);
        vec2 e = abs(fract(plate + 0.5) - 0.5);
        float line = max(1.0 - smoothstep(0.012, 0.012 + w.x * 1.5, e.x), 1.0 - smoothstep(0.006, 0.006 + w.y * 1.5, e.y));
        line *= step(0.5, n.y) * (1.0 - smoothstep(12.0, 40.0, dist));
        col += (seen * 0.22 + vec3(0.0022)) * line;
        ` : ""}
        col = mix(col, haze, 1.0 - exp(-dist * dist * 0.00062 - dist * 0.006));
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `,
    toneMapped: false,
  });
}

/** How thick a light looks: far ones are drawn thicker than they are, or they would be hairlines. */
const TUBE_SIZE_GLSL = /* glsl */ `
  uniform float uPixel;  // size of a pixel one metre away
  float tubeRadius(float r, float dist) { return max(r * 1.7 + dist * 0.0011, uPixel * dist * 0.75); }
  float tubeHalo(float r, float dist) { return 0.16 + r * 13.0 + dist * 0.014; }
`;

/** Width of the smear in the floor of something this high above it. */
const BLUR_GLSL = /* glsl */ `
  float blurAt(float height) { return 0.05 + min(height, 7.0) * 0.13; }
`;

const TUBE_VERTEX = /* glsl */ `
  ${TUBE_SIZE_GLSL}
  ${BLUR_GLSL}
  attribute vec3 aStart;
  attribute vec3 aEnd;
  attribute vec4 aLight; // colour, brightness
  attribute float aRadius;
  uniform float uFlip;
  varying vec3 vAt;      // past the first end, past the second end, across the tube
  varying vec3 vView;
  varying float vTube;
  varying vec4 vLight;
  varying vec3 vWorld;

  void main() {
    vLight = aLight;
    vTube = aRadius;
    vec3 s = aStart;
    vec3 e = aEnd;
    if (uFlip > 0.5) { s.y = -s.y; e.y = -e.y; }
    vec3 a = (viewMatrix * vec4(s, 1.0)).xyz;
    vec3 b = (viewMatrix * vec4(e, 1.0)).xyz;
    // the part behind the eye is cut off
    float near = -0.15;
    bool cutA = a.z > near;
    bool cutB = b.z > near;
    if (cutA && cutB || aLight.w <= 0.004) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
    if (cutA) a = mix(a, b, (a.z - near) / (a.z - b.z));
    if (cutB) b = mix(b, a, (b.z - near) / (b.z - a.z));

    vec3 along = b - a;
    float len = max(length(along), 1e-4);
    along /= len;
    bool atEnd = position.x > 0.0;
    vec3 p = atEnd ? b : a;
    // the same for both ends, so the strip never twists
    vec3 across = cross(along, a);
    if (length(across) < 1e-3) across = cross(along, abs(along.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0));
    across = normalize(across);

    float dist = length(p);
    float reach = tubeRadius(aRadius, dist) * 1.1 + tubeHalo(aRadius, dist);
    // the image in the floor is smeared, the more the higher the thing stands
    if (uFlip > 0.5) reach += blurAt(max(max(-s.y, -e.y), 0.0)) * 2.4;
    float run = atEnd ? len + reach : -reach;
    // an end made by the cut gets no rounded cap
    vAt = vec3(cutA ? -1e4 : -run, cutB ? -1e4 : run - len, position.y * reach);
    p += along * (atEnd ? reach : -reach) + across * position.y * reach;
    vView = p;
    // the view matrix only turns and moves, so its transpose turns back
    vWorld = cameraPosition + p * mat3(viewMatrix);
    gl_Position = projectionMatrix * vec4(p, 1.0);
  }
`;

const tubeFragment = (mirror: boolean) => /* glsl */ `
  ${TUBE_SIZE_GLSL}
  ${mirror ? MIRROR_GLSL + BLUR_GLSL : ""}
  varying vec3 vAt;
  varying vec3 vView;
  varying float vTube;
  varying vec4 vLight;
  varying vec3 vWorld;

  void main() {
    ${mirror ? "float image = mirrored(vWorld); // first: most of the image is off the floor" : ""}
    float dist = length(vView);
    float radius = tubeRadius(vTube, dist);
    float d = length(vec2(max(max(vAt.x, vAt.y), 0.0), vAt.z));
    float power = vLight.w;
    ${mirror ? `
    float blur = blurAt(-vWorld.y);
    float wide = radius + blur;
    // as much light as the tube has, spread over the smear
    vec3 col = vLight.rgb * power * exp(-d * d / (wide * wide) * 1.6) * (radius * 2.2 + 0.05) / wide * 1.5 * image;
    ` : `
    float halo = tubeHalo(vTube, dist);
    float core = 1.0 - smoothstep(radius * 0.55, radius * 1.1, d);
    float g = clamp(1.0 - (d - radius * 0.5) / halo, 0.0, 1.0);
    float glow = g * g * g * (0.35 + 0.65 * g);
    // hot in the middle, coloured around it
    float heart = 1.0 - smoothstep(0.0, radius, d);
    vec3 hot = mix(vLight.rgb, vec3(1.0), (0.2 + 0.5 * heart) * min(power, 1.0));
    vec3 col = hot * core * (0.55 + 1.2 * power) + vLight.rgb * glow * 0.34 * power;
    `}
    col *= 1.0 - smoothstep(30.0, 110.0, dist) * 0.55;
    gl_FragColor = vec4(col, 1.0);
    #include <colorspace_fragment>
  }
`;

export function createTubeMaterial(mirror: boolean): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uPixel: { value: 0.0015 },
      uFlip: { value: mirror ? 1 : 0 },
      uMirrorHalf: { value: 1.4 },
    },
    vertexShader: TUBE_VERTEX,
    fragmentShader: tubeFragment(mirror),
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
}

/** The image of the notes in the floor: a soft patch of their colour. A flat square on the notes' instances. */
export function createMirroredNoteMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uMirrorHalf: { value: 1.34 },
    },
    vertexShader: /* glsl */ `
      ${BLUR_GLSL}
      varying vec3 vWorld;
      varying vec2 vAt;
      varying float vBlur;
      varying vec3 vTint;
      void main() {
        vBlur = blurAt(max(instanceMatrix[3].y, 0.0));
        vAt = position.xy * (${(NOTE_SIZE / 2).toFixed(3)} + vBlur * 1.5);
        vec4 world = instanceMatrix * vec4(vAt, 0.0, 1.0);
        world.y = -world.y;
        vWorld = world.xyz;
        vTint = instanceColor;
        gl_Position = projectionMatrix * viewMatrix * world;
      }
    `,
    fragmentShader: /* glsl */ `
      ${MIRROR_GLSL}
      varying vec3 vWorld;
      varying vec2 vAt;
      varying float vBlur;
      varying vec3 vTint;
      void main() {
        float image = mirrored(vWorld);
        float far = 1.0 - smoothstep(14.0, 60.0, length(cameraPosition - vWorld));
        vec2 q = abs(vAt) - vec2(${(NOTE_SIZE / 2).toFixed(3)} - vBlur * 0.5);
        float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
        float patch_ = 1.0 - smoothstep(-vBlur * 0.6, vBlur * 1.6, d);
        gl_FragColor = vec4(vTint * patch_ * far * image * 1.25, 1.0);
        #include <colorspace_fragment>
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
}

/** The air: dark, with a glow on the horizon in the colour of the lights, stars and a disc. */
export function createSkyMaterial(air: AirUniforms): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      ...air,
      uStars: { value: 0 },
      uDisc: { value: 0 },
      uTime: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = position;
        vec4 p = projectionMatrix * mat4(mat3(viewMatrix)) * vec4(position, 1.0);
        gl_Position = p.xyww;
      }
    `,
    fragmentShader: /* glsl */ `
      ${AIR_GLSL}
      uniform float uStars;
      uniform float uDisc;
      uniform float uTime;
      varying vec3 vDir;

      float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
      float noise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        float a = hash(vec3(i, 0.0));
        float b = hash(vec3(i + vec2(1.0, 0.0), 0.0));
        float c = hash(vec3(i + vec2(0.0, 1.0), 0.0));
        float d = hash(vec3(i + vec2(1.0, 1.0), 0.0));
        return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
      }

      void main() {
        vec3 d = normalize(vDir);
        float up = d.y;
        float ahead = clamp(-d.z, 0.0, 1.0);
        float turn = atan(d.x, -d.z);
        vec2 at = vec2(turn * 3.2 + uTime * 0.03, up * 5.0 - uTime * 0.02);
        // behind the player the angle jumps a whole turn: both sides are blended into the same there
        float back = 0.5 * smoothstep(2.2, 3.14159, abs(turn));
        float drift = 0.82 + 0.36 * mix(noise(at), noise(at - vec2(sign(turn) * 6.28318 * 3.2, 0.0)), back);
        vec3 col = air(d) * drift;

        if (uStars > 0.5 && up > 0.0) {
          vec3 cell = floor(d * 130.0);
          float s = step(0.9965, hash(cell));
          vec3 f = fract(d * 130.0) - 0.5;
          float twinkle = 0.6 + 0.4 * sin(uTime * 1.7 + hash(cell + 3.0) * 40.0);
          col += vec3(0.75, 0.82, 1.0) * s * smoothstep(0.42, 0.0, length(f)) * twinkle * 0.7 * smoothstep(0.02, 0.35, up);
        }

        if (uDisc > 0.0) {
          vec2 p = vec2(d.x, up - uDisc * 0.62) / max(ahead, 1e-3);
          float r = length(p);
          float face = (1.0 - smoothstep(uDisc - 0.004, uDisc, r)) * step(0.0, -d.z);
          float lines = smoothstep(0.0, 0.25, fract(p.y * 34.0) - 0.16 + smoothstep(-uDisc * 0.3, uDisc * 0.7, p.y));
          vec3 warm = mix(uBack, vec3(1.0), 0.18) + vec3(0.03);
          col += warm * face * lines * (0.07 + 0.2 * smoothstep(-uDisc, uDisc, p.y));
          col += uBack * exp(-max(r - uDisc, 0.0) * 7.0) * (1.0 - face) * ahead * 0.16;
        }
        // the finest grain hides the steps of dark gradients
        col += (hash(vec3(gl_FragCoord.xy, 1.0)) - 0.5) * 0.0022;
        gl_FragColor = vec4(max(col, 0.0), 1.0);
        #include <colorspace_fragment>
      }
    `,
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: false,
    toneMapped: false,
  });
}
