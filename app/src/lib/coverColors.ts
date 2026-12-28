import { blackBars, sharpCover } from "./picture";

export type HandColors = { left: string; right: string };
type Rgb = [number, number, number];

/** Closer than this the two hands are hard to tell apart (CIE Lab; the engine uses the same number). */
const MIN_DISTANCE = 60;
/** What is picked for somebody has to be clearer than what they may choose: red and violet are not enough. */
const CLEAR_DISTANCE = 88;
const SIZE = 48;
const HUES = 24;
const WHITE = "#d1d1d6";
const BLACK = "#1a1a1f";

const parse = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as Rgb;
const toHex = (rgb: number[]) =>
  "#" + rgb.map((v) => Math.round(Math.min(255, Math.max(0, v))).toString(16).padStart(2, "0")).join("");

function lab([r, g, b]: Rgb): Rgb {
  const [x, y, z] = [r, g, b].map((v) => {
    const c = v / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  const f = (v: number) => (v > 0.008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116);
  const fx = f((0.4125 * x + 0.3576 * y + 0.1804 * z) / 0.95047);
  const fy = f(0.2127 * x + 0.7152 * y + 0.0722 * z);
  const fz = f((0.0193 * x + 0.1192 * y + 0.9503 * z) / 1.08883);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function distance(a: string, b: string): number {
  const [p, q] = [lab(parse(a)), lab(parse(b))];
  return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
}

export const tooAlike = ({ left, right }: HandColors) => distance(left, right) < MIN_DISTANCE;

/** The name the engine knows a free pair of colours by. */
export const customColors = ({ left, right }: HandColors) =>
  `custom-${left.slice(1)}-${right.slice(1)}`.toLowerCase();

export function parseCustom(id: string | undefined): HandColors | null {
  const found = /^custom-([0-9a-f]{6})-([0-9a-f]{6})$/.exec(id ?? "");
  return found && { left: `#${found[1]}`, right: `#${found[2]}` };
}

/** The same hue, strong and light enough for a block with a white arrow. */
function vivid([r, g, b]: Rgb, least = 0.45): string {
  const max = Math.max(r, g, b) / 255;
  const min = Math.min(r, g, b) / 255;
  const d = max - min || 1e-6;
  const l = (max + min) / 2;
  const [x, y, z] = [r / 255, g / 255, b / 255];
  const h = (max === x ? ((y - z) / d + 6) % 6 : max === y ? (z - x) / d + 2 : (x - y) / d + 4) * 60;
  const s = Math.min(1, Math.max(0.68, d / (1 - Math.abs(2 * l - 1) || 1)));
  const light = Math.min(0.66, Math.max(least, l));
  const a = s * Math.min(light, 1 - light);
  const channel = (n: number) => {
    const k = (n + h / 30) % 12;
    return 255 * (light - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)));
  };
  return toHex([channel(0), channel(8), channel(4)]);
}

/** How warm a colour is, 1 for orange to -1 for blue: the warmer one goes to the left hand. */
function warmth(hex: string): number {
  const [, a, b] = lab(parse(hex));
  return Math.cos(Math.atan2(b, a) - Math.PI / 5);
}

/** Two colours for the hands out of a picture's pixels; one that has only greys gives white and black. */
export function pickColors(pixels: ArrayLike<number>): HandColors {
  const bins = Array.from({ length: HUES }, () => ({ weight: 0, sum: [0, 0, 0] as Rgb }));
  let [bright, dark, total] = [0, 0, 0];
  for (let i = 0; i < pixels.length; i += 4) {
    const rgb: Rgb = [pixels[i], pixels[i + 1], pixels[i + 2]];
    const [l, a, b] = lab(rgb);
    const chroma = Math.hypot(a, b);
    total += 1;
    if (chroma < 14) {
      if (l > 72) bright += 1;
      else if (l < 24) dark += 1;
    }
    if (chroma < 16 || l < 10) continue;
    const hue = (Math.atan2(b, a) / (2 * Math.PI) + 1) % 1;
    // Skin, wood and paper are on many covers without being their colour.
    const plain = hue > 0.08 && hue < 0.26 && chroma < 48;
    const w = (chroma / 60) ** 1.5 * (plain ? 0.25 : 1);
    const bin = bins[Math.floor(hue * HUES) % HUES];
    bin.weight += w;
    rgb.forEach((v, k) => (bin.sum[k] += v * w));
  }

  // Every bin with its neighbours, the heaviest first.
  const groups = bins
    .map((_, i) => {
      const near = [-1, 0, 1].map((k) => bins[(i + k + HUES) % HUES]);
      const weight = near.reduce((sum, n) => sum + n.weight, 0);
      const mean = [0, 1, 2].map((k) => near.reduce((sum, n) => sum + n.sum[k], 0) / (weight || 1)) as Rgb;
      return { weight, mean };
    })
    .sort((p, q) => q.weight - p.weight);

  const first = groups[0];
  if (!total || first.weight / total < 0.012) return { left: WHITE, right: BLACK };
  const main = vivid(first.mean);
  const second = groups
    .filter((g) => g.weight > first.weight * 0.12 && g.weight / total > 0.008)
    .map((g) => vivid(g.mean))
    .find((hex) => distance(main, hex) >= CLEAR_DISTANCE);
  if (second) {
    return warmth(main) >= warmth(second) ? { left: main, right: second } : { left: second, right: main };
  }
  // One colour and white or black, whichever the cover has more of; a dull blue is lifted off the black.
  const greys = dark > bright * 1.5 ? [BLACK, WHITE] : [WHITE, BLACK];
  const right = greys.find((hex) => distance(main, hex) >= MIN_DISTANCE);
  return right ? { left: main, right } : { left: vivid(first.mean, 0.66), right: BLACK };
}

/** A cover that takes longer than this is not waited for. */
const PATIENCE_MS = 4000;
const known = new Map<string, Promise<HandColors | null>>();

async function read(src: string): Promise<HandColors | null> {
  const image = new Image();
  image.crossOrigin = "anonymous";
  image.src = await sharpCover(src);
  try {
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = SIZE;
    const g = canvas.getContext("2d", { willReadFrequently: true });
    if (!g) return null;
    g.imageSmoothingQuality = "high";
    g.drawImage(image, 0, 0, SIZE, SIZE);
    const { data } = g.getImageData(0, 0, SIZE, SIZE);
    const bar = Math.round(blackBars(data, SIZE, SIZE) * SIZE);
    return pickColors(data.subarray(bar * SIZE * 4, data.length - bar * SIZE * 4));
  } catch {
    return null;
  }
}

/** The colours a map gets from the song's cover; null when it cannot be read. */
export function coverColors(src: string | null | undefined): Promise<HandColors | null> {
  if (!src) return Promise.resolve(null);
  let found = known.get(src);
  if (!found) {
    if (known.size > 60) known.clear();
    const late = new Promise<null>((resolve) => setTimeout(() => resolve(null), PATIENCE_MS));
    found = Promise.race([read(src), late]);
    known.set(src, found);
    // No network now does not mean none the next time.
    void found.then((colors) => colors ?? known.delete(src));
  }
  return found;
}
