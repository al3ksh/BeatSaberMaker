import { CUT, calm } from "./motion";
import { panelLean, panelWidth } from "./panel";

const SWEEP_MS = 460;

/**
 * My Maps is the panel drawn out over the whole window. Leaving it, a still copy of the wall is
 * swept back to the panel's edge while the next page is already there; the picture of the map
 * being opened grows out of its card until it fills the window.
 */
export function leaveWall(card?: Element | null) {
  const wall = document.querySelector<HTMLElement>(".shell > .wall");
  if (!wall || calm()) return;
  const shell = wall.parentElement!;
  const [w, h] = [window.innerWidth, window.innerHeight];

  const copy = wall.cloneNode(true) as HTMLElement;
  copy.classList.add("still");
  copy.inert = true;
  copy.querySelectorAll("[data-testid]").forEach((node) => node.removeAttribute("data-testid"));
  const drawn = wall.querySelectorAll("canvas");
  copy.querySelectorAll("canvas").forEach((canvas, i) => {
    if (drawn[i].width && drawn[i].height) canvas.getContext("2d")?.drawImage(drawn[i], 0, 0);
  });

  const box = document.createElement("div");
  box.className = "grow";
  box.setAttribute("aria-hidden", "true");
  box.append(copy);
  shell.querySelectorAll(":scope > .grow").forEach((old) => old.remove());
  shell.append(box);
  copy.scrollTop = wall.scrollTop;

  const [lean, edge] = [panelLean(), panelWidth() + 40];
  const shape = (top: number, bottom: number) => ({
    clipPath: `polygon(0 0,${top}px 0,${bottom}px 100%,0 100%)`,
  });
  const sweep = copy.animate([shape(w + lean, w), shape(edge, edge - lean)], {
    duration: SWEEP_MS,
    easing: CUT,
    fill: "forwards",
  });

  const img = card?.querySelector<HTMLImageElement>(".pic img");
  if (!img?.naturalWidth) {
    sweep.onfinish = () => box.remove();
    return;
  }
  // The whole picture at the size that fills the window, first shrunk and clipped to the card.
  const [r, shown] = [img.parentElement!.getBoundingClientRect(), img.getBoundingClientRect()];
  const fill = Math.max(w / img.naturalWidth, h / img.naturalHeight);
  const [iw, ih] = [img.naturalWidth * fill, img.naturalHeight * fill];
  const s = Math.max(shown.width / iw, shown.height / ih);
  const big = img.cloneNode() as HTMLImageElement;
  big.className = "zoom";
  Object.assign(big.style, {
    width: `${iw}px`,
    height: `${ih}px`,
    left: `${(w - iw) / 2}px`,
    top: `${(h - ih) / 2}px`,
  });
  box.append(big);
  const [x, y] = [r.left + r.width / 2 - w / 2, r.top + r.height / 2 - h / 2];
  big.animate(
    [
      {
        transform: `translate(${x}px,${y}px) scale(${s})`,
        clipPath: `inset(${(ih - r.height / s) / 2}px ${(iw - r.width / s) / 2}px round ${9 / s}px)`,
      },
      { transform: "none", clipPath: "inset(0px 0px round 0px)" },
    ],
    { duration: SWEEP_MS, easing: CUT, fill: "forwards" },
  ).onfinish = () => {
    box.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 320, fill: "forwards" }).onfinish = () =>
      box.remove();
  };
}
