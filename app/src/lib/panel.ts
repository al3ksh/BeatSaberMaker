// The panel's size, for what is drawn beside it. The same sums as `--lean` and `--panel` in index.css.

/** How far the panel's edge leans from the top of the window to its bottom. */
export const panelLean = () => Math.min(window.innerHeight * 0.12, 130);

export function panelWidth(): number {
  const body = window.innerWidth <= 1000 ? 276 : window.innerWidth >= 1500 ? 410 : 340;
  return body + panelLean() + 22;
}
