/** Small pictures of the game's backgrounds, from the BSMG wiki (see assets/backgrounds/LICENSE). */
const FILES = import.meta.glob<string>("../assets/backgrounds/*.webp", {
  eager: true,
  query: "?url",
  import: "default",
});

export function backgroundPicture(environment: string): string | undefined {
  return FILES[`../assets/backgrounds/${environment.replace(/Environment$/, "")}.webp`];
}
