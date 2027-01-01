import type { GameInfo, Games } from "../types";

/** Two CustomLevels paths that Windows takes for one. */
export function sameFolder(a: string, b: string): boolean {
  const plain = (p: string) => p.replace(/\//g, "\\").replace(/\\+$/, "").toLowerCase();
  return plain(a) === plain(b);
}

/** Another copy of the game that was played after the one the maps go to. */
export function newerGame({ current, games }: Games): GameInfo | null {
  if (!current) return null;
  let newest: GameInfo | null = null;
  for (const game of games) {
    if (sameFolder(game.realFolder ?? game.customLevels, current.realFolder ?? current.customLevels)) continue;
    if ((game.lastPlayed ?? 0) > ((newest ?? current).lastPlayed ?? 0)) newest = game;
  }
  return newest;
}
