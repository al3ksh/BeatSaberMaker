import { useEffect, useState } from "react";
import type { Games } from "../types";

const NONE: Games = { current: null, games: [] };

/** The copies of the game, read again on focus: a mod may have been installed meanwhile. */
export function useGames(customLevels?: string): Games {
  const [games, setGames] = useState<Games>(NONE);

  useEffect(() => {
    let active = true;
    let asked = 0;
    async function load() {
      const ask = ++asked;
      try {
        const found = await window.bsm?.getGames?.();
        if (found && active && ask === asked) setGames(found);
      } catch {
        // Unknown games block nothing.
        if (active && ask === asked) setGames(NONE);
      }
    }
    void load();
    window.addEventListener("focus", load);
    return () => {
      active = false;
      window.removeEventListener("focus", load);
    };
  }, [customLevels]);

  return games;
}
