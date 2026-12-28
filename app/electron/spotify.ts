import { EngineError } from "./engineManager";
import type { YouTubeItem } from "./types";

/**
 * A Spotify link names a song; the sound comes from YouTube. The public page of a track tells its
 * title, artists and length without an account, which is enough to find the same recording.
 */
export interface SpotifyTrack {
  title: string;
  artists: string[];
  durationS: number | null;
}

type Fetch = (url: string, init?: RequestInit) => Promise<Response>;

const TRACK = /(?:open\.spotify\.com\/(?:intl-[a-z-]+\/)?(?:embed\/)?track\/|spotify:track:)([A-Za-z0-9]{22})/i;
const SHORT = /^https?:\/\/(?:spotify\.link|spotify\.app\.link)\/[\w-]+/i;
const TIMEOUT_MS = 15_000;
/** Other versions of a song, wrong unless its own title says so. */
const VERSIONS =
  /\b(live|cover|remix|karaoke|instrumental|slowed|sped|speed up|nightcore|8d|reverb|bass boosted|acapella|reaction|tutorial|loop|1 hour)\b/gi;

export function isSpotifyLink(text: string): boolean {
  return /^(?:https?:\/\/(?:open\.spotify\.com|spotify\.link|spotify\.app\.link)\/|spotify:)/i.test(text.trim());
}

async function get(url: string, fetchFn: Fetch): Promise<Response> {
  try {
    const res = await fetchFn(url, { signal: AbortSignal.timeout(TIMEOUT_MS) });
    if (res.ok) return res;
  } catch {
    // Offline or too slow: the same message.
  }
  throw new EngineError("spotify_failed");
}

export async function readSpotifyTrack(link: string, fetchFn: Fetch = fetch): Promise<SpotifyTrack> {
  let id = TRACK.exec(link)?.[1];
  const short = SHORT.exec(link.trim());
  if (!id && short) {
    const res = await get(short[0], fetchFn);
    id = (TRACK.exec(res.url) ?? TRACK.exec(await res.text()))?.[1];
  }
  if (!id) throw new EngineError("spotify_not_track");

  const page = await (await get(`https://open.spotify.com/embed/track/${id}`, fetchFn)).text();
  const json = /<script id="__NEXT_DATA__"[^>]*>(.*?)<\/script>/s.exec(page)?.[1];
  try {
    const entity = JSON.parse(json ?? "").props.pageProps.state.data.entity;
    const title = String(entity.title || entity.name || "").trim();
    if (!title) throw new Error("no title");
    return {
      title,
      artists: (entity.artists ?? []).map((a: { name?: string }) => a.name).filter(Boolean),
      durationS: Number.isFinite(entity.duration) ? entity.duration / 1000 : null,
    };
  } catch {
    throw new EngineError("spotify_failed");
  }
}

const versions = (text: string) => new Set((text.match(VERSIONS) ?? []).map((w) => w.toLowerCase()));

/** The same recording first: the same length, and not a live, slowed or cover version. */
export function rankFor(track: SpotifyTrack, items: YouTubeItem[]): YouTubeItem[] {
  const own = versions(track.title);
  const score = (item: YouTubeItem, place: number) => {
    const off =
      track.durationS === null || item.duration_s == null
        ? 20
        : Math.min(60, Math.abs(item.duration_s - track.durationS));
    const other = [...versions(item.title)].some((word) => !own.has(word));
    return Math.max(0, off - 2) + place * 1.5 + (other ? 40 : 0);
  };
  return items
    .map((item, place) => ({ item, score: score(item, place) }))
    .sort((a, b) => a.score - b.score)
    .map(({ item }) => ({ ...item, track_title: track.title, artist: track.artists.join(", ") || item.artist }));
}

export async function searchSpotify(
  link: string,
  search: (query: string) => Promise<YouTubeItem[]>,
  fetchFn: Fetch = fetch,
): Promise<YouTubeItem[]> {
  const track = await readSpotifyTrack(link, fetchFn);
  return rankFor(track, await search(`${track.artists.slice(0, 2).join(" ")} ${track.title}`.trim()));
}
