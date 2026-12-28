import { describe, expect, it, vi } from "vitest";
import { isSpotifyLink, rankFor, readSpotifyTrack, searchSpotify } from "./spotify";
import type { YouTubeItem } from "./types";

const ID = "4cOdK2wGLETKBW3PvgPWqT";
const page = (entity: unknown) =>
  `<html><script id="__NEXT_DATA__" type="application/json">${JSON.stringify({
    props: { pageProps: { state: { data: { entity } } } },
  })}</script></html>`;
const SONG = { title: "No Pole", artists: [{ name: "Don Toliver" }], duration: 188_000 };
const answers = (body: string, url = "") =>
  vi.fn(async () => ({ ok: true, url, text: async () => body }) as unknown as Response);
const item = (title: string, duration_s: number): YouTubeItem => ({
  id: title,
  url: `https://youtu.be/${title}`,
  title,
  artist: "Someone",
  track_title: title,
  channel: "Someone",
  duration_s,
  thumbnail_url: null,
});

describe("Spotify links", () => {
  it("knows a Spotify link", () => {
    expect(isSpotifyLink(` https://open.spotify.com/intl-pl/track/${ID}?si=x`)).toBe(true);
    expect(isSpotifyLink(`spotify:track:${ID}`)).toBe(true);
    expect(isSpotifyLink("https://youtu.be/abc")).toBe(false);
    expect(isSpotifyLink("spotify song")).toBe(false);
  });

  it.each([
    `https://open.spotify.com/track/${ID}?si=abc`,
    `https://open.spotify.com/intl-pl/track/${ID}`,
    `spotify:track:${ID}`,
  ])("reads the song of %s", async (link) => {
    const get = answers(page(SONG));
    expect(await readSpotifyTrack(link, get)).toEqual({
      title: "No Pole",
      artists: ["Don Toliver"],
      durationS: 188,
    });
    expect(get).toHaveBeenCalledWith(`https://open.spotify.com/embed/track/${ID}`, expect.anything());
  });

  it("follows a short link", async () => {
    const get = vi
      .fn()
      .mockResolvedValueOnce({ ok: true, url: `https://open.spotify.com/track/${ID}`, text: async () => "" })
      .mockResolvedValueOnce({ ok: true, url: "", text: async () => page(SONG) });
    expect((await readSpotifyTrack("https://spotify.link/AbC123", get)).title).toBe("No Pole");
  });

  it("says when the link is not a song, or Spotify does not answer", async () => {
    await expect(
      readSpotifyTrack("https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M", answers("")),
    ).rejects.toMatchObject({ code: "spotify_not_track" });
    const link = `spotify:track:${ID}`;
    await expect(readSpotifyTrack(link, answers("<html>"))).rejects.toMatchObject({ code: "spotify_failed" });
    const offline = vi.fn(async () => Promise.reject(new Error("offline")));
    await expect(readSpotifyTrack(link, offline)).rejects.toMatchObject({ code: "spotify_failed" });
  });

  it("puts the same recording first", () => {
    const track = { title: "No Pole", artists: ["Don Toliver"], durationS: 188 };
    const ranked = rankFor(track, [
      item("No Pole (Official Video)", 256),
      item("No Pole slowed", 188),
      item("No Pole", 188),
    ]);
    expect(ranked.map((i) => i.id)).toEqual(["No Pole", "No Pole slowed", "No Pole (Official Video)"]);
    // A remix is right when the song itself is one.
    const remix = { ...track, title: "No Pole Remix" };
    expect(rankFor(remix, [item("No Pole Remix", 188)])[0]).toMatchObject({
      track_title: "No Pole Remix",
      artist: "Don Toliver",
    });
  });

  it("searches with the artist and the title", async () => {
    const search = vi.fn(async () => [item("No Pole", 188)]);
    await searchSpotify(`spotify:track:${ID}`, search, answers(page(SONG)));
    expect(search).toHaveBeenCalledWith("Don Toliver No Pole");
  });
});
