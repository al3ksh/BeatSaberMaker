import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { EMPTY_SONG, StepSong } from "./StepSong";

describe("StepSong", () => {
  it("searches YouTube, picks a song and lets go of it on a second click", async () => {
    const searchYouTube = vi.fn(async () => [
      {
        id: "1",
        url: "https://youtu.be/1",
        title: "Camellia - GHOST",
        artist: "Camellia",
        track_title: "GHOST",
        channel: "Camellia",
        duration_s: 240,
        thumbnail_url: null,
      },
    ]);
    (window as unknown as { bsm: unknown }).bsm = {
      searchYouTube,
      resolveYouTube: vi.fn(),
      pickAudioFile: vi.fn(),
    };
    const onChange = vi.fn();
    const { rerender } = render(
      <StepSong
        song={{
          sourceType: "youtube",
          sourcePathOrUrl: "",
          title: "",
          artist: "",
          coverPath: null,
          thumbnailUrl: null,
        }}
        onChange={onChange}
      />,
    );
    fireEvent.change(screen.getByPlaceholderText(/search|link/i), { target: { value: "ghost" } });
    fireEvent.submit(screen.getByRole("search"));
    await waitFor(() => expect(searchYouTube).toHaveBeenCalledWith("ghost"));
    fireEvent.click(await screen.findByText("Camellia - GHOST"));
    expect(onChange).toHaveBeenCalledWith(
      expect.objectContaining({
        sourceType: "youtube",
        sourcePathOrUrl: "https://youtu.be/1",
        title: "GHOST",
        artist: "Camellia",
      }),
    );

    rerender(
      <StepSong
        song={{
          sourceType: "youtube",
          sourcePathOrUrl: "https://youtu.be/1",
          title: "GHOST",
          artist: "Camellia",
          coverPath: null,
          thumbnailUrl: null,
        }}
        onChange={onChange}
      />,
    );
    fireEvent.click(screen.getByRole("button", { pressed: true }));
    expect(onChange).toHaveBeenLastCalledWith(EMPTY_SONG);
  });

  it("picks the match of a Spotify link by itself", async () => {
    const link = "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT";
    const item = {
      id: "1",
      url: "https://youtu.be/1",
      title: "Don Toliver - No Pole [Official Audio]",
      artist: "Don Toliver",
      track_title: "No Pole",
      channel: "Don Toliver",
      duration_s: 188,
      thumbnail_url: null,
    };
    const searchYouTube = vi.fn(async () => [item, { ...item, id: "2", url: "https://youtu.be/2" }]);
    (window as unknown as { bsm: unknown }).bsm = { searchYouTube };
    const onChange = vi.fn();
    render(<StepSong song={EMPTY_SONG} onChange={onChange} />);
    fireEvent.change(screen.getByPlaceholderText(/spotify/i), { target: { value: link } });
    fireEvent.submit(screen.getByRole("search"));
    await waitFor(() =>
      expect(onChange).toHaveBeenCalledWith(
        expect.objectContaining({ sourcePathOrUrl: "https://youtu.be/1", title: "No Pole" }),
      ),
    );
    expect(searchYouTube).toHaveBeenCalledWith(link);
  });
});
