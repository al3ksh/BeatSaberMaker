/** YouTube's small thumbnails are blurry in a full window: use the big one when the video has it. */
export function sharpCover(src: string, patienceMs = 700): Promise<string> {
  const id = /^https:\/\/i\d*\.ytimg\.com\/vi(?:_webp)?\/([\w-]+)\//.exec(src)?.[1];
  if (!id) return Promise.resolve(src);
  const big = `https://i.ytimg.com/vi/${id}/maxresdefault.jpg`;
  return new Promise((resolve) => {
    const image = new Image();
    // The same way as the readers of its colours, so it is loaded once.
    image.crossOrigin = "anonymous";
    const done = (url: string) => {
      clearTimeout(timer);
      resolve(url);
    };
    const timer = setTimeout(() => resolve(src), patienceMs);
    // A missing one still answers with a tiny grey picture.
    image.onload = () => done(image.naturalWidth >= 1000 ? big : src);
    image.onerror = () => done(src);
    image.src = big;
  });
}

/** How much of the height is a black bar at the top and at the bottom, 0 to 0.2. */
export function blackBars(pixels: ArrayLike<number>, width: number, height: number): number {
  const isBlack = (row: number) => {
    for (let x = 0; x < width; x++) {
      const i = (row * width + x) * 4;
      if (Math.max(pixels[i], pixels[i + 1], pixels[i + 2]) > 18) return false;
    }
    return true;
  };
  const limit = Math.floor(height * 0.2);
  let bar = 0;
  while (bar < limit && isBlack(bar) && isBlack(height - 1 - bar)) bar++;
  // A picture that is dark all the way in has no bars.
  return bar === limit ? 0 : bar / height;
}
