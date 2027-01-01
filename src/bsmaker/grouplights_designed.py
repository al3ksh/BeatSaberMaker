"""Light group ids of backgrounds whose groups are picked by hand.

Group ids, their names and what they can do: KivalEvan/BeatSaber-JSMap (MIT). Only groups that surely
give light are used (no masks, scales or effects). Rows are in the shape of bsmaker.grouplights_table.
"""


def _row(pairs: tuple, singles: tuple) -> dict:
    """pairs: (left, right), the ones that stay lit first."""
    return {"color": tuple((a, b, 1.0) for pair in pairs for a, b in (pair, pair[::-1]))
                     + tuple((g, None, 1.0) for g in singles)}


DESIGNED = {
    # lasers, pipe organ, small lights, spotlights, windows, speakers, windows, organ, monitors;
    # centrepiece, skull, rocks, water
    "RockMixtape2Environment": _row(
        ((21, 22), (15, 16), (25, 26), (8, 9), (27, 29), (4, 5), (28, 30), (33, 34), (0, 1), (35, 36)),
        (11, 12, 13, 31, 17, 18)),
    # lasers, houses, vinyls, roofs, trees, cars, flowers; dance floor, runway, boombox, clouds, fence,
    # door, cassette
    "HipHopMixtape2Environment": _row(
        ((28, 30), (8, 9), (23, 24), (10, 11), (14, 15), (16, 17), (12, 13)),
        (2, 32, 4, 19, 5, 25, 3, 20)),
    # side lights, background, house fronts, roofs, obelisks, fences, beams, ghosts; the big ghost
    "Halloween2026Environment": _row(
        ((16, 20), (24, 25), (2, 7), (17, 21), (14, 15), (3, 8), (29, 30), (4, 9), (18, 22), (41, 42),
         (5, 10), (27, 28), (6, 11), (19, 23), (34, 36)),
        (37,)),
}
