"""What the group light stages are built like.

MOTION, per environment: above: lamp -> the groups it hangs on, for what it lights. accents: flames. pairs: twins
that belong together beside those of `grouplights_table`.

STANDS, per environment: (kind, group, axis) of what the stage can move and the pictures (`bsmaker.pictures`)
leave alone. It stands at zero, as the stage is built, the same on both sides.
"""
MOTION = {
    "WeaveEnvironment": {
        "above": {},
        "accents": (),
        "pairs": (),
    },
    "PyroEnvironment": {
        "above": {},
        "accents": (12, 13),
        "pairs": (),
    },
    "EDMEnvironment": {
        "above": {0: (13,), 1: (12,), 2: (14,), 3: (15,), 4: (16,), 5: (17,)},
        "accents": (),
        "pairs": ((2, 3),),
    },
    "TheSecondEnvironment": {
        "above": {},
        "accents": (),
        "pairs": (),
    },
    "LizzoEnvironment": {
        "above": {8: (6,), 9: (7,)},
        "accents": (),
        "pairs": (),
    },
    "TheWeekndEnvironment": {
        "above": {1: (29,), 9: (8,), 10: (20, 40), 11: (20, 40), 12: (20, 40), 13: (20,), 14: (20,), 15: (21, 40), 16: (21, 40), 17: (21,), 18: (21,), 19: (21,), 22: (20,), 23: (21,), 29: (2,), 30: (2,), 31: (2,), 32: (2,), 33: (3,), 34: (3,), 35: (3,), 36: (3,)},
        "accents": (),
        "pairs": (),
    },
    "RockMixtapeEnvironment": {
        "above": {18: (20, 37), 19: (21, 37), 22: (29,), 23: (29,), 24: (25,), 26: (27,), 31: (35,), 32: (35,), 33: (36,), 34: (36,)},
        "accents": (),
        "pairs": (),
    },
    "Dragons2Environment": {
        "above": {1: (0,)},
        "accents": (),
        "pairs": (),
    },
    "Panic2Environment": {
        "above": {0: (2,), 1: (3,), 4: (5,), 6: (8,), 7: (8,), 13: (18,), 14: (19,)},
        "accents": (),
        "pairs": (),
    },
    "QueenEnvironment": {
        "above": {0: (1, 2, 3, 4), 5: (6, 7, 8, 9), 12: (11,), 14: (13,)},
        "accents": (),
        "pairs": (),
    },
    "LinkinPark2Environment": {
        "above": {1: (0,), 3: (2,), 5: (12,), 6: (17,), 7: (18,), 10: (4,), 15: (4,), 16: (4,)},
        "accents": (),
        "pairs": (),
    },
    "TheRollingStonesEnvironment": {
        "above": {0: (26, 31), 1: (26, 32), 12: (27, 33), 13: (27, 34), 22: (2, 3, 4, 5), 23: (6, 7, 8, 9), 28: (29,), 30: (38,), 37: (26,)},
        "accents": (),
        "pairs": (),
    },
    "LatticeEnvironment": {
        "above": {1: (0,), 3: (0, 1), 4: (0, 1), 5: (0, 1), 6: (0, 1), 8: (7,), 10: (7, 8), 11: (7, 8), 12: (7, 8), 13: (7, 8), 15: (14,), 17: (14, 15), 18: (14, 15), 19: (14, 15), 20: (14, 15), 22: (21,), 24: (21, 22), 25: (21, 22), 26: (21, 22), 27: (21, 22)},
        "accents": (),
        "pairs": ((17, 24), (19, 26), (20, 27)),
    },
    "DaftPunkEnvironment": {
        "above": {28: (14, 44), 29: (14, 44), 30: (14, 44), 31: (14, 44), 32: (15, 45), 33: (15, 45), 34: (15, 45), 35: (15, 45), 36: (16, 46), 37: (16, 46), 38: (16, 46), 39: (16, 46), 40: (17, 47), 41: (17, 47), 42: (17, 47), 43: (17, 47)},
        "accents": (),
        "pairs": ((19, 20), (23, 24), (3, 5), (7, 9)),
    },
    "HipHopEnvironment": {
        "above": {7: (6,), 9: (8,), 11: (10,), 13: (12,), 20: (21,), 23: (24,), 26: (27,), 29: (30,), 35: (34,), 36: (41,), 37: (41,), 38: (10,), 39: (12,)},
        "accents": (),
        "pairs": ((38, 39), (0, 1), (2, 5), (20, 26), (23, 29), (22, 28), (25, 31)),
    },
    "ColliderEnvironment": {
        "above": {0: (1,), 2: (0, 1), 3: (0, 1), 4: (0, 1), 5: (0, 1), 7: (9,), 8: (10,), 11: (7, 9), 12: (8, 10), 13: (7, 9), 14: (8, 10), 15: (7, 9), 16: (8, 10), 17: (7, 9), 18: (8, 10)},
        "accents": (),
        "pairs": ((15, 16), (17, 18)),
    },
    "BritneyEnvironment": {
        "above": {0: (1,), 2: (3,), 7: (6,), 9: (8,), 11: (14,), 18: (0, 1), 19: (2, 3)},
        "accents": (),
        "pairs": (),
    },
    "Monstercat2Environment": {
        "above": {1: (2,), 3: (4,), 6: (5,), 8: (7,), 10: (9,), 11: (0,), 12: (0,), 13: (0,), 21: (22, 23), 24: (25, 26), 27: (28, 29), 30: (31, 32)},
        "accents": (),
        "pairs": ((22, 25), (23, 26), (28, 31), (29, 32)),
    },
    "MetallicaEnvironment": {
        "above": {9: (1,), 10: (2,), 12: (1,), 13: (2,), 14: (1,), 15: (2,), 22: (1, 40), 23: (2, 41), 33: (26,), 34: (1,), 35: (2,)},
        "accents": (27, 28, 38, 39),
        "pairs": (),
    },
    "GridEnvironment": {
        "above": {1: (2,), 2: (1,), 3: (4,), 4: (3,), 5: (6,), 6: (5,), 7: (5, 6), 8: (1, 2), 9: (3, 4), 10: (46,), 11: (47,), 32: (41,), 33: (42,)},
        "accents": (),
        "pairs": (),
    },
    "ColdplayEnvironment": {
        "above": {1: (30,), 2: (31,), 13: (32,), 14: (33,), 45: (47,), 46: (48,), 50: (49,)},
        "accents": (),
        "pairs": ((1, 2), (30, 31), (13, 14), (32, 33), (45, 46), (47, 48)),
    },
    "ProdigyEnvironment": {
        "above": {2: (3,), 4: (5,), 6: (2, 3), 7: (4, 5), 11: (10,), 12: (10, 11), 15: (16,), 17: (18,), 24: (8,), 25: (9,)},
        "accents": (),
        "pairs": ((2, 4), (3, 5)),
    },
    "PrismEnvironment": {
        "above": {6: (20,), 7: (21,), 9: (8,), 11: (10,), 14: (22,), 15: (23,), 16: (18,), 17: (19,), 18: (16,), 19: (17,)},
        "accents": (),
        "pairs": ((14, 15), (22, 23)),
    },
    "RockMixtape2Environment": {
        "above": {4: (2,), 5: (3,), 11: (10, 32), 12: (10, 32), 15: (33,), 16: (34,), 21: (19,), 22: (20,), 25: (23,), 26: (24,), 27: (6,), 28: (6,), 29: (7,), 30: (7,), 33: (15,), 34: (16,)},
        "accents": (),
        "pairs": ((35, 36),),
    },
    "HipHopMixtape2Environment": {
        "above": {8: (6,), 9: (7,), 10: (6,), 11: (7,), 19: (18,), 23: (26,), 24: (27,), 28: (29,), 30: (31,)},
        "accents": (),
        "pairs": (),
    },
    "Halloween2026Environment": {
        "above": {2: (12, 26), 3: (12, 26), 4: (12, 26), 5: (12,), 6: (12,), 7: (13, 26), 8: (13, 26), 9: (13, 26), 10: (13,), 11: (13,), 14: (12,), 15: (13,), 16: (0,), 17: (0,), 18: (0,), 19: (0,), 20: (1,), 21: (1,), 22: (1,), 23: (1,), 34: (33,), 36: (35,), 37: (13,), 41: (31,), 42: (32,)},
        "accents": (),
        "pairs": ((31, 32), (43, 44)),
    },
}

STANDS = {
    "LatticeEnvironment": tuple((kind, group, axis) for kind, axis in (("rotation", 0), ("rotation", 2), ("translation", 1))
                                for group in (2, 9, 16, 23)),  # the transforms of the four rows of cubes
    "MetallicaEnvironment": tuple(("translation", 21, axis) for axis in range(3)),  # where the lower bolts start
    "ColdplayEnvironment": tuple(("translation", 6, axis) for axis in range(3)),
}
