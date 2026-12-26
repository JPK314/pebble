from typing import Literal

import numpy as np
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import BALL_RADIUS

# Training constants
REPEAT_TICKS = 4


# Config object types
type AgentID = int
type ObsType = tuple[
    np.ndarray[tuple[int], np.dtype[np.float16]],  # q
    np.ndarray[tuple[int, int], np.dtype[np.float16]],  # kv for ball(s?)
    np.ndarray[tuple[int, int], np.dtype[np.float16]],  # kv for cars
    np.ndarray[tuple[int, int], np.dtype[np.float16]],  # kv for boosts
    np.ndarray[tuple[int], np.dtype[np.bool_]],  # action mask
]
type ActionType = np.ndarray[tuple[Literal[90]], np.dtype[np.int64]]
type EngineActionType = np.ndarray[tuple[Literal[8]], np.dtype[np.generic]]
type RewardType = float
type StateType = GameState[AgentID]
type ObsSpaceType = tuple[tuple[int | str, ...], ...]
type ActionSpaceType = tuple[str, int]


# Field info

## Spawn positions / orientations
SPAWN_BLUE_POS = np.array(
    [
        [-4096, -5120, 17],
        [4096, -5120, 17],
        [-512, -7680, 17],
        [512, -7680, 17],
        [0, -9216, 17],
        [-5376, -9216, 17],
        [-4608, -9216, 17],
        [-3840, -9216, 17],
        [3840, -9216, 17],
        [4608, -9216, 17],
        [5376, -9216, 17],
    ],
    dtype=np.float32,
)
SPAWN_BLUE_YAW = [
    0.25 * np.pi,
    0.75 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
]
SPAWN_ORANGE_POS = np.array(
    [
        [4096, 5120, 17],
        [-4096, 5120, 17],
        [512, 7680, 17],
        [-512, 7680, 17],
        [0, 9216, 17],
        [5376, 9216, 17],
        [4608, 9216, 17],
        [3840, 9216, 17],
        [-3840, 9216, 17],
        [-4608, 9216, 17],
        [-5376, 9216, 17],
    ],
    dtype=np.float32,
)
SPAWN_ORANGE_YAW = [
    -0.75 * np.pi,
    -0.25 * np.pi,
    -0.5 * np.pi,
    -0.5 * np.pi,
    -0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
    0.5 * np.pi,
]

## Boost positions / sizes
BOOST_LOCATIONS = np.array(
    (
        (-7168.0, -9216.0),
        (-4284.0, -9216.0),
        (-2898.0, -9216.0),
        (0.0, -9216.0),
        (2898.0, -9216.0),
        (4284.0, -9216.0),
        (7168.0, -9216.0),
        (-1792.0, -8836.0),
        (1792.0, -8836.0),
        (-5888.0, -7768.0),
        (-3675.0, -7768.0),
        (-1792.0, -7768.0),
        (1792.0, -7768.0),
        (3675.0, -7768.0),
        (5888.0, -7768.0),
        (0.0, -7186.0),
        (-7680.0, -6144.0),
        (7680.0, -6144.0),
        (0.0, -5776.0),
        (-4398.0, -5720.0),
        (-1792.0, -5720.0),
        (1792.0, -5720.0),
        (4398.0, -5720.0),
        (-5888.0, -4696.0),
        (5888.0, -4696.0),
        (-2818.0, -4096.0),
        (-1792.0, -4096.0),
        (0.0, -4096.0),
        (1792.0, -4096.0),
        (2818.0, -4096.0),
        (-940.0, -3308.0),
        (940.0, -3308.0),
        (-7680.0, -3072.0),
        (7680.0, -3072.0),
        (-3318.0, -2484.0),
        (3318.0, -2484.0),
        (-1792.0, -2288.0),
        (0.0, -2288.0),
        (1792.0, -2288.0),
        (-5888.0, -1624.0),
        (5888.0, -1624.0),
        (-2048.0, -1036.0),
        (2048.0, -1036.0),
        (0.0, -1024.0),
        (-7680.0, 0.0),
        (-5120.0, 0.0),
        (-3584.0, 0.0),
        (-1024.0, 0.0),
        (1024.0, 0.0),
        (3584.0, 0.0),
        (5120.0, 0.0),
        (7680.0, 0.0),
        (0.0, 1024.0),
        (-2048.0, 1036.0),
        (2048.0, 1036.0),
        (-5888.0, 1624.0),
        (5888.0, 1624.0),
        (-1792.0, 2288.0),
        (0.0, 2288.0),
        (1792.0, 2288.0),
        (-3318.0, 2484.0),
        (3318.0, 2484.0),
        (-7680.0, 3072.0),
        (7680.0, 3072.0),
        (-940.0, 3308.0),
        (940.0, 3308.0),
        (-2818.0, 4096.0),
        (-1792.0, 4096.0),
        (0.0, 4096.0),
        (1792.0, 4096.0),
        (2818.0, 4096.0),
        (-5888.0, 4696.0),
        (5888.0, 4696.0),
        (-4398.0, 5720.0),
        (-1792.0, 5720.0),
        (1792.0, 5720.0),
        (4398.0, 5720.0),
        (0.0, 5776.0),
        (-7680.0, 6144.0),
        (7680.0, 6144.0),
        (0.0, 7186.0),
        (-5888.0, 7768.0),
        (-3675.0, 7768.0),
        (-1792.0, 7768.0),
        (1792.0, 7768.0),
        (3675.0, 7768.0),
        (5888.0, 7768.0),
        (-1792.0, 8836.0),
        (1792.0, 8836.0),
        (-7168.0, 9216.0),
        (-4284.0, 9216.0),
        (-2898.0, 9216.0),
        (0.0, 9216.0),
        (2898.0, 9216.0),
        (4284.0, 9216.0),
        (7168.0, 9216.0),
    )
)

BIG_BOOST_INDICES = [0, 6, 25, 29, 44, 46, 49, 51, 66, 70, 89, 95]
SMALL_BOOST_INDICES = [
    idx for idx in range(BOOST_LOCATIONS.shape[0]) if idx not in BIG_BOOST_INDICES
]
BIG_BOOST_MASK = np.array(
    [idx in BIG_BOOST_INDICES for idx in range(BOOST_LOCATIONS.shape[0])]
)
SMALL_BOOST_MASK = np.array(
    [idx in SMALL_BOOST_INDICES for idx in range(BOOST_LOCATIONS.shape[0])]
)

BOOST_PAD_REORDERING = np.array(BIG_BOOST_INDICES + SMALL_BOOST_INDICES)
BOOST_PAD_REORDERING_INV = np.zeros(BOOST_PAD_REORDERING.shape, dtype=np.int32)
BOOST_PAD_REORDERING_INV[BOOST_PAD_REORDERING] = np.arange(
    len(BIG_BOOST_INDICES) + len(SMALL_BOOST_INDICES)
)

## Field dimensions
BACK_WALL_Y = 10240
BACK_WALL_X = 8192
CEILING_Z = 4136.222
# TODO: is this correct? I don't remember how I derived it
GOAL_THRESHOLD = BACK_WALL_Y + BALL_RADIUS + 4.25
