import random
from typing import Any

import numpy as np
from rlgym.api import StateMutator
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import BALL_RADIUS, BLUE_TEAM

from ...constants import (
    SPAWN_BLUE_POS,
    SPAWN_BLUE_YAW,
    SPAWN_ORANGE_POS,
    SPAWN_ORANGE_YAW,
    AgentID,
)


class KickoffMutator(StateMutator[GameState[AgentID]]):
    def apply(self, state: GameState[AgentID], shared_info: dict[str, Any]) -> None:
        # Put ball in center
        state.ball.position = np.array([0, 0, BALL_RADIUS], dtype=np.float32)
        state.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

        # possible kickoff indices are shuffled
        spawn_idx = list(range(len(SPAWN_BLUE_POS)))
        random.shuffle(spawn_idx)

        blue_count = 0
        orange_count = 0
        for car in state.cars.values():
            if car.team_num == BLUE_TEAM:
                # select a unique spawn state from pre-determined values
                pos = SPAWN_BLUE_POS[spawn_idx[blue_count]]
                yaw = SPAWN_BLUE_YAW[spawn_idx[blue_count]]
                blue_count += 1
            else:
                # select a unique spawn state from pre-determined values
                pos = SPAWN_ORANGE_POS[spawn_idx[orange_count]]
                yaw = SPAWN_ORANGE_YAW[spawn_idx[orange_count]]
                orange_count += 1

            car.physics.position = pos
            car.physics.linear_velocity = np.zeros(3, dtype=np.float32)
            car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            car.physics.euler_angles = np.array([0, yaw, 0], dtype=np.float32)
            car.boost_amount = 100.0 / 3.0
