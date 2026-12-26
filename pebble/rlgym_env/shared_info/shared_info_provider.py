# pyright: reportIncompatibleMethodOverride=false

from typing import Any

import numpy as np
from rlgym.api import SharedInfoProvider
from rlgym.rocket_league.api import GameState

from ...constants import AgentID
from .shared_info import PebbleSharedInfo


class PebbleSharedInfoProvider(SharedInfoProvider[AgentID, GameState]):
    def create(self, shared_info: dict[str, Any]) -> PebbleSharedInfo:
        return {"prev_actions": {}, "action_masks": {}}

    def set_state(
        self,
        agents: list[AgentID],
        initial_state: GameState,
        shared_info: PebbleSharedInfo,
    ) -> PebbleSharedInfo:
        info: PebbleSharedInfo = {"prev_actions": {}, "action_masks": {}}
        for agent in agents:
            info["prev_actions"][agent] = np.array([0] * 8)
        return info

    def step(
        self, agents: list[AgentID], state: GameState, shared_info: PebbleSharedInfo
    ) -> PebbleSharedInfo:
        return shared_info
