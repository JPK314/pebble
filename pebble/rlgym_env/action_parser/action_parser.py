# pyright: reportIncompatibleMethodOverride=false

import numpy as np
from rlgym.api import ActionParser
from rlgym.rocket_league.api import GameState

from ...constants import (
    ActionSpaceType,
    ActionType,
    AgentID,
    EngineActionType,
    StateType,
)
from ..shared_info import PebbleSharedInfo
from .lookup_table import get_lookup_table_and_masks


class PebbleActionParser(
    ActionParser[AgentID, ActionType, EngineActionType, StateType, ActionSpaceType]
):
    def __init__(self):
        super().__init__()
        (self._lookup_table, *_) = get_lookup_table_and_masks()

    def get_action_space(self, agent: AgentID) -> tuple[str, int]:
        return "discrete", len(self._lookup_table)

    def reset(
        self,
        agents: list[AgentID],
        initial_state: GameState,
        shared_info: PebbleSharedInfo,
    ) -> None:
        pass

    def parse_actions(
        self,
        actions: dict[AgentID, np.ndarray],
        state: GameState,
        shared_info: PebbleSharedInfo,
    ) -> dict[AgentID, np.ndarray]:
        parsed_actions = {}
        for agent, action in actions.items():
            # Action can have shape (Ticks, 1) or (Ticks)
            assert len(action.shape) == 1 or (
                len(action.shape) == 2 and action.shape[1] == 1
            )

            if len(action.shape) == 2:
                action = action.squeeze(1)

            parsed_actions[agent] = self._lookup_table[action]
        shared_info["prev_actions"] = parsed_actions
        return parsed_actions
