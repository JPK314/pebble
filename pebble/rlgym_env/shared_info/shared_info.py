from typing import Literal, TypedDict

import numpy as np

from ...constants import AgentID


class PebbleSharedInfo(TypedDict):
    prev_actions: dict[AgentID, np.ndarray[tuple[Literal[8]], np.dtype[np.float32]]]
    action_masks: dict[AgentID, np.ndarray[tuple[int], np.dtype[np.bool_]]]
