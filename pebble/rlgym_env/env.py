from rlgym.api import RLGym
from rlgym_tools.rocket_league.renderers.rocketsimvis_renderer import (
    RocketSimVisRenderer,
)

from ..constants import (
    ActionSpaceType,
    ActionType,
    AgentID,
    EngineActionType,
    ObsSpaceType,
    ObsType,
    RewardType,
    StateType,
)
from .action_parser import PebbleActionParser
from .done_conditions import pebble_termination_condition, pebble_truncation_condition
from .obs import PebbleObs
from .rewards import pebble_reward
from .shared_info import PebbleSharedInfoProvider
from .state_mutators import pebble_state_mutator
from .transition_engine import PebbleTransitionEngine

pebble_env: RLGym[
    AgentID,
    ObsType,
    ActionType,
    EngineActionType,
    RewardType,
    StateType,
    ObsSpaceType,
    ActionSpaceType,
] = RLGym(
    state_mutator=pebble_state_mutator,
    obs_builder=PebbleObs(),
    action_parser=PebbleActionParser(),
    reward_fn=pebble_reward,
    transition_engine=PebbleTransitionEngine(),
    termination_cond=pebble_termination_condition,
    truncation_cond=pebble_truncation_condition,
    shared_info_provider=PebbleSharedInfoProvider(),
    renderer=RocketSimVisRenderer(),
)
