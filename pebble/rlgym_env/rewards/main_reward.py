from rlgym.api import RewardFunction
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.reward_functions import CombinedReward, GoalReward, TouchReward
from rlgym_tools.rocket_league.reward_functions.demo_reward import (
    DemoReward,
)
from rlgym_tools.rocket_league.reward_functions.velocity_player_to_ball_reward import (
    VelocityPlayerToBallReward,
)

from ...constants import AgentID

pebble_reward: RewardFunction[AgentID, GameState, float] = CombinedReward(
    (TouchReward(), 1),
    (VelocityPlayerToBallReward(), 0.1),
    (GoalReward(), 10),
    (DemoReward(), 1),
)
