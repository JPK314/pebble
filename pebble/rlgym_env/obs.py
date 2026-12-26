# pyright: reportIncompatibleMethodOverride=false

import numpy as np
from rlgym.api import ObsBuilder
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import (
    BLUE_TEAM,
    CAR_MAX_ANG_VEL,
    CAR_MAX_SPEED,
    ORANGE_TEAM,
)

from ..constants import BIG_BOOST_MASK, BOOST_LOCATIONS, AgentID, ObsSpaceType, ObsType
from .action_parser.lookup_table import get_action_mask, get_lookup_table_and_masks
from .shared_info import PebbleSharedInfo

Q_POS = slice(0, 3)
Q_LIN_VEL = slice(3, 6)
Q_ANG_VEL = slice(6, 9)
Q_FW = slice(9, 12)
Q_UP = slice(12, 15)
(
    Q_SPEED,
    Q_BOOST,
    Q_DEMO_TIMER,
    Q_ON_GROUND,
    Q_BOOST_ACTIVE_TIME,
    Q_HANDBRAKE_VALUE,
    Q_HAS_JUMPED,
    Q_JUMP_TIME,
    Q_SUPERSONIC_TIME,
    Q_HAS_FLIPPED,
    Q_HAS_DOUBLE_JUMPED,
    Q_AIR_TIME_SINCE_JUMP,
    Q_FLIP_TIME,
    Q_IS_AUTOFLIPPING,
    Q_AUTOFLIP_TIMER,
    Q_AUTOFLIP_DIRECTION,
) = range(15, 31)
Q_FLIP_TORQUE = slice(31, 34)
Q_ACTIONS = slice(34, 42)

KV_BALL_POS = slice(0, 3)
KV_BALL_LIN_VEL = slice(3, 6)
KV_BALL_ANG_VEL = slice(6, 9)
KV_BALL_SPEED = 9

(KV_CAR_IS_MATE, KV_CAR_IS_OPP) = range(2)
KV_CAR_POS = slice(2, 5)
KV_CAR_LIN_VEL = slice(5, 8)
KV_CAR_ANG_VEL = slice(8, 11)
KV_CAR_FW = slice(11, 14)
KV_CAR_UP = slice(14, 17)
(
    KV_CAR_SPEED,
    KV_CAR_BOOST,
    KV_CAR_DEMO_TIMER,
    KV_CAR_ON_GROUND,
) = range(17, 21)

KV_BOOST_ABSPOS = slice(0, 3)
KV_BOOST_RELPOS = slice(3, 6)
(KV_BOOST_AMOUNT, KV_BOOST_TIMER) = range(6, 8)

INV_BOOST_LOCATIONS = BOOST_LOCATIONS * np.array([-1, -1, 1])
BOOST_VALUES = np.ones(BOOST_LOCATIONS.shape[0]) * 0.12
BOOST_VALUES[BIG_BOOST_MASK] = 1.0
INV_BOOST_VALUES = BOOST_VALUES
BOOST_STD = 100.0
POS_STD = CAR_MAX_SPEED * 2.0
VEL_STD = CAR_MAX_SPEED
ANG_STD = CAR_MAX_ANG_VEL
DEMO_TIMER_STD = 3.0
SUPERSONIC_TIME_CLAMP = 1.0
BOOST_ACTIVE_TIME_CLAMP = 0.1
FLIP_TIME_CLAMP = 0.95
AIR_TIME_SINCE_JUMP_CLAMP = 1.25
BOOST_LOCATIONS_STANDARDIZED = BOOST_LOCATIONS / POS_STD
INV_BOOST_LOCATIONS_STANDARDIZED = INV_BOOST_LOCATIONS / POS_STD
BOOST_TIMER_STD = 10.0


class PebbleObs(
    ObsBuilder[
        AgentID,
        ObsType,
        GameState[AgentID],
        ObsSpaceType,
    ]
):
    def __init__(self):
        super().__init__()
        self._masks = get_lookup_table_and_masks()[1:]

    def get_obs_space(self, agent: AgentID) -> ObsSpaceType:
        return ((42,), ("E", 9), ("E", 21), ("E", 8))

    def reset(
        self,
        agents: list[AgentID],
        initial_state: GameState[AgentID],
        shared_info: PebbleSharedInfo,
    ):
        self.n_players = len(initial_state.cars.keys())
        self.n_boosts = len(BOOST_LOCATIONS)

    def build_obs(
        self,
        agents: list[AgentID],
        state: GameState[AgentID],
        shared_info: PebbleSharedInfo,
    ) -> dict[AgentID, ObsType]:
        obs = {}
        for agent_id in agents:
            agent_obs = self.build_agent_obs(agent_id, state, shared_info)
            shared_info["action_masks"][agent_id] = agent_obs[4]
            obs[agent_id] = agent_obs
        return obs

    def build_agent_obs(
        self,
        cur_agent: AgentID,
        state: GameState[AgentID],
        shared_info: PebbleSharedInfo,
    ) -> ObsType:
        # self
        q = np.zeros(42, dtype=np.float16)

        kv_ball = np.zeros((1, 22), dtype=np.float16)
        kv_car = np.zeros((self.n_players - 1, 22), dtype=np.float16)
        kv_boost = np.zeros((self.n_boosts, 8), dtype=np.float16)

        # populate q
        cur_car = state.cars[cur_agent]
        inverted = cur_car.team_num == ORANGE_TEAM

        ## add self to q
        if inverted:
            car_data = cur_car.inverted_physics
        else:
            car_data = cur_car.physics
        q[Q_POS] = car_data.position / POS_STD
        q[Q_LIN_VEL] = car_data.linear_velocity / VEL_STD
        q[Q_ANG_VEL] = car_data.angular_velocity / ANG_STD
        q[Q_FW] = car_data.forward
        q[Q_UP] = car_data.up
        q[Q_SPEED] = np.linalg.norm(car_data.linear_velocity) / VEL_STD
        q[Q_BOOST] = cur_car.boost_amount / BOOST_STD
        q[Q_DEMO_TIMER] = cur_car.demo_respawn_timer / DEMO_TIMER_STD
        q[Q_ON_GROUND] = cur_car.on_ground
        q[Q_BOOST_ACTIVE_TIME] = np.fmin(
            BOOST_ACTIVE_TIME_CLAMP, cur_car.boost_active_time
        )
        q[Q_HANDBRAKE_VALUE] = cur_car.handbrake
        q[Q_HAS_JUMPED] = cur_car.has_jumped
        q[Q_JUMP_TIME] = cur_car.jump_time
        q[Q_SUPERSONIC_TIME] = np.fmin(SUPERSONIC_TIME_CLAMP, cur_car.supersonic_time)
        q[Q_HAS_FLIPPED] = cur_car.has_flipped
        q[Q_HAS_DOUBLE_JUMPED] = cur_car.has_double_jumped
        q[Q_AIR_TIME_SINCE_JUMP] = (
            np.fmin(AIR_TIME_SINCE_JUMP_CLAMP, cur_car.air_time_since_jump)
            / AIR_TIME_SINCE_JUMP_CLAMP
        )
        q[Q_FLIP_TIME] = np.fmin(FLIP_TIME_CLAMP, cur_car.flip_time)
        q[Q_IS_AUTOFLIPPING] = cur_car.is_autoflipping
        q[Q_AUTOFLIP_TIMER] = cur_car.autoflip_timer
        q[Q_AUTOFLIP_DIRECTION] = cur_car.autoflip_direction
        q[Q_FLIP_TORQUE] = cur_car.flip_torque
        q[Q_ACTIONS] = shared_info["prev_actions"][cur_agent]

        # add ball to kv_ball
        if inverted:
            ball = state.inverted_ball
        else:
            ball = state.ball
        kv_ball[0, KV_BALL_POS] = ball.position / POS_STD
        kv_ball[0, KV_BALL_LIN_VEL] = ball.linear_velocity / VEL_STD
        kv_ball[0, KV_BALL_ANG_VEL] = ball.angular_velocity / ANG_STD
        kv_ball[0, KV_BALL_SPEED] = np.linalg.norm(ball.linear_velocity) / VEL_STD

        # add other players to kv_car
        n = 0

        for agent, car in state.cars.items():
            if cur_agent == agent:
                continue
            if inverted:
                car_data = car.inverted_physics
            else:
                car_data = car.physics
            if cur_car.team_num == car.team_num:
                kv_car[n, KV_CAR_IS_MATE] = 1
            else:
                kv_car[n, KV_CAR_IS_OPP] = 1
            kv_car[n, KV_CAR_POS] = car_data.position / POS_STD
            kv_car[n, KV_CAR_LIN_VEL] = car_data.linear_velocity / VEL_STD
            kv_car[n, KV_CAR_ANG_VEL] = car_data.angular_velocity / ANG_STD
            kv_car[n, KV_CAR_FW] = car_data.forward
            kv_car[n, KV_CAR_UP] = car_data.up
            kv_car[n, KV_CAR_SPEED] = np.linalg.norm(car_data.linear_velocity) / VEL_STD
            kv_car[n, KV_CAR_BOOST] = car.boost_amount / BOOST_STD
            kv_car[n, KV_CAR_DEMO_TIMER] = car.demo_respawn_timer / DEMO_TIMER_STD
            kv_car[n, KV_CAR_ON_GROUND] = car.on_ground
            n += 1

        # add boosts to kv_boost
        if state.cars[cur_agent].team_num == BLUE_TEAM:
            boost_locations = BOOST_LOCATIONS_STANDARDIZED
            boost_values = BOOST_VALUES
            boost_timers = state.boost_pad_timers
        else:
            boost_locations = INV_BOOST_LOCATIONS_STANDARDIZED
            boost_values = INV_BOOST_VALUES
            boost_timers = state.inverted_boost_pad_timers

        kv_boost[:, KV_BOOST_ABSPOS] = boost_locations
        kv_boost[:, KV_BOOST_RELPOS] = boost_locations - q[Q_POS]
        kv_boost[:, KV_BOOST_AMOUNT] = boost_values
        kv_boost[:, KV_BOOST_TIMER] = boost_timers / BOOST_TIMER_STD
        return (
            q,
            kv_ball,
            kv_car,
            kv_boost,
            get_action_mask(state.cars[cur_agent], *self._masks),
        )
