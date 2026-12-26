from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from rlgym_learn_algos.ppo.actor_critic import ActorCritic
from torch import Tensor

from .arch.earl_perceiver import EARLPerceiver
from .arch.util import mlp_layernorm_relu
from .constants import ActionSpaceType, ActionType, AgentID, ObsSpaceType, ObsType


class PebbleActorCritic(ActorCritic[AgentID, ObsType, ActionType]):
    def __init__(
        self,
        obs_space_type: ObsSpaceType,
        action_space_type: ActionSpaceType,
        device: torch.device,
    ):
        (query_feature_shape, *key_value_feature_shapes) = obs_space_type
        (_, num_action_outputs) = action_space_type
        assert len(query_feature_shape) == 1
        assert isinstance(query_feature_shape[0], int)
        key_value_features: list[int] = []
        for key_value_shape in key_value_feature_shapes:
            assert len(key_value_shape) == 2
            assert isinstance(key_value_shape[1], int)
            key_value_features.append(key_value_shape[1])
        super().__init__()
        self.earl = EARLPerceiver(
            query_features=query_feature_shape[0],
            key_value_features=tuple(key_value_features),
            query_preprocess_hidden_features=384,  # Nexto used 128
            key_value_preprocess_hidden_features=(256, 256, 256),  # Nexto used (128,)
            query_preprocess_output_features=None,  # Nexto used None
            key_value_preprocess_output_features=(
                None,
                None,
                None,
            ),  # Nexto used (None,)
            num_layers=2,  # Nexto used 2
            num_heads=4,  # Nexto used 4
            num_query_preprocess_layers=2,  # Nexto used 1
            num_key_value_preprocess_layers=(2, 2, 1),  # Nexto used 1
            num_postprocess_layers=2,  # Nexto used 0
            postprocess_hidden_features=384,  # Irrelevant for Nexto
            postprocess_output_features=384,  # Irrelevant for Nexto
            key_value_preprocess_carryover_masks=(
                None,
                None,
                None,
            ),  # Nexto used (None,)
        )
        self.actor_head = mlp_layernorm_relu(
            input_features=384,
            hidden_features=384,
            num_hidden_layers=1,
            output_features=num_action_outputs,
            raw_output=True,
        )
        self.critic = mlp_layernorm_relu(
            input_features=384,
            hidden_features=384,
            num_hidden_layers=2,
            output_features=1,
            raw_output=True,
        )

    def get_actions(
        self,
        agent_id_list: list[AgentID],
        obs_list: list[ObsType],
        **kwargs: dict[str, Any],
    ) -> tuple[Iterable[ActionType], Tensor]:
        obs = torch.tensor(np.asarray(obs_list))

    def get_value_predictions(
        self, agent_id_list: list[AgentID], obs_list: list[ObsType] | Tensor
    ) -> Tensor:
        pass

    def get_backprop_data(
        self,
        agent_id_list: Sequence[AgentID],
        obs_list: Sequence[ObsType] | Tensor,
        action_list: Sequence[ActionType] | Tensor,
        **kwargs: dict[str, Any],
    ) -> tuple[Tensor, Tensor, Tensor]:
        pass

    def get_actor_parameter_vector(self) -> Tensor:
        pass

    def get_critic_parameter_vector(self) -> Tensor:
        pass
