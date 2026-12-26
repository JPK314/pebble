from typing import cast

import torch
from torch import nn
from torch.nn.init import xavier_uniform_

from .util import mlp_layernorm_relu


# Modified from https://github.com/Rolv-Arild/EARL-pytorch/blob/master/earl_pytorch/model/earl_perceiver.py
class EARLPerceiverBlock(nn.Module):
    def __init__(
        self,
        query_features,
        num_heads,
        key_value_features=None,
        feedforward_hidden_features=None,
        concatenate=False,
        use_norm=True,
    ):
        super().__init__()
        if key_value_features is None:
            key_value_features = query_features
        if feedforward_hidden_features is None:
            feedforward_hidden_features = 4 * query_features

        self.concatenate = concatenate

        # Layers
        self.attention = nn.MultiheadAttention(
            query_features,
            num_heads,
            batch_first=True,
            kdim=key_value_features,
            vdim=key_value_features,
        )
        self.feedforward_input = nn.Linear(
            (1 + self.concatenate) * query_features,
            feedforward_hidden_features,
        )
        self.feedforward_output = nn.Linear(
            feedforward_hidden_features,
            (1 + self.concatenate) * query_features,
        )

        self.activation = nn.ReLU()

        self.use_norm = use_norm
        if use_norm:
            self.query_norm = nn.LayerNorm(query_features)
            self.key_value_norm = nn.LayerNorm(key_value_features)
            self.feedforward_norm = nn.LayerNorm(
                (1 + self.concatenate) * query_features
            )
        else:
            self.query_norm = nn.Identity()
            self.key_value_norm = nn.Identity()
            self.feedforward_norm = nn.Identity()

        self._reset_parameters()

    def _reset_parameters(self):
        r"""Initialize transformer parameters using the PyTorch Transformer approach."""
        for parameter in self.parameters():
            if parameter.dim() > 1:
                xavier_uniform_(parameter)

    def forward(
        self,
        query,
        key_value,
        padding_mask=None,
        return_attention_weights=False,
    ):
        normalized_query = self.query_norm(query)
        normalized_key_value = self.key_value_norm(key_value)
        attention_output, attention_weights = self.attention(
            normalized_query,
            normalized_key_value,
            normalized_key_value,
            key_padding_mask=padding_mask,
            need_weights=return_attention_weights,
        )

        query = (
            torch.cat((query, attention_output), dim=-1)
            if self.concatenate
            else query + attention_output
        )

        normalized_feedforward_input = self.feedforward_norm(query)
        feedforward_output = self.feedforward_output(
            self.activation(self.feedforward_input(normalized_feedforward_input))
        )

        query = query + feedforward_output

        return query, attention_weights


# AI disclosure: the below was written primarily by ChatGPT 6 Astra Medium
class KeyValueEncoder(nn.Module):
    def __init__(
        self,
        input_features: int,
        preprocess_hidden_features: int,
        num_preprocess_layers: int,
        preprocess_output_features: int | None,
        type_index: int,
        num_types: int,
        carryover_mask: list[bool] | None = None,
    ):
        super().__init__()
        if num_preprocess_layers > 0:
            self.preprocess = mlp_layernorm_relu(
                input_features,
                preprocess_hidden_features,
                num_preprocess_layers - 1,
                preprocess_output_features,
                raw_output=False,
            )
            preprocess_output_features = (
                preprocess_output_features or preprocess_hidden_features
            )
        else:
            self.preprocess = nn.Identity()
            preprocess_output_features = input_features

        if carryover_mask is not None and len(carryover_mask) != input_features:
            raise ValueError("Carryover mask length must match input_features")

        carryover_indices = (
            []
            if carryover_mask is None
            else [
                feature_index
                for feature_index, keep_feature in enumerate(carryover_mask)
                if keep_feature
            ]
        )
        self.register_buffer(
            "carryover_indices",
            torch.tensor(carryover_indices, dtype=torch.long),
        )

        num_type_features = num_types if num_types > 1 else 0
        type_encoding = torch.zeros(num_type_features)
        if num_type_features:
            type_encoding[type_index] = 1

        self.register_buffer("type_encoding", type_encoding)

        self.output_features = (
            preprocess_output_features + num_type_features + len(carryover_indices)
        )

    def forward(self, entities: torch.Tensor) -> torch.Tensor:
        embedding = self.preprocess(entities)
        embedding_parts = []
        type_encoding = cast(torch.Tensor, self.type_encoding)
        if type_encoding.numel():
            type_encoding = type_encoding.to(dtype=embedding.dtype)
            embedding_parts.append(type_encoding.expand(*embedding.shape[:-1], -1))

        embedding_parts.append(embedding)

        carryover_indices = cast(torch.Tensor, self.carryover_indices)
        if carryover_indices.numel():
            carryover_features = entities.index_select(-1, carryover_indices)
            embedding_parts.append(carryover_features.to(dtype=embedding.dtype))

        return (
            embedding
            if len(embedding_parts) == 1
            else torch.cat(embedding_parts, dim=-1)
        )


class EARLPerceiver(nn.Module):
    def __init__(
        self,
        query_features: int,  # Nexto used 32 (I have 42)
        key_value_features: tuple[int, ...],  # Nexto used (24,) (I have (22,8))
        query_preprocess_hidden_features: int = 256,  # Nexto used 128
        key_value_preprocess_hidden_features: tuple[int, ...] = (
            256,
        ),  # Nexto used 128
        query_preprocess_output_features: int | None = 256,  # Nexto used None
        key_value_preprocess_output_features: tuple[int | None, ...] = (
            256,
        ),  # Nexto used (None,)
        num_layers: int = 2,  # Nexto used 2
        num_heads: int = 4,  # Nexto used 4
        num_query_preprocess_layers: int = 1,  # Nexto used 1
        num_key_value_preprocess_layers: tuple[int, ...] = (1,),  # Nexto used (1,)
        num_postprocess_layers: int = 0,  # Nexto used 0
        postprocess_hidden_features: int = 256,  # Unused if num_postprocess_layers = 0
        postprocess_output_features: int = 256,  # Unused if num_postprocess_layers = 0
        key_value_preprocess_carryover_masks: tuple[list[bool] | None, ...] = (
            None,
        ),  # Nexto used (None,)
        return_attention_weights=False,
    ):
        """
        EARLPerceiver uses a fixed number of query embeddings that attend to all inputs.

        For a fixed query count, this reduces attention complexity from O(n^2)
        to O(n), improving performance particularly on CPU.

        :param query_features: Number of features in each query input.
        :param key_value_features: Number of input features for each key/value entity type.
        :param query_preprocess_hidden_features: Hidden width of query preprocessing.
        :param key_value_preprocess_hidden_features: Hidden preprocessing width for each key/value entity type.
        :param query_preprocess_output_features: Output width of query preprocessing.
        :param key_value_preprocess_output_features: Output preprocessing width for each key/value entity type.
        :param num_layers: Number of attention blocks.
        :param num_heads: Number of attention heads in each block.
        :param num_query_preprocess_layers: Query preprocessing layer-count setting.
        :param num_key_value_preprocess_layers: Preprocessing layer-count setting for each key/value entity type.
        :param num_postprocess_layers: Number of hidden dense layers after the attention blocks.
        :param postprocess_hidden_features: Hidden width of postprocessing.
        :param postprocess_output_features: Output width of postprocessing.
        :param key_value_preprocess_carryover_masks: Boolean feature-selection mask for each key/value entity type; selected raw features are appended to the preprocessing output.
        :param return_attention_weights: Whether to return attention weights from each block.
        """
        super().__init__()

        self.return_attention_weights = return_attention_weights

        if num_query_preprocess_layers > 0:
            self.query_preprocess = mlp_layernorm_relu(
                query_features,
                query_preprocess_hidden_features,
                num_query_preprocess_layers - 1,
                output_features=query_preprocess_output_features,
            )
            if query_preprocess_output_features is None:
                query_preprocess_output_features = query_preprocess_hidden_features
        else:
            self.query_preprocess = nn.Identity()
            query_preprocess_output_features = query_features

        self.key_value_encoders = nn.ModuleList(
            [
                KeyValueEncoder(
                    input_features,
                    preprocess_hidden_features,
                    num_preprocess_layers,
                    preprocess_output_features,
                    type_index,
                    len(key_value_features),
                    carryover_mask,
                )
                for type_index, (
                    input_features,
                    preprocess_hidden_features,
                    num_preprocess_layers,
                    preprocess_output_features,
                    carryover_mask,
                ) in enumerate(
                    zip(
                        key_value_features,
                        key_value_preprocess_hidden_features,
                        num_key_value_preprocess_layers,
                        key_value_preprocess_output_features,
                        key_value_preprocess_carryover_masks,
                        strict=True,
                    )
                )
            ]
        )

        encoder_output_features = tuple(
            encoder.output_features for encoder in self.key_value_encoders
        )
        assert len(set(encoder_output_features)) == 1, (
            f"The output feature counts for the different key/value entity types are {encoder_output_features}. Because all preprocessed entities go through the same attention blocks, they must all have the same feature width."
        )

        self.blocks = nn.ModuleList(
            [
                EARLPerceiverBlock(
                    query_preprocess_output_features,
                    num_heads,
                    encoder_output_features[0],
                )
                for _ in range(num_layers)
            ]
        )

        if num_postprocess_layers > 0:
            self.postprocess = mlp_layernorm_relu(
                query_preprocess_output_features,
                postprocess_hidden_features,
                num_postprocess_layers - 1,
                output_features=postprocess_output_features,
                raw_output=True,
            )
        else:
            self.postprocess = nn.Identity()

    def forward(
        self,
        query_entities: torch.Tensor,
        key_value_entities: tuple[torch.Tensor, ...],
        key_value_padding_masks: tuple[torch.Tensor | None, ...] | None = None,
    ):
        if key_value_padding_masks is None:
            entity_padding_masks = (None,) * len(self.key_value_encoders)
        else:
            entity_padding_masks = key_value_padding_masks

        query_embedding = self.query_preprocess(query_entities)

        key_value_embedding_parts = [
            encoder(entities)
            for encoder, entities in zip(
                self.key_value_encoders, key_value_entities, strict=True
            )
        ]

        padding_mask = None

        if key_value_padding_masks is not None and any(
            entity_padding_mask is not None
            for entity_padding_mask in entity_padding_masks
        ):
            padding_mask = torch.cat(
                [
                    entity_padding_mask
                    if entity_padding_mask is not None
                    else torch.zeros(
                        embedding.shape[:-1],
                        dtype=torch.bool,
                        device=embedding.device,
                    )
                    for entity_padding_mask, embedding in zip(
                        entity_padding_masks,
                        key_value_embedding_parts,
                        strict=True,
                    )
                ],
                dim=-1,
            )

        key_value_embedding = torch.cat(key_value_embedding_parts, dim=-2)

        all_attention_weights = []
        for block in self.blocks:
            query_embedding, attention_weights = block(
                query_embedding,
                key_value_embedding,
                padding_mask=padding_mask,
                return_attention_weights=self.return_attention_weights,
            )
            if self.return_attention_weights:
                all_attention_weights.append(attention_weights)

        query_embedding = self.postprocess(query_embedding)

        return query_embedding, all_attention_weights or None
