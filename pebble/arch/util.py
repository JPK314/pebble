from torch import nn


def mlp_layernorm_relu(
    input_features: int,
    hidden_features: int,
    num_hidden_layers: int,
    output_features: int | None = None,
    raw_output=False,
):
    layers = [
        nn.Linear(input_features, hidden_features),
        nn.LayerNorm(hidden_features),
        nn.ReLU(),
    ]
    for _ in range(num_hidden_layers):
        layers.extend(
            [
                nn.Linear(hidden_features, hidden_features),
                nn.LayerNorm(hidden_features),
                nn.ReLU(),
            ]
        )
    if output_features is not None:
        layers.append(nn.Linear(hidden_features, output_features))
        if not raw_output:
            layers.extend(
                [
                    nn.LayerNorm(output_features),
                    nn.ReLU(),
                ]
            )

    return nn.Sequential(*layers)
