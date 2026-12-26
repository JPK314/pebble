import numpy as np
from rlgym.rocket_league.api import Car

FRAC_1_SQRT_2 = np.sqrt(2) / 2


def get_lookup_table_and_masks() -> tuple[
    np.ndarray[tuple[int], np.dtype[np.float32]],
    np.ndarray[tuple[int], np.dtype[np.bool_]],
    np.ndarray[tuple[int], np.dtype[np.bool_]],
    np.ndarray[tuple[int], np.dtype[np.bool_]],
    np.ndarray[tuple[int], np.dtype[np.bool_]],
]:
    actions = []
    # Ground
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle, steer, 0, steer, 0, 0, boost, handbrake])
    n_ground_actions = len(actions)
    # Aerial
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:  # Only need roll for sideflip
                            continue
                        if pitch == roll == jump == 0:  # Duplicate with ground
                            continue
                        # Enable handbrake for potential wavedashes
                        handbrake = int(
                            jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                        )
                        actions.append(
                            [boost, yaw, pitch, yaw, roll, jump, boost, handbrake]
                        )

    lookup_table = np.array(actions)
    grounded_actions_mask = np.zeros(len(actions), dtype=bool)
    in_air_non_flip_or_jump_actions_mask = np.zeros(len(actions), dtype=bool)
    flip_or_jump_actions_mask = np.zeros(len(actions), dtype=bool)
    boosting_actions_mask = np.zeros(len(actions), dtype=bool)
    for idx, (throttle, yaw, pitch, yaw, roll, jump, boost, handbrake) in enumerate(
        actions
    ):
        if idx < n_ground_actions:
            grounded_actions_mask[idx] = True
        if (idx >= n_ground_actions and jump == 0) or (
            idx < n_ground_actions and throttle == boost and handbrake == 0
        ):
            in_air_non_flip_or_jump_actions_mask[idx] = True
        if jump == 1:
            flip_or_jump_actions_mask[idx] = True
        if boost == 1:
            boosting_actions_mask[idx] = True

    return (
        lookup_table,
        grounded_actions_mask,
        in_air_non_flip_or_jump_actions_mask,
        flip_or_jump_actions_mask,
        boosting_actions_mask,
    )


def get_action_mask(
    car: Car,
    grounded_actions_mask: np.ndarray[tuple[int], np.dtype[np.bool_]],
    in_air_non_flip_or_jump_actions_mask: np.ndarray[tuple[int], np.dtype[np.bool_]],
    flip_or_jump_actions_mask: np.ndarray[tuple[int], np.dtype[np.bool_]],
    boosting_actions_mask: np.ndarray[tuple[int], np.dtype[np.bool_]],
) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    mask = np.zeros_like(grounded_actions_mask, dtype=bool)
    if car.on_ground:
        mask[grounded_actions_mask] = True
    else:
        mask[in_air_non_flip_or_jump_actions_mask] = True

    # The last bit is a stand-in for turtling - this should really only be allowed when we have contact with the ground but there's no good way to tell that
    if car.has_flip or car.on_ground or abs(car.physics.roll) > FRAC_1_SQRT_2:
        mask[flip_or_jump_actions_mask] = True

    if car.boost_amount == 0:
        mask[boosting_actions_mask] = False
    return mask
