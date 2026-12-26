import numpy as np


def max_boost_pads(
    radius: float,
    boost_locations: np.ndarray,
) -> tuple[int, tuple[float, float]]:
    """Return (maximum pad count, one optimal center).

    Only the center must lie inside the field bounds; the circle may extend
    outside them. Pads exactly on the circumference count as covered.
    """
    r = float(radius)
    if not np.isfinite(r) or r < 0:
        raise ValueError("radius must be finite and nonnegative")

    points = np.asarray(boost_locations, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("boost_locations must have shape (n, 2)")
    if not np.isfinite(points).all():
        raise ValueError("boost_locations must contain finite coordinates")

    lower = np.array([-8192.0, -10240.0])
    upper = np.array([8192.0, 10240.0])
    if np.any(points < lower) or np.any(points > upper):
        raise ValueError("All boost pads must lie inside the field bounds")

    if len(points) == 0:
        return 0, (0.0, 0.0)

    if r == 0:
        unique, counts = np.unique(points, axis=0, return_counts=True)
        index = int(np.argmax(counts))
        return int(counts[index]), tuple(map(float, unique[index]))

    # Also handles very large radii before computing pair geometry.
    if np.all(np.hypot(points[:, 0], points[:, 1]) <= r):
        return len(points), (0.0, 0.0)

    # Small distance tolerance for floating-point boundary calculations.
    tolerance = 1e-8
    best_count = 0
    best_center = points[0].copy()

    def consider(center: np.ndarray) -> None:
        nonlocal best_count, best_center

        # Every pad lies in this rectangle. Projecting a center into the
        # rectangle cannot increase its distance to any pad.
        center = np.clip(center, lower, upper)
        offsets = points - center
        distances = np.hypot(offsets[:, 0], offsets[:, 1])
        count = int(np.count_nonzero(distances <= r + tolerance))

        if count > best_count:
            best_count = count
            best_center = center.copy()

    for point in points:
        consider(point)

    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            delta = points[j] - points[i]
            distance = float(np.hypot(delta[0], delta[1]))

            if distance == 0 or distance > 2 * r:
                continue

            midpoint = (points[i] + points[j]) / 2
            perpendicular = np.array([-delta[1], delta[0]]) / distance
            height = r * np.sqrt(max(0.0, 1.0 - (distance / (2 * r)) ** 2))

            consider(midpoint + height * perpendicular)
            consider(midpoint - height * perpendicular)

    return best_count, tuple(map(float, best_center))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rlgym.rocket_league.common_values import CAR_MAX_SPEED

    from pebble.constants import BOOST_LOCATIONS

    for idx in range(9):
        r_scale = (idx / 10) + 0.6
        r = r_scale * CAR_MAX_SPEED
        print(f"Max boost pads in {r} uus: {max_boost_pads(r, BOOST_LOCATIONS)}")
