from dataclasses import dataclass

import numpy as np
import pandas as pd

_MEMBERSHIP_TOLERANCE = 1e-9
_BISECTION_ITERATIONS = 40


@dataclass(frozen=True)
class ReachLens:
    """2D reachable lens represented as the intersection of a drift disc and sprint disc.

    Attributes:
        drift_centres: Array of shape ``(n, 2)`` with drift-disc centres in metres.
        drift_radii: Array of shape ``(n,)`` with drift-disc radii in metres.
        sprint_centres: Array of shape ``(n, 2)`` with sprint-disc centres in metres.
        sprint_radii: Array of shape ``(n,)`` with sprint-disc radii in metres.
    """

    drift_centres: np.ndarray
    drift_radii: np.ndarray
    sprint_centres: np.ndarray
    sprint_radii: np.ndarray


def reachable_goalward_distance(
    elapsed_seconds: np.ndarray,
    initial_goalward_speed: float,
    max_acceleration: float = 5.0,
    max_speed: float = 7.9,
) -> np.ndarray:
    """Compute the 1D goal-ward distance upper bound under bounded acceleration and speed.

    Args:
        elapsed_seconds (np.ndarray): Non-negative elapsed times in seconds.
        initial_goalward_speed (float): Initial velocity component toward own goal (m/s).
        max_acceleration (float, optional): Maximum acceleration in m/s^2. Defaults to 5.0.
        max_speed (float, optional): Top speed cap in m/s. Defaults to 7.9.

    Returns:
        np.ndarray: Maximum physically reachable goal-ward distance at each time in metres.
    """
    elapsed = np.asarray(elapsed_seconds, dtype=float)
    speed_cap = max(max_speed, initial_goalward_speed)
    time_to_cap = (speed_cap - initial_goalward_speed) / max_acceleration
    accelerating = initial_goalward_speed * elapsed + 0.5 * max_acceleration * elapsed**2
    distance_at_cap = (
        initial_goalward_speed * time_to_cap + 0.5 * max_acceleration * time_to_cap**2
    )
    cruising = distance_at_cap + speed_cap * (elapsed - time_to_cap)
    return np.where(elapsed <= time_to_cap, accelerating, cruising)


def first_time_reaching(
    elapsed_seconds: np.ndarray,
    reachable_distance: np.ndarray,
    required_distance: np.ndarray,
) -> float:
    """Return the earliest elapsed time at which ``reachable_distance >= required_distance``.

    Args:
        elapsed_seconds (np.ndarray): Sorted elapsed times in seconds.
        reachable_distance (np.ndarray): Reachable distance at each time in metres.
        required_distance (np.ndarray): Required distance at each time in metres.

    Returns:
        float: Earliest reaching time in seconds, or ``nan`` if never reached.
    """
    reached = np.asarray(reachable_distance) >= np.asarray(required_distance)
    if not reached.any():
        return float("nan")
    return float(elapsed_seconds[int(np.argmax(reached))])


def _speed_caps(
    velocities: np.ndarray, top_speeds: np.ndarray, speed_margin: float = 0.0
) -> np.ndarray:
    current_speeds = np.linalg.norm(velocities, axis=1)
    return np.maximum(top_speeds, current_speeds) + speed_margin


def reachable_lens(
    positions: np.ndarray,
    velocities: np.ndarray,
    top_speeds: float | np.ndarray,
    horizon: float,
    reaction_delay: float | np.ndarray = 0.0,
    max_acceleration: float = 5.0,
    velocity_margin: float = 0.25,
    position_margin: float = 0.1,
    speed_margin: float = 0.0,
) -> ReachLens:
    """Build the 2D reachable lens for one or more defenders over a time horizon.

    During ``reaction_delay`` seconds each defender coasts at initial velocity ``v``;
    over the remaining ``horizon - reaction_delay`` seconds acceleration is bounded by
    ``max_acceleration`` and speed is capped at ``max(top_speed, |v|) + speed_margin``.

    Args:
        positions (np.ndarray): Defender positions of shape ``(n, 2)`` in metres.
        velocities (np.ndarray): Defender velocities of shape ``(n, 2)`` in m/s.
        top_speeds (float | np.ndarray): Top speed(s) in m/s (scalar or shape ``(n,)``).
        horizon (float): Time horizon in seconds.
        reaction_delay (float | np.ndarray, optional): Coasting reaction delay(s) in
            seconds. Defaults to 0.0.
        max_acceleration (float, optional): Maximum acceleration in m/s^2. Defaults to 5.0.
        velocity_margin (float, optional): Velocity uncertainty margin in m/s. Defaults to 0.25.
        position_margin (float, optional): Position uncertainty margin in metres. Defaults to 0.1.
        speed_margin (float, optional): Extra margin added to speed cap in m/s. Defaults to 0.0.

    Returns:
        ReachLens: Intersection of drift and sprint discs for all defenders.
    """
    pos = np.asarray(positions, dtype=float)
    vel = np.asarray(velocities, dtype=float)
    n_defenders = len(pos)
    tops = np.broadcast_to(np.asarray(top_speeds, dtype=float), (n_defenders,))
    caps = _speed_caps(vel, tops, speed_margin)
    delays = np.clip(
        np.broadcast_to(np.asarray(reaction_delay, dtype=float), (n_defenders,)),
        0.0,
        horizon,
    )
    active_time = horizon - delays
    drift_centres = pos + vel * horizon
    drift_radii = (
        0.5 * max_acceleration * active_time**2
        + velocity_margin * horizon
        + position_margin
    )
    sprint_centres = pos + vel * delays[:, None]
    sprint_radii = caps * active_time + position_margin
    return ReachLens(
        drift_centres=drift_centres,
        drift_radii=drift_radii,
        sprint_centres=sprint_centres,
        sprint_radii=sprint_radii,
    )


def _inside_disc(
    points: np.ndarray, centres: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    distances = np.linalg.norm(points - centres, axis=1)
    return distances <= radii + _MEMBERSHIP_TOLERANCE


def _project_onto_disc(
    points: np.ndarray, centres: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    offsets = points - centres
    distances = np.linalg.norm(offsets, axis=1)
    safe_distances = np.maximum(distances, _MEMBERSHIP_TOLERANCE)
    shrink = np.minimum(radii / safe_distances, 1.0)
    return centres + offsets * shrink[:, None]


def _circle_crossings(
    lens: ReachLens,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centre_offsets = lens.sprint_centres - lens.drift_centres
    centre_distances = np.linalg.norm(centre_offsets, axis=1)
    safe_distances = np.maximum(centre_distances, _MEMBERSHIP_TOLERANCE)
    radius_diff = np.abs(lens.drift_radii - lens.sprint_radii)
    radius_sum = lens.drift_radii + lens.sprint_radii
    separated = centre_distances > _MEMBERSHIP_TOLERANCE
    within_annulus = (centre_distances + _MEMBERSHIP_TOLERANCE >= radius_diff) & (
        centre_distances <= radius_sum + _MEMBERSHIP_TOLERANCE
    )
    crossing_exists = separated & within_annulus
    along = (lens.drift_radii**2 - lens.sprint_radii**2 + centre_distances**2) / (
        2.0 * safe_distances
    )
    half_chord = np.sqrt(np.maximum(lens.drift_radii**2 - along**2, 0.0))
    unit_offsets = centre_offsets / safe_distances[:, None]
    normals = np.stack([-unit_offsets[:, 1], unit_offsets[:, 0]], axis=1)
    chord_middles = lens.drift_centres + unit_offsets * along[:, None]
    return (
        chord_middles + normals * half_chord[:, None],
        chord_middles - normals * half_chord[:, None],
        crossing_exists,
    )


def distance_to_lens(points: np.ndarray, lens: ReachLens) -> np.ndarray:
    """Compute exact Euclidean distance from 2D target points to each reachable lens.

    Args:
        points (np.ndarray): Target coordinates of shape ``(n, 2)`` in metres.
        lens (ReachLens): Reachable lenses for ``n`` defenders.

    Returns:
        np.ndarray: Exact distances of shape ``(n,)`` in metres (0.0 when inside).
    """
    pts = np.asarray(points, dtype=float)
    drift_proj = _project_onto_disc(pts, lens.drift_centres, lens.drift_radii)
    sprint_proj = _project_onto_disc(pts, lens.sprint_centres, lens.sprint_radii)
    drift_valid = _inside_disc(drift_proj, lens.sprint_centres, lens.sprint_radii)
    sprint_valid = _inside_disc(sprint_proj, lens.drift_centres, lens.drift_radii)
    first_cross, second_cross, crossing_exists = _circle_crossings(lens)

    def _cand_dist(candidates: np.ndarray, valid: np.ndarray) -> np.ndarray:
        return np.where(valid, np.linalg.norm(pts - candidates, axis=1), np.inf)

    candidates = np.stack(
        [
            _cand_dist(drift_proj, drift_valid),
            _cand_dist(sprint_proj, sprint_valid),
            _cand_dist(first_cross, crossing_exists),
            _cand_dist(second_cross, crossing_exists),
        ]
    )
    nearest = candidates.min(axis=0)
    already_inside = _inside_disc(
        pts, lens.drift_centres, lens.drift_radii
    ) & _inside_disc(pts, lens.sprint_centres, lens.sprint_radii)
    return np.where(already_inside, 0.0, nearest)


def reaction_budgets(
    target: np.ndarray,
    positions: np.ndarray,
    velocities: np.ndarray,
    top_speeds: float | np.ndarray,
    horizon: float,
    reach_distance: float = 3.0,
    max_acceleration: float = 5.0,
    velocity_margin: float = 0.25,
    position_margin: float = 0.1,
    speed_margin: float = 0.0,
) -> np.ndarray:
    """Compute each defender's maximum coasting reaction delay that still reaches ``target``.

    Args:
        target (np.ndarray): Target 2D coordinates of shape ``(2,)`` in metres.
        positions (np.ndarray): Defender positions of shape ``(n, 2)`` in metres.
        velocities (np.ndarray): Defender velocities of shape ``(n, 2)`` in m/s.
        top_speeds (float | np.ndarray): Top speed(s) in m/s (scalar or shape ``(n,)``).
        horizon (float): Time horizon in seconds.
        reach_distance (float, optional): Reaching threshold in metres. Defaults to 3.0.
        max_acceleration (float, optional): Maximum acceleration in m/s^2. Defaults to 5.0.
        velocity_margin (float, optional): Velocity uncertainty margin in m/s. Defaults to 0.25.
        position_margin (float, optional): Position uncertainty margin in metres. Defaults to 0.1.
        speed_margin (float, optional): Extra margin added to speed cap in m/s. Defaults to 0.0.

    Returns:
        np.ndarray: Reaction budgets of shape ``(n,)`` in seconds (``nan`` if unreachable).
    """
    pos = np.asarray(positions, dtype=float)
    vel = np.asarray(velocities, dtype=float)
    n_defenders = len(pos)
    targets = np.repeat(np.asarray(target, dtype=float)[None, :], n_defenders, axis=0)

    def _reaches(delays: np.ndarray) -> np.ndarray:
        lens = reachable_lens(
            pos,
            vel,
            top_speeds,
            horizon,
            reaction_delay=delays,
            max_acceleration=max_acceleration,
            velocity_margin=velocity_margin,
            position_margin=position_margin,
            speed_margin=speed_margin,
        )
        return distance_to_lens(targets, lens) <= reach_distance

    earliest = np.zeros(n_defenders)
    latest = np.full(n_defenders, horizon)
    reachable_at_once = _reaches(earliest)
    reachable_coasting = _reaches(latest)
    for _ in range(_BISECTION_ITERATIONS):
        middle = 0.5 * (earliest + latest)
        reaches_mid = _reaches(middle)
        earliest = np.where(reaches_mid, middle, earliest)
        latest = np.where(reaches_mid, latest, middle)
    budgets = np.where(reachable_coasting, horizon, earliest)
    return np.where(reachable_at_once, budgets, np.nan)


def get_defender_reachability(
    td_frame: pd.Series,
    defender_columns: list[str],
    target_xy: tuple[float, float],
    horizon: float,
    top_speed: float = 7.9,
    reach_distance: float = 3.0,
    max_acceleration: float = 5.0,
    velocity_margin: float = 0.25,
    position_margin: float = 0.1,
) -> pd.DataFrame:
    """Evaluate 2D physical reachability for defenders in a tracking-data frame.

    Expects standard ``databallpy`` tracking columns ``{col}_x``, ``{col}_y``,
    ``{col}_vx``, and ``{col}_vy`` on ``td_frame``.

    Args:
        td_frame (pd.Series): Single tracking-data frame.
        defender_columns (list[str]): Column prefixes (e.g. ``["away_4", "away_5"]``).
        target_xy (tuple[float, float]): Target ``(x, y)`` coordinates in metres.
        horizon (float): Time horizon in seconds.
        top_speed (float, optional): Shared defender top speed in m/s. Defaults to 7.9.
        reach_distance (float, optional): Reaching threshold in metres. Defaults to 3.0.
        max_acceleration (float, optional): Maximum acceleration in m/s^2. Defaults to 5.0.
        velocity_margin (float, optional): Velocity uncertainty margin in m/s. Defaults to 0.25.
        position_margin (float, optional): Position uncertainty margin in metres. Defaults to 0.1.

    Returns:
        pd.DataFrame: Table indexed by ``defender_columns`` with columns
        ``reach_gap_m``, ``is_reachable``, and ``reaction_budget_s``.
    """
    positions = np.array(
        [[td_frame[f"{col}_x"], td_frame[f"{col}_y"]] for col in defender_columns],
        dtype=float,
    )
    velocities = np.array(
        [[td_frame[f"{col}_vx"], td_frame[f"{col}_vy"]] for col in defender_columns],
        dtype=float,
    )
    valid = np.isfinite(positions).all(axis=1) & np.isfinite(velocities).all(axis=1)
    reach_gap = np.full(len(defender_columns), np.nan)
    is_reachable = np.zeros(len(defender_columns), dtype=bool)
    budgets = np.full(len(defender_columns), np.nan)

    if valid.any():
        target = np.asarray(target_xy, dtype=float)
        targets = np.repeat(target[None, :], int(valid.sum()), axis=0)
        lens = reachable_lens(
            positions[valid],
            velocities[valid],
            top_speed,
            horizon,
            reaction_delay=0.0,
            max_acceleration=max_acceleration,
            velocity_margin=velocity_margin,
            position_margin=position_margin,
        )
        gaps = distance_to_lens(targets, lens)
        reach_gap[valid] = gaps
        is_reachable[valid] = gaps <= reach_distance
        budgets[valid] = reaction_budgets(
            target,
            positions[valid],
            velocities[valid],
            top_speed,
            horizon,
            reach_distance=reach_distance,
            max_acceleration=max_acceleration,
            velocity_margin=velocity_margin,
            position_margin=position_margin,
        )

    return pd.DataFrame(
        {
            "reach_gap_m": reach_gap,
            "is_reachable": is_reachable,
            "reaction_budget_s": budgets,
        },
        index=defender_columns,
    )
