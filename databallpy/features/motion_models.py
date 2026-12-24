from collections.abc import Callable

import numpy as np

# Halving a bracket of up to a minute this many times leaves an error below 1e-12 s.
N_BISECTIONS = 46


def time_to_intercept(
    positions: np.ndarray,
    velocities: np.ndarray,
    targets: np.ndarray,
    motion_model: str = "shaw",
    **params: float,
) -> np.ndarray | float:
    """Calculate the earliest time at which players can arrive at target locations.

    Every player is combined with every target: ``n`` players and ``m`` targets give
    an array of shape (n, m), and ``n`` players and a grid of targets of shape
    (h, w, 2) give an array of shape (n, h, w).

    Three motion models are available through ``motion_model``:

    - ``"shaw"`` (default): Laurie Shaw's approximation, ``simple_time_to_intercept``
      in ``Metrica_PitchControl.py`` of the LaurieOnTracking repository
      (https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking). The player
      keeps moving with their current velocity for ``reaction_time`` seconds and then
      runs straight to the target at ``max_velocity``::

          t = reaction_time
              + |target - (position + velocity * reaction_time)| / max_velocity

    - ``"pleuler"``: Devin Pleuler's modification of Shaw's approximation, from the
      "Time to Intercept" section of his soccer analytics handbook
      (https://github.com/devinpleuler/analytics-handbook). It adds a turning term to
      Shaw's time::

          t = |velocity| * angle / pi + (Shaw's time)

      where ``angle`` (in radians) is the angle between the player's velocity and the
      direction from the player to the target. The turning term is zero for a
      stationary player and for a target straight ahead, and grows with the player's
      speed and with how far the target lies away from the direction of travel: for a
      target directly behind a player moving at 5 m/s it adds 5 seconds.

    - ``"fujimura_sugihara"``: the equation of motion of Fujimura & Sugihara (2005), in
      which a constant driving force in any direction is opposed by a resistance
      proportional to the velocity. The locations a player can be at after ``t``
      seconds form a circle::

          center = position + A(t) * velocity
          radius = max_velocity * (t - A(t))
          A(t) = (1 - exp(-alpha * t)) / alpha

      The time to intercept is the first ``t`` at which the target lies in the circle.
      This is the earliest possible arrival of a player that sprints at full effort,
      without a reaction time. The other two models estimate an expected arrival.

      For a moving player, the circle at first moves faster than it grows. A target
      close to the player's path can therefore be reached, be left behind, and be
      reached again after turning around. The first of these arrivals is returned.

    Args:
        positions (np.ndarray): The positions (x, y) of the players in meters, with
            shape (n, 2), or (2,) for a single player.
        velocities (np.ndarray): The velocities (vx, vy) of the players in meters per
            second, with the same shape as ``positions``.
        targets (np.ndarray): The target locations (x, y) in meters, with shape (2,),
            (m, 2) or any other shape that ends with 2.
        motion_model (str, optional): The motion model, ``"shaw"``, ``"pleuler"`` or
            ``"fujimura_sugihara"``, matched without regard to capitalization. Defaults
            to ``"shaw"``.
        **params (float): The parameters of the motion model.
            For ``"shaw"`` and ``"pleuler"``:

            - reaction_time: The time in seconds before the player reacts. Defaults to
              0.7.
            - max_velocity: The velocity in meters per second at which the player runs
              to the target. Defaults to 5.0.

            For ``"fujimura_sugihara"``:

            - alpha: The resistance coefficient divided by the mass of the player, in
              1/s. The higher, the faster a player gets to ``max_velocity``. Defaults to
              1.04.
            - max_velocity: The velocity in meters per second that a sprinting player
              converges to. Defaults to 11.19.

    Returns:
        np.ndarray | float: The time to intercept in seconds, with the shape of
            ``positions`` followed by the shape of ``targets``, both without their last
            axis. A float for a single player and a single target. NaN where the
            position, velocity or target is NaN.

    Raises:
        ValueError: If ``motion_model`` is not one of the options, if the shapes of the
            inputs are not valid, or if ``alpha`` or ``max_velocity`` of
            ``"fujimura_sugihara"`` is not positive.
        TypeError: If a parameter is passed that the motion model does not have.

    Notes:
        The default ``alpha`` and ``max_velocity`` of ``"fujimura_sugihara"`` are the
        estimates of Narizuka et al. (2023) for a horizon of 2 seconds, from 25 Hz
        tracking data of 54 J1 League games. The estimates depend on the horizon, for 1
        second they report ``alpha=1.23`` and ``max_velocity=14.53``. With the defaults,
        the radius of the circle after 1 second is 4.2 meters, while they measured 6.2
        meters. Fujimura & Sugihara (2005) used ``alpha=1.3`` and ``max_velocity=7.8``,
        from a sprint experiment with three amateur field hockey players.

    References:
        Fujimura, A., & Sugihara, K. (2005). Geometric analysis and quantitative
        evaluation of sport teamwork. Systems and Computers in Japan, 36(6), 49-58.
        https://doi.org/10.1002/scj.20254

        Narizuka, T., Takizawa, K., & Yamazaki, Y. (2023). Validation of a motion model
        for soccer players' sprint by means of tracking data. Scientific Reports, 13,
        865. https://doi.org/10.1038/s41598-023-27999-1
    """
    if not isinstance(motion_model, str) or motion_model.lower() not in MOTION_MODELS:
        options = ", ".join(f'"{name}"' for name in MOTION_MODELS)
        raise ValueError(f"motion_model must be one of {options}, not {motion_model!r}")

    positions = np.asarray(positions, dtype="float64")
    velocities = np.asarray(velocities, dtype="float64")
    targets = np.asarray(targets, dtype="float64")
    if positions.shape != velocities.shape:
        raise ValueError(
            "positions and velocities should have the same shape, not "
            f"{positions.shape} and {velocities.shape}"
        )
    if positions.ndim not in (1, 2) or positions.shape[-1] != 2:
        raise ValueError(
            f"positions should have shape (2,) or (n, 2), not {positions.shape}"
        )
    if targets.ndim == 0 or targets.shape[-1] != 2:
        raise ValueError(f"targets should have shape (..., 2), not {targets.shape}")

    # add axes to the players, so that they broadcast against all targets
    player_shape = positions.shape[:-1] + (1,) * (targets.ndim - 1) + (2,)
    displacements = targets - positions.reshape(player_shape)
    times = MOTION_MODELS[motion_model.lower()](
        displacements, velocities.reshape(player_shape), **params
    )

    return float(times) if np.ndim(times) == 0 else times


def _shaw(
    displacements: np.ndarray,
    velocities: np.ndarray,
    reaction_time: float = 0.7,
    max_velocity: float = 5.0,
) -> np.ndarray:
    """Laurie Shaw's time to intercept, see `time_to_intercept`.

    Args:
        displacements (np.ndarray): The vectors from the players to the targets.
        velocities (np.ndarray): The velocities of the players.
        reaction_time (float, optional): The reaction time in seconds.
        max_velocity (float, optional): The running velocity in meters per second.

    Returns:
        np.ndarray: The time to intercept in seconds.
    """
    remaining = displacements - velocities * reaction_time
    return reaction_time + np.linalg.norm(remaining, axis=-1) / max_velocity


def _pleuler(
    displacements: np.ndarray,
    velocities: np.ndarray,
    reaction_time: float = 0.7,
    max_velocity: float = 5.0,
) -> np.ndarray:
    """Devin Pleuler's time to intercept, see `time_to_intercept`.

    Args:
        displacements (np.ndarray): The vectors from the players to the targets.
        velocities (np.ndarray): The velocities of the players.
        reaction_time (float, optional): The reaction time in seconds.
        max_velocity (float, optional): The running velocity in meters per second.

    Returns:
        np.ndarray: The time to intercept in seconds.
    """
    speeds = np.linalg.norm(velocities, axis=-1)
    dot_products = np.sum(velocities * displacements, axis=-1)
    norm_products = speeds * np.linalg.norm(displacements, axis=-1)
    # no turning for a stationary player or a player that is already at the target
    cosines = np.divide(
        dot_products,
        norm_products,
        out=np.ones_like(norm_products),
        where=norm_products != 0,
    )
    # clip to avoid NaN when rounding pushes the cosine outside [-1, 1]
    angles = np.arccos(np.clip(cosines, -1.0, 1.0))
    return speeds * angles / np.pi + _shaw(
        displacements, velocities, reaction_time, max_velocity
    )


def _fujimura_sugihara(
    displacements: np.ndarray,
    velocities: np.ndarray,
    alpha: float = 1.04,
    max_velocity: float = 11.19,
) -> np.ndarray:
    """Time to intercept of Fujimura & Sugihara (2005), see `time_to_intercept`.

    The gap is the distance from the target to the circle of reachable locations, and
    the time to intercept is its first root. The gap can have three roots, so the root
    is first bracketed. Let the closest time be the time at which the center of the
    circle is closest to the target:

    - Until the closest time the gap only decreases. If it is not positive at the
      closest time, the first root is the only root before it.
    - After the closest time the center moves away from the target. As a function of
      A(t), the slope of the gap is then concave, so the gap can only decrease,
      increase and decrease again. The first root lies before the dip (where the gap
      starts to increase) if the gap is not positive there, and after it otherwise.

    Args:
        displacements (np.ndarray): The vectors from the players to the targets.
        velocities (np.ndarray): The velocities of the players.
        alpha (float, optional): The resistance coefficient over the mass in 1/s.
        max_velocity (float, optional): The maximum velocity in meters per second.

    Returns:
        np.ndarray: The time to intercept in seconds.
    """
    for name, value in [("alpha", alpha), ("max_velocity", max_velocity)]:
        if not value > 0:
            raise ValueError(f"{name} should be larger than 0, not {value}")

    displacements, velocities = np.broadcast_arrays(displacements, velocities)
    distances = np.linalg.norm(displacements, axis=-1)
    speeds = np.linalg.norm(velocities, axis=-1)
    dot_products = np.sum(velocities * displacements, axis=-1)

    def center_factor(times):
        return -np.expm1(-alpha * times) / alpha

    def is_reached(times):
        factors = center_factor(times)
        gaps_to_center = np.linalg.norm(
            displacements - factors[..., None] * velocities, axis=-1
        )
        return gaps_to_center <= max_velocity * (times - factors)

    # The center is at most distance + speed / alpha away from the target, and the
    # radius is at least max_velocity * (t - 1 / alpha), so all targets are reached by:
    latest_times = (distances + speeds / alpha) / max_velocity + 1 / alpha

    # The closest time is where A(t) = dot_product / speed**2, A(t) stays below 1 / alpha
    closest_factors = np.divide(
        np.maximum(dot_products, 0),
        speeds**2,
        out=np.zeros_like(speeds),
        where=speeds > 0,
    )
    decays = np.maximum(1 - alpha * closest_factors, np.exp(-alpha * latest_times))
    closest_times = np.minimum(-np.log(decays) / alpha, latest_times)

    dip_times = _find_dip_times(
        closest_times, latest_times, displacements, velocities, alpha, max_velocity
    )

    reached_at_closest = is_reached(closest_times)
    reached_at_dip = is_reached(dip_times)
    lower = np.select(
        [reached_at_closest, reached_at_dip],
        [np.zeros_like(closest_times), closest_times],
        dip_times,
    )
    upper = np.select(
        [reached_at_closest, reached_at_dip], [closest_times, dip_times], latest_times
    )
    times = _bisect(is_reached, lower, upper)

    is_missing = np.isnan(distances + speeds)
    return np.where(is_missing, np.nan, np.where(distances == 0, 0.0, times))


def _find_dip_times(
    closest_times: np.ndarray,
    latest_times: np.ndarray,
    displacements: np.ndarray,
    velocities: np.ndarray,
    alpha: float,
    max_velocity: float,
) -> np.ndarray:
    """Find when the gap between the target and the circle starts to increase.

    See `_fujimura_sugihara`. The derivatives in this function are with respect to A(t).
    The slope of the gap is concave after the closest time, so it is at its highest
    where the curvature of the gap becomes negative. If the slope is positive there, the
    dip is the root of the slope between the closest time and that time.

    Args:
        closest_times (np.ndarray): The times at which the center is closest to the
            target.
        latest_times (np.ndarray): Times at which all targets are reached.
        displacements (np.ndarray): The vectors from the players to the targets.
        velocities (np.ndarray): The velocities of the players.
        alpha (float): The resistance coefficient over the mass in 1/s.
        max_velocity (float): The maximum velocity in meters per second.

    Returns:
        np.ndarray: The times of the dip. The closest time if the gap increases from
            there on, and an arbitrary later time without a dip before it if the gap
            never increases.
    """
    squared_cross_products = (
        velocities[..., 0] * displacements[..., 1]
        - velocities[..., 1] * displacements[..., 0]
    ) ** 2

    def center_offsets(times):
        factors = -np.expm1(-alpha * times) / alpha
        return factors[..., None] * velocities - displacements

    # both sides are multiplied by the (positive) distance to the center and by powers
    # of exp(-alpha * t), to avoid dividing by zero
    def curvature_is_negative(times):
        distances = np.linalg.norm(center_offsets(times), axis=-1)
        decays = np.exp(-alpha * times)
        return squared_cross_products * decays**2 <= max_velocity * alpha * distances**3

    def slope_is_positive(times):
        offsets = center_offsets(times)
        distances = np.linalg.norm(offsets, axis=-1)
        decays = np.exp(-alpha * times)
        return (
            np.sum(offsets * velocities, axis=-1) * decays
            >= max_velocity * (1 - decays) * distances
        )

    steepest_times = _bisect(curvature_is_negative, closest_times, latest_times)
    return _bisect(slope_is_positive, closest_times, steepest_times)


def _bisect(
    condition: Callable[[np.ndarray], np.ndarray], lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Find the times at which a condition becomes true.

    Args:
        condition (Callable): Function that returns for every time whether the condition
            is true. It should change from false to true once between lower and upper.
        lower (np.ndarray): The lower bounds of the times.
        upper (np.ndarray): The upper bounds of the times.

    Returns:
        np.ndarray: The first times at which the condition is true, or the upper bounds
            if it is never true.
    """
    for _ in range(N_BISECTIONS):
        middle = (lower + upper) / 2
        is_true = condition(middle)
        lower = np.where(is_true, lower, middle)
        upper = np.where(is_true, middle, upper)
    return upper


MOTION_MODELS = {
    "shaw": _shaw,
    "pleuler": _pleuler,
    "fujimura_sugihara": _fujimura_sugihara,
}
