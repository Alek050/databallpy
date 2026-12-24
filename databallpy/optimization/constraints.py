import numpy as np
import pandas as pd

from databallpy.features.motion_models import time_to_intercept
from databallpy.game import Game
from databallpy.optimization.optimization import Constraint


class TTIConstraint(Constraint):
    """Constraint that limits how far a player may be moved by an optimization algorithm
    based on their time to intercept (TTI) the proposed position.

    A proposed position is only allowed if the player can reach it from their starting
    position and velocity within ``max_time_to_intercept_seconds``. The time to
    intercept is calculated with ``databallpy.features.motion_models.time_to_intercept``,
    see its docstring for the available motion models, their sources and their default
    parameters.

    Args:
        game (Game): The game whose tracking data is being optimized.
        frame (pd.Series): The initial tracking data frame.
        max_time_to_intercept_seconds (float, optional): The maximum time, in seconds,
            a player is allowed to take to reach a proposed position. Defaults to 1.
        reaction_time (float | None, optional): The player's reaction time in seconds
            before starting to move, only for ``"shaw"`` and ``"pleuler"``. Defaults to
            None, which uses the default of the motion model.
        max_velocity (float | None, optional): The maximum player velocity in meters per
            second. Defaults to None, which uses the default of the motion model.
        motion_model (str, optional): The motion model, ``"shaw"``, ``"pleuler"`` or
            ``"fujimura_sugihara"``, matched without regard to capitalization. Defaults
            to ``"shaw"``.
        alpha (float | None, optional): The resistance parameter in 1/s, only for
            ``"fujimura_sugihara"``. Defaults to None, which uses the default of the
            motion model.

    Raises:
        ValueError: If ``motion_model`` is not one of the options, or if ``alpha`` or
            ``max_velocity`` of ``"fujimura_sugihara"`` is not positive.
        TypeError: If a parameter is passed that the motion model does not have.
    """

    def __init__(
        self,
        game: Game,
        frame: pd.Series,
        max_time_to_intercept_seconds: float = 1,
        reaction_time: float | None = None,
        max_velocity: float | None = None,
        motion_model: str = "shaw",
        alpha: float | None = None,
    ):
        self.max_time_to_intercept_seconds = max_time_to_intercept_seconds
        self.reaction_time = reaction_time
        self.max_velocity = max_velocity
        self.motion_model = motion_model
        self.alpha = alpha
        # raise on an invalid motion model or parameter now instead of in the first check
        self.tti(np.zeros(2), np.zeros(2), np.zeros(2))

        self.player_to_starting_pos_and_vel_map = frame[
            [c + "_x" for c in game.get_column_ids()]
            + [c + "_y" for c in game.get_column_ids()]
            + [c + "_vx" for c in game.get_column_ids()]
            + [c + "_vy" for c in game.get_column_ids()]
        ]

    def tti(self, origin, destination, velocity):
        """Time, in seconds, for a player to reach ``destination``.

        Args:
            origin (np.ndarray): The player's starting position (x, y) in meters.
            destination (np.ndarray): The proposed position (x, y) in meters.
            velocity (np.ndarray): The player's starting velocity (vx, vy) in meters
                per second.

        Returns:
            float: The estimated time to intercept in seconds.
        """
        params = {
            "reaction_time": self.reaction_time,
            "max_velocity": self.max_velocity,
            "alpha": self.alpha,
        }
        return time_to_intercept(
            origin,
            velocity,
            destination,
            motion_model=self.motion_model,
            **{name: value for name, value in params.items() if value is not None},
        )

    def check(self, proposed_new_frame, player_id) -> bool:
        x_col, y_col, vx_col, vy_col = [
            player_id + suffix for suffix in ["_x", "_y", "_vx", "_vy"]
        ]
        origin = np.array(
            [
                self.player_to_starting_pos_and_vel_map[x_col],
                self.player_to_starting_pos_and_vel_map[y_col],
            ]
        )
        velocity = np.array(
            [
                self.player_to_starting_pos_and_vel_map[vx_col],
                self.player_to_starting_pos_and_vel_map[vy_col],
            ]
        )
        destination = np.array([proposed_new_frame[x_col], proposed_new_frame[y_col]])

        return (
            self.tti(origin, destination, velocity) < self.max_time_to_intercept_seconds
        )
