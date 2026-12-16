import json
import os
import warnings
from dataclasses import dataclass, field, fields
from functools import wraps

import numpy as np
import pandas as pd

from databallpy.schemas import (
    EventData,
    EventDataSchema,
    FreezeFrameData,
    PlayersSchema,
    TrackingData,
    TrackingDataSchema,
)
from databallpy.utils.constants import DATABALLPY_POSITIONS, MISSING_INT
from databallpy.utils.errors import DataBallPyError
from databallpy.utils.event_extras import (
    EVENT_TYPES,
    get_event_extras_from_dataframe,
    get_event_type_dataframe,
)
from databallpy.utils.game_utils import (
    _remove_offside_players,
    player_column_id_to_full_name,
    player_id_to_column_id,
)
from databallpy.utils.logging import create_logger, logging_wrapper
from databallpy.utils.synchronise_tracking_and_event_data import (
    align_event_data_datetime,
    pre_compute_synchronisation_variables,
    synchronise_tracking_and_event_data,
)
from databallpy.utils.utils import (
    _copy_value_,
    _normalise_datetime_units,
    _values_are_equal_,
)
from databallpy.utils.warnings import DataBallPyWarning

LOGGER = create_logger(__file__)


def _serialize_numpy_number(value):
    """Convert NumPy numeric metadata to JSON-compatible Python numbers."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def requires_tracking_data(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if len(args[0].tracking_data) > 0:
            return func(*args, **kwargs)
        else:
            raise DataBallPyError(
                "No tracking data available, please load "
                "Game object with tracking data first."
            )

    return wrapper


def requires_event_data(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if len(args[0].event_data) > 0:
            return func(*args, **kwargs)
        else:
            raise DataBallPyError(
                "No event data available, please load Game object with event data first."
            )

    return wrapper


@dataclass
class Game:
    """
    This is the game class. It contains all information of the game and has
    some simple functions to easily obtain information about the game.

    Args:
        tracking_data (TrackingData): Tracking data of the game.
        event_data (EventData[pd.DataFrame]): Event data of the game.
        pitch_dimensions (Tuple): The size of the pitch in meters in x and y direction.
        periods (pd.DataFrame): The start and end idicators of all periods.
        home_team_id (int): The id of the home team.
        home_team_name (str): The name of the home team.
        home_players (pd.DataFrame): Information about the home players.
        home_score (int): Number of goals scored over the game by the home team.
        home_formation (str): Indication of the formation of the home team.
        away_team_id (int): The id of the away team.
        away_team_name (str): The name of the away team.
        away_players (pd.DataFrame): Information about the away players.
        away_score (int): Number of goals scored over the game by the away team.
        away_formation (str): Indication of the formation of the away team.
        country (str): The country where the game was played.
        shot_extras (pd.DataFrame): The extra information of the shot events, joined
            with the event data on the event_id in ``game.shot_events``.
        dribble_extras (pd.DataFrame): The extra information of the dribble events,
            joined with the event data on the event_id in ``game.dribble_events``.
        pass_extras (pd.DataFrame): The extra information of the pass events, joined
            with the event data on the event_id in ``game.pass_events``.
        allow_synchronise_tracking_and_event_data (bool): If True, the tracking and
        event data can be synchronised. If False, it can not. Default = False.
        freeze_frame_data (FreezeFrameData): The freeze frames of the events (e.g.
            StatsBomb 360 data), indexed by event_id. Empty if not available. Can only
            be passed as keyword argument.

    Note:
        Passing ``shot_events``, ``dribble_events`` or ``pass_events`` is deprecated
        and will be removed in v0.11.0, pass the extras instead.
    """

    tracking_data: TrackingData
    event_data: EventData
    pitch_dimensions: list[float]
    periods: pd.DataFrame
    home_team_id: int
    home_team_name: str
    home_players: pd.DataFrame
    home_score: int
    home_formation: str
    away_team_id: int
    away_team_name: str
    away_players: pd.DataFrame
    away_score: int
    away_formation: str
    country: str | None
    shot_extras: pd.DataFrame = field(default_factory=pd.DataFrame)
    dribble_extras: pd.DataFrame = field(default_factory=pd.DataFrame)
    pass_extras: pd.DataFrame = field(default_factory=pd.DataFrame)
    allow_synchronise_tracking_and_event_data: bool = False
    freeze_frame_data: FreezeFrameData = field(
        default_factory=FreezeFrameData, kw_only=True
    )
    # to save the preprocessing status
    _is_synchronised: bool = False
    # to indicate if the timestamps are precise or just the proposed timestamps of the
    # game (precisely 20:00 for start of game). This is important for the
    # synchronisation of the tracking and event data
    _tracking_timestamp_is_precise: bool = False
    _event_timestamp_is_precise: bool = False
    _periods_changed_playing_direction: list[int] | None = None
    _check_inputs_: bool = True

    def __repr__(self):
        return "databallpy.game.Game object: " + self.name

    def __post_init__(self):
        for df in [self.tracking_data, self.event_data, self.periods]:
            if isinstance(df, pd.DataFrame):
                _normalise_datetime_units(df)
        if self._check_inputs_:
            check_inputs_game_object(self)

    def _get_event_type_dataframe(self, event_type: str) -> pd.DataFrame:
        return get_event_type_dataframe(
            self.event_data,
            getattr(self, f"{event_type}_extras"),
            event_type,
            self.home_team_id,
            pd.concat([self.home_players, self.away_players], ignore_index=True),
            self.pitch_dimensions,
        )

    @property
    def shot_events(self) -> pd.DataFrame:
        """The shot events of the game: the event data of the shots joined with the
        extra information of the shots, the expected threat, and the distance and
        angle to goal and the expected goals of the shots."""
        return self._get_event_type_dataframe("shot")

    @property
    def dribble_events(self) -> pd.DataFrame:
        """The dribble events of the game: the event data of the dribbles joined with
        the extra information of the dribbles and the expected threat."""
        return self._get_event_type_dataframe("dribble")

    @property
    def pass_events(self) -> pd.DataFrame:
        """The pass events of the game: the event data of the passes joined with the
        extra information of the passes and the expected threat."""
        return self._get_event_type_dataframe("pass")

    @property
    def frame_rate(self) -> float:
        """The frame rate of the tracking data in frames per second.

        Shorthand for `game.tracking_data.frame_rate`.

        Returns:
            float: Frames per second, or MISSING_INT if no tracking data is loaded.
        """
        return self.tracking_data.frame_rate

    @property
    def tracking_timestamp_is_precise(self) -> bool:
        """Function to check if the tracking timestamps are precise or not
        Timesamp is considered precise if the start of the game is not exactly
        at the start of the initial game time (e.g. 20:00:00), but at the
        actual start of the game (e.g. 20:00:03.2378).

        Returns:
            bool: True if the tracking timestamps are precise, False otherwise
        """
        return self._tracking_timestamp_is_precise

    @property
    def event_timestamp_is_precise(self) -> bool:
        """Function to check if the event timestamps are precise or not
        Timesamp is considered precise if the start of the game is not exactly
        at the start of the initial game time (e.g. 20:00:00), but at the
        actual start of the game (e.g. 20:00:03.2378).

        Returns:
            bool: True if the event timestamps are precise, False otherwise
        """
        return self._event_timestamp_is_precise

    @property
    def is_synchronised(self) -> bool:
        """Function to check if the tracking and event data are synchronised

        Returns:
            bool: True if the tracking and event data are synchronised, False otherwise
        """
        return self._is_synchronised

    @property
    def date(self) -> pd.Timestamp | None:
        """Function to get the date of the game

        Returns:
            pd.Timestamp | None: The date of the game
        """
        if "start_datetime_td" in self.periods.columns:
            return self.periods.loc[
                self.periods["period_id"] == 1, "start_datetime_td"
            ].iloc[0]
        elif "start_datetime_ed" in self.periods.columns:
            return self.periods.loc[
                self.periods["period_id"] == 1, "start_datetime_ed"
            ].iloc[0]

        return None

    @property
    def name(self) -> str:
        """Function to get the name of the game

        Returns:
            str: The name of the game
        """
        home_text = f"{self.home_team_name} {self.home_score}"
        away_text = f"{self.away_score} {self.away_team_name}"

        date = self.date
        if date is None:
            return f"{home_text} - {away_text}"

        return f"{home_text} - {away_text} {date.strftime('%Y-%m-%d %H:%M:%S')}"

    @requires_tracking_data
    def get_column_ids(
        self,
        team: str | None = None,
        positions: list[str] = DATABALLPY_POSITIONS,
        min_minutes_played: float | int = 0.01,
        idx: int | None = None,
        remove_offside_players: bool = False,
    ) -> list[str]:
        """Function to get the column ids that are used in the tracking data. With this
        function you can filter on team side, position, or minimum minutes played.
        If no arguments are specified, all column ids are returned of players that j
        played at least 0.1 minute.

        Args:
            team (str | None, optional): Which team to add, can be {home, away, None}.
                If None, both teams are added. Defaults to None.
            positions (list[str], optional): The positions to include
                {goalkeeper, defender, midfielder, forward}. Defaults to
                ["goalkeeper", "defender", "midfielder", "forward"].
            min_minutes_played (float | int, optional): The minimum number of minutes a
                player needs to have played during the game to be returned.
                Defaults to 0.01.
            idx (int | None): Get only the column ids of players that have valid data
                in this index in game.TrackingData. If none, returns column ids of valid
                players on any frame during the game. Defaults to None.
            remove_offside_players (bool): Whether to remove players that are offside.
                Note, this only works when idx is not None. Defaults to None.

        Raises:
            ValueError: If team is not in {None, home, away}
            ValueError: If there is an unknown position
            TypeError: if min_minutes_played is not numeric

        Returns:
            list[str]: The column ids of the players.
        """
        if team and team not in ["home", "away"]:
            raise ValueError(f"team should be either 'home' or 'away', not {team}")

        for pos in positions:
            if pos not in DATABALLPY_POSITIONS:
                raise ValueError(
                    f"Position {pos} is not supported in databallpy, should be in "
                    f"{DATABALLPY_POSITIONS}"
                )

        if not isinstance(min_minutes_played, (float, int, np.floating, np.integer)):
            raise TypeError("min_minutes_played should be a float or integer")

        if idx is not None and idx not in self.tracking_data.index.to_list():
            raise ValueError(f"idx {idx} not found in game.tracking_data.index.")

        if remove_offside_players and idx is None:
            warnings.warn(
                "Cannot determine offside players when idx is not defined",
                UserWarning,
            )
            remove_offside_players = False

        if team:
            players = self.home_players if team == "home" else self.away_players
        else:
            players = pd.concat(
                [self.home_players, self.away_players], ignore_index=True
            )

        if len(positions) > 0:
            players = players[players["position"].isin(positions)]

        if not (players["start_frame"] == MISSING_INT).all():
            players_mask = (
                (players["end_frame"] - players["start_frame"])
                / self.tracking_data.frame_rate
                / 60
                >= min_minutes_played
            ) | (players["end_frame"] < players["start_frame"])
            players = players[players_mask]
        col_ids = [
            f"home_{int(row.shirt_num)}"
            if row.id in self.home_players["id"].to_list()
            else f"away_{int(row.shirt_num)}"
            for row in players.itertuples(index=False)
        ]

        col_ids = [
            col_id for col_id in col_ids if f"{col_id}_x" in self.tracking_data.columns
        ]
        if idx is not None:
            col_ids = [
                col_id
                for col_id in col_ids
                if not pd.isnull(self.tracking_data.loc[idx, col_id + "_x"])
            ]
        if remove_offside_players:
            col_ids = _remove_offside_players(col_ids, self.tracking_data.loc[idx])

        return col_ids

    @requires_tracking_data
    def player_column_id_to_full_name(self, column_id: str) -> str:
        """Simple function to get the full name of a player from the column id

        Args:
            column_id (str): the column id of a player, for instance "home_1"

        Returns:
            str: full name of the player
        """
        return player_column_id_to_full_name(
            self.home_players, self.away_players, column_id
        )

    @property
    def preprocessing_status(self):
        return f"Preprocessing status:\n\tis_synchronised = {self.is_synchronised}"

    @logging_wrapper(__file__)
    def player_id_to_column_id(self, player_id: int) -> str:
        """Simple function to get the column id based on player id

        Args:
            player_id (int): id of the player

        Returns:
            str: column id of the player, for instance "home_1"
        """
        return player_id_to_column_id(self.home_players, self.away_players, player_id)

    @requires_event_data
    def get_event(self, event_id: int) -> pd.Series:
        """Function to get the event with the given event_id

        Args:
            event_id (int): The id of the event

        Raises:
            ValueError: if the event with the given event_id is not found in the game

        Returns:
            pd.Series: The event with the given event_id
        """

        for event_type in ["pass", "shot", "dribble"]:
            extras = getattr(self, f"{event_type}_extras")
            if "event_id" in extras.columns and event_id in extras["event_id"].values:
                events = self._get_event_type_dataframe(event_type)
                return events[events["event_id"] == event_id].iloc[0]
        if event_id in self.event_data["event_id"].values:
            return self.event_data[self.event_data["event_id"] == event_id].iloc[0]
        else:
            raise ValueError(f"Event with id {event_id} not found in the game.")

    @requires_tracking_data
    def get_frames(
        self, frames: int | list[int], playing_direction: str = "home_oriented"
    ) -> pd.DataFrame:
        """Function to get the frames of the game with the given frame indexes

        Args:
            frames (int|list[int]): The frames of the game
            playing_direction (str, optional): The coordinate system of the frame.
                Defaults to "home_oriented", options are {home_oriented, away_oriented,
                possession_oriented, out_of_possession_oriented}. For more info on the
                coordinate systems, see the documentation
        Returns:
            pd.DataFrame: The frame of the game with the given frames
        """
        if isinstance(frames, (int, np.integer)):
            frames = [frames]

        unrecognized_frames = [
            frame for frame in frames if frame not in self.tracking_data["frame"].values
        ]
        if len(unrecognized_frames) > 0:
            raise ValueError(f"Frame(s) {unrecognized_frames} not found in the game.")

        if playing_direction == "team_oriented":
            warnings.warn(
                "'team_oriented' is deprecated and will be removed in a future "
                "version. Use 'home_oriented' instead",
                category=DataBallPyWarning,
            )
            return self.tracking_data.loc[self.tracking_data["frame"].isin(frames)]
        elif playing_direction == "home_oriented":
            return self.tracking_data.loc[self.tracking_data["frame"].isin(frames)]
        elif playing_direction == "away_oriented":
            suffixes = ("_x", "_y", "_vx", "_vy", "_ax", "_ay")
            cols_to_swap = [
                col for col in self.tracking_data.columns if col.endswith(suffixes)
            ]
            temp_td = self.tracking_data.loc[
                self.tracking_data["frame"].isin(frames)
            ].copy()
            temp_td[cols_to_swap] *= -1
            return temp_td
        elif playing_direction == "possession_oriented":
            suffixes = ("_x", "_y", "_vx", "_vy", "_ax", "_ay")
            cols_to_swap = [
                col for col in self.tracking_data.columns if col.endswith(suffixes)
            ]
            temp_td = self.tracking_data.loc[
                self.tracking_data["frame"].isin(frames)
            ].copy()
            temp_td.loc[temp_td["team_possession"] == "away", cols_to_swap] *= -1
            return temp_td
        elif playing_direction == "out_of_possession_oriented":
            suffixes = ("_x", "_y", "_vx", "_vy", "_ax", "_ay")
            cols_to_swap = [
                col for col in self.tracking_data.columns if col.endswith(suffixes)
            ]
            temp_td = self.tracking_data.loc[
                self.tracking_data["frame"].isin(frames)
            ].copy()
            temp_td.loc[temp_td["team_possession"] == "home", cols_to_swap] *= -1
            return temp_td
        else:
            raise ValueError(f"Coordinate system {playing_direction} is not supported.")

    @requires_event_data
    def to_spadl(
        self,
        game_id: int | str | None = None,
        playing_direction: str = "home_oriented",
        coordinate_system: str = "databallpy",
    ) -> pd.DataFrame:
        """Function to convert the event data of the game to SPADL actions (Decroos
        et al., 2019), using the home team and pitch dimensions of the game. See
        EventData.to_spadl for more info on the conversion and the output columns.

        Args:
            game_id (int | str | None, optional): The value of the game_id column.
                Defaults to None.
            playing_direction (str, optional): The playing direction of the actions.
                Defaults to "home_oriented", options are {home_oriented,
                away_oriented, possession_oriented, out_of_possession_oriented}.
                Possession oriented means the team performing the action plays from
                left to right, like ``socceraction.spadl.play_left_to_right``.
            coordinate_system (str, optional): The coordinate system of the actions.
                Defaults to "databallpy", meters on the actual pitch with (0, 0) at
                the centre spot. With "spadl" the coordinates are rescaled to the
                105x68 SPADL field with (0, 0) in the bottom left corner.

        Raises:
            DataBallPyError: if the game has no event data.
            NotImplementedError: if the event data is from InStat.
            ValueError: if the playing_direction or coordinate_system is not
                supported.

        Returns:
            pd.DataFrame: The SPADL actions of the game.

        Example:
            >>> from databallpy import get_open_game
            >>> game = get_open_game(provider="metrica")
            >>> actions = game.to_spadl(
            ...     playing_direction="possession_oriented", coordinate_system="spadl"
            ... )
        """
        return self.event_data.to_spadl(
            home_team_id=self.home_team_id,
            pitch_dimensions=self.pitch_dimensions,
            game_id=game_id,
            playing_direction=playing_direction,
            coordinate_system=coordinate_system,
        )

    @requires_event_data
    def to_atomic_spadl(
        self,
        game_id: int | str | None = None,
        playing_direction: str = "home_oriented",
        coordinate_system: str = "databallpy",
    ) -> pd.DataFrame:
        """Function to convert the event data of the game to Atomic-SPADL actions
        (Decroos et al., 2020), using the home team and pitch dimensions of the
        game. See EventData.to_atomic_spadl for more info on the conversion and the
        output columns.

        Args:
            game_id (int | str | None, optional): The value of the game_id column.
                Defaults to None.
            playing_direction (str, optional): The playing direction of the actions.
                Defaults to "home_oriented", options are {home_oriented,
                away_oriented, possession_oriented, out_of_possession_oriented}.
                Possession oriented means the team performing the action plays from
                left to right, like ``socceraction.spadl.play_left_to_right``.
            coordinate_system (str, optional): The coordinate system of the actions.
                Defaults to "databallpy", meters on the actual pitch with (0, 0) at
                the centre spot. With "spadl" the coordinates are rescaled to the
                105x68 SPADL field with (0, 0) in the bottom left corner.

        Raises:
            DataBallPyError: if the game has no event data.
            NotImplementedError: if the event data is from InStat.
            ValueError: if the playing_direction or coordinate_system is not
                supported.

        Returns:
            pd.DataFrame: The Atomic-SPADL actions of the game.

        Example:
            >>> from databallpy import get_open_game
            >>> game = get_open_game(provider="metrica")
            >>> actions = game.to_atomic_spadl(
            ...     playing_direction="possession_oriented", coordinate_system="spadl"
            ... )
        """
        return self.event_data.to_atomic_spadl(
            home_team_id=self.home_team_id,
            pitch_dimensions=self.pitch_dimensions,
            game_id=game_id,
            playing_direction=playing_direction,
            coordinate_system=coordinate_system,
        )

    @requires_tracking_data
    def get_event_frame(
        self, event_id: int | str, playing_direction: str = "home_oriented"
    ) -> pd.DataFrame:
        """Function to get the frame of the event with the given event_id

        Args:
            event_id (int | str): The id of the event
            playing_direction (str, optional): The coordinate system of the frame.
                Defaults to "home_oriented", options are {home_oriented, away_oriented,
                possession_oriented, out_of_possession_oriented}. For more info on the
                coordinate systems, see the documentation. Note that "possession_oriented"
                and "out_of_possession_oriented" are based on which team has possession
                at this frame, not on which team performed the queried event.

        Raises:
            ValueError: if the event with the given event_id is not found in the game
            ValueError: if the event with the given event_id is not found in the
                tracking data

        Returns:
            pd.DataFrame: The frame of the game with the given event_id
        """
        if not self._is_synchronised:
            raise DataBallPyError(
                "Tracking and event data are not synchronised yet. Please run the"
                " synchronise_tracking_and_event_data() method first."
            )
        event_series = self.get_event(event_id)
        frame_id = self.tracking_data.loc[
            self.tracking_data["event_id"] == event_series.event_id, "frame"
        ].iloc[0]
        return self.get_frames(frame_id, playing_direction=playing_direction)

    @requires_tracking_data
    @requires_event_data
    def synchronise_tracking_and_event_data(
        self,
        n_batches: int | str = "smart",
        verbose: bool = True,
        offset: int = 1,
        cost_functions: dict = {},
        _optimize: bool = False,
    ):
        """Function that synchronises tracking and event data using Needleman-Wunsch
           algorithmn. Based on: https://kwiatkowski.io/sync.soccer

        Args:
            game (Game): Game object
            n_batches (int or str): the number of batches that are created. A
                higher number of batches reduces the time the code takes to load,
                but reduces the accuracy for events close to the splits.
                Default = 'smart'. If 'smart', the number of batches is determined
                based on the number of dead moments in the game.
            verbose (bool, optional): Wheter or not to print info about the progress
                in the terminal. Defaults to True.
            offset (float, optional): Offset in seconds that is added to the difference
                between the first event and the first tracking frame. This is done
                because this way the event is synced to the last frame the ball is close
                to a player. Which often corresponds with the event (pass and shots).
                Defaults to 1.0.
            cost_functions (dict, optional): Dictionary containing the cost functions
                that are used to calculate the similarity between the tracking and event
                data. The keys of the dictionary are SPADL action types (e.g. 'cross')
                or databallpy events ('pass', 'shot', 'dribble', 'tackle', 'own_goal'),
                the values are the cost functions. A cost function of the action type
                has priority over the one of the databallpy event. The cost functions
                will be called with the tracking data and the event as arguments. The
                cost functions should return an array containing the cost of the
                similarity between the tracking data and the event, scaled between 0
                and 1. If no cost functions are passed, the default cost functions are
                used.
            _optimize (bool, optional): Whether or not to optimize the algorithm. If
                errors or warnings are raised, try if setting to False works. Defaults
                to False.

        All SPADL action types are synced, except for 'foul' and 'non_action'. By
        default, release actions (passes, clearances and bad touches) and shots are
        synced to the moment the ball leaves the player, arrival actions (dribbles,
        take ons, interceptions and keeper actions) to the moment the ball arrives at
        the player, and other actions with a general cost function. Event data without
        SPADL action types falls back on the databallpy events: 'pass', 'shot',
        'dribble', 'tackle' and 'own_goal'.

        Adds the tracking_frame, sync_certainty, tracking_start_x and
        tracking_start_y columns to the event data. tracking_start_x/y are the ball
        location in the synced frame, the start_x/y columns keep the location of the
        event data provider.

        """
        LOGGER.info(f"Trying to synchronise tracking and event data of {self.name}.")
        if not self.allow_synchronise_tracking_and_event_data:
            message = (
                "Synchronising tracking and event data is not allowed. The quality "
                "checks of the tracking data showed that the quality was poor."
            )
            LOGGER.error(message)
            raise DataBallPyError(message)

        for col in ["sync_certainty", "databallpy_event", "action_type", "event_id"]:
            if col in self.tracking_data.columns:
                self.tracking_data.drop(columns=[col], inplace=True)
        for col in [
            "tracking_frame",
            "sync_certainty",
            "tracking_start_x",
            "tracking_start_y",
        ]:
            if col in self.event_data.columns:
                self.event_data.drop(columns=[col], inplace=True)

        self.tracking_data = pre_compute_synchronisation_variables(
            self.tracking_data, self.tracking_data.frame_rate, self.pitch_dimensions
        )
        # reduce standard error by aligning trakcing and event data on first event
        changed_event_data = align_event_data_datetime(
            self.event_data.copy(),
            self.tracking_data,
            offset=offset,
            periods=self.periods,
        )
        tracking_info, event_info = synchronise_tracking_and_event_data(
            tracking_data=self.tracking_data,
            event_data=changed_event_data,
            home_players=self.home_players,
            away_players=self.away_players,
            cost_functions=cost_functions,
            n_batches=n_batches,
            optimize=_optimize,
            verbose=verbose,
        )
        # update tracking and event data
        tracking_info[["databallpy_event", "action_type"]] = tracking_info[
            ["databallpy_event", "action_type"]
        ].replace({np.nan: None})
        self.tracking_data = pd.concat([self.tracking_data, tracking_info], axis=1)
        self.event_data = pd.concat([self.event_data, event_info], axis=1)
        self.tracking_data["event_id"] = (
            self.tracking_data["event_id"]
            .infer_objects(copy=False)
            .fillna(MISSING_INT)
            .astype(np.int64)
        )
        self.tracking_data["sync_certainty"] = self.tracking_data[
            "sync_certainty"
        ].infer_objects()
        self.event_data["tracking_frame"] = (
            self.event_data["tracking_frame"]
            .infer_objects(copy=False)
            .fillna(MISSING_INT)
            .astype(np.int64)
        )
        self.event_data["sync_certainty"] = self.event_data[
            "sync_certainty"
        ].infer_objects()

        # the ball location at the synced frame, separate from the event data location
        is_synced = self.event_data["tracking_frame"] != MISSING_INT
        synced_frames = self.event_data.loc[is_synced, "tracking_frame"]
        for col in ["x", "y"]:
            self.event_data[f"tracking_start_{col}"] = np.nan
            self.event_data.loc[is_synced, f"tracking_start_{col}"] = (
                self.tracking_data.loc[synced_frames, f"ball_{col}"].values
            )

        # remove columns that are not needed anymore (added for synchronisation)
        self.tracking_data.drop(
            ["goal_angle_home_team", "goal_angle_away_team"],
            axis=1,
            inplace=True,
        )

        self._is_synchronised = True

    def __eq__(self, other):
        if not isinstance(other, Game):
            return False
        for current_field in fields(self):
            if current_field.name == "_check_inputs_":
                continue
            if not _values_are_equal_(
                getattr(self, current_field.name), getattr(other, current_field.name)
            ):
                return False

        return True

    def copy(self) -> "Game":
        """Function to create a copy of the game object

        Returns:
            Game: copy of the game object
        """
        copied_kwargs = {
            f.name: _copy_value_(getattr(self, f.name)) for f in fields(self)
        }
        return Game(**copied_kwargs)

    def save_game(
        self,
        name: str | None = None,
        path: str | None = None,
        verbose: bool = True,
        allow_overwrite: bool = False,
    ) -> None:
        """Function to save the current game object. The path name will create a
        folder with different parquet and json files that stores all the information
        of the match. Mixed integer/string columns are JSON-encoded in parquet
        and restored by get_saved_game using the column names in metadata.json.

        Args:
            name (str): name of the folder where the match will be saved,
            if not provided or not a string the name will be the name of the game.
            path (str): path to the directory where the folder will be saved. If
            not provided, the current working directory will be used.
            verbose (bool): if True, saved name will be printed
            allow_overwrite (bool): if True, the function will overwrite the
            existing folder with the same name.
        """
        name = name if isinstance(name, str) else self.name.replace(":", "_")
        path = path if path is not None else os.getcwd()

        folder_path = os.path.join(path, name)

        if os.path.exists(folder_path) and not allow_overwrite:
            raise ValueError(
                f"Folder {folder_path} already exists, set allow_overwrite to True to overwrite"
            )

        os.makedirs(folder_path, exist_ok=True)
        json_encoded_columns = {}
        dataframe_names = [
            "tracking_data",
            "event_data",
            "periods",
            "home_players",
            "away_players",
            "dribble_extras",
            "shot_extras",
            "pass_extras",
        ]
        freeze_frame_path = os.path.join(folder_path, "freeze_frame_data.parquet")
        if len(self.freeze_frame_data.columns) > 0:
            dataframe_names.append("freeze_frame_data")
        elif os.path.exists(freeze_frame_path):
            # do not leave the freeze frames of an overwritten game behind
            os.remove(freeze_frame_path)
        for dataframe_name in dataframe_names:
            dataframe = getattr(self, dataframe_name)
            id_columns = [
                column
                for column in dataframe.select_dtypes(include="object")
                if column == "id" or column.endswith("_id")
            ]
            columns = [
                column
                for column in id_columns
                if pd.api.types.infer_dtype(dataframe[column])
                in ("mixed-integer", "mixed")
            ]
            if (
                dataframe_name == "freeze_frame_data"
                and "visible_area" in dataframe.columns
            ):
                # the visible area polygons are lists of points
                columns.append("visible_area")
            if columns:
                # Parquet cannot mix string IDs with integer missing-value markers.
                # JSON preserves both types without changing the in-memory game.
                dataframe = dataframe.copy()
                for column in columns:
                    dataframe[column] = dataframe[column].map(
                        lambda value: json.dumps(
                            value.item() if isinstance(value, np.generic) else value
                        ),
                        na_action="ignore",
                    )
                json_encoded_columns[dataframe_name] = columns
            dataframe.to_parquet(os.path.join(folder_path, f"{dataframe_name}.parquet"))

        metadata_info = {
            "json_encoded_columns": json_encoded_columns,
            "event_data_provider": self.event_data.provider,
            "tracking_data_provider": self.tracking_data.provider,
            "tracking_data_frame_rate": self.tracking_data.frame_rate,
            "freeze_frame_data_provider": self.freeze_frame_data.provider,
            "pitch_dimensions": self.pitch_dimensions,
            "home_team_id": self.home_team_id,
            "home_team_name": self.home_team_name,
            "home_score": self.home_score,
            "home_formation": self.home_formation,
            "away_team_id": self.away_team_id,
            "away_team_name": self.away_team_name,
            "away_score": self.away_score,
            "away_formation": self.away_formation,
            "country": self.country,
            "allow_synchronise_tracking_and_event_data": self.allow_synchronise_tracking_and_event_data,
            "_is_synchronised": self._is_synchronised,
            "_tracking_timestamp_is_precise": self._tracking_timestamp_is_precise,
            "_event_timestamp_is_precise": self._event_timestamp_is_precise,
            "_periods_changed_playing_direction": self._periods_changed_playing_direction,
        }
        with open(os.path.join(folder_path, "metadata.json"), "w") as f:
            json.dump(metadata_info, f, default=_serialize_numpy_number)

        if verbose:
            print(f"Game saved in {folder_path}")


_dataclass_init = Game.__init__


@wraps(_dataclass_init)
def _init_with_deprecated_event_kwargs(self, *args, **kwargs):
    """Accept the deprecated ``shot_events``, ``dribble_events`` and ``pass_events``
    keyword arguments and convert them to the extra information of the events."""
    for event_type in EVENT_TYPES:
        if f"{event_type}_events" not in kwargs:
            continue
        event_df = kwargs.pop(f"{event_type}_events")
        warnings.warn(
            f"Passing `{event_type}_events` to Game is deprecated and will be removed "
            f"in v0.11.0, pass `{event_type}_extras` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if isinstance(event_df, pd.DataFrame):
            event_df = get_event_extras_from_dataframe(event_df, event_type)
        kwargs.setdefault(f"{event_type}_extras", event_df)
    _dataclass_init(self, *args, **kwargs)


Game.__init__ = _init_with_deprecated_event_kwargs


@logging_wrapper(__file__)
def check_inputs_game_object(game: Game):
    """Function to check if the inputs of the game object are correct

    Args:
        game (Game): game object
    """
    LOGGER.info("Checking the inputs of the game object")
    # tracking_data
    if not isinstance(game.tracking_data, TrackingData):
        raise TypeError(
            f"tracking data should be an instance of the TrackingData class, not a {type(game.tracking_data)}"
        )

    if len(game.tracking_data) > 0:
        TrackingDataSchema.validate(game.tracking_data)
        # tracking data provider
        if not isinstance(game.tracking_data.provider, str):
            raise TypeError(
                "tracking data provider should be a string, not a "
                f"{type(game.tracking_data.provider)}"
            )

    # event_data
    if not isinstance(game.event_data, EventData):
        raise TypeError(
            f"event data should be a EventData class, not a {type(game.event_data)}"
        )
    if len(game.event_data) > 0:
        EventDataSchema.validate(game.event_data)

    # pitch_dimensions
    if not isinstance(game.pitch_dimensions, (list, tuple)):
        raise TypeError(
            f"pitch_dimensions ({game.pitch_dimensions}) should be a "
            f"list, not a {type(game.pitch_dimensions)}"
        )
    if not len(game.pitch_dimensions) == 2:
        raise ValueError(
            "pitch_dimensions should contain, two values: a length and a width "
            f"of the pitch, current input is {game.pitch_dimensions}"
        )
    if not all([isinstance(x, (float, np.floating)) for x in game.pitch_dimensions]):
        raise TypeError(
            "Both values in pitch dimensions should by floats, current inputs "
            f"{[type(x) for x in game.pitch_dimensions]}"
        )
    if not 70 < game.pitch_dimensions[0] < 130:
        raise ValueError(
            "The length of the pitch should be between 70 and 130 meters, "
            f"current input is {game.pitch_dimensions[0]}"
        )

    if not 45 < game.pitch_dimensions[1] < 90:
        raise ValueError(
            "The width of the pitch should be between 45 and 90 meters, "
            f"current input is {game.pitch_dimensions[1]}"
        )

    # periods
    if not isinstance(game.periods, pd.DataFrame):
        raise TypeError(
            f"periods_frames should be a pandas dataframe, not a {type(game.periods)}"
        )
    if "period_id" not in game.periods.columns:
        raise ValueError("'period' should be one of the columns in period_frames")

    if any(
        [
            x not in game.periods["period_id"].value_counts().index
            for x in [1, 2, 3, 4, 5]
        ]
    ) or not all(game.periods["period_id"].value_counts() == 1):
        res = game.periods["period_id"]
        raise ValueError(
            "'period' column in period_frames should contain only the values "
            f"[1, 2, 3, 4, 5]. Now it's {res}"
        )

    for col in [col for col in game.periods if "datetime" in col]:
        if not pd.isnull(game.periods[col]).all() and game.periods[col].dt.tz is None:
            raise ValueError(f"{col} column in periods should have a timezone")

    # frame_rate
    if (
        not pd.isnull(game.tracking_data.frame_rate)
        and not game.tracking_data.frame_rate == MISSING_INT
    ):
        if not isinstance(
            game.tracking_data.frame_rate, (int, np.integer, float, np.floating)
        ):
            raise TypeError(
                f"frame_rate should be an integer or a float, not a {type(game.tracking_data.frame_rate)}"
            )
        if game.tracking_data.frame_rate < 1:
            raise ValueError(
                f"frame_rate should be positive, not {game.tracking_data.frame_rate}"
            )

    # team id's
    for team, team_id in zip(["home", "away"], [game.home_team_id, game.away_team_id]):
        if not isinstance(team_id, (int, np.integer)) and not isinstance(team_id, str):
            raise TypeError(
                f"{team} team id should be an integer or string, not a {type(team_id)}"
            )

    # team names
    for team, name in zip(["home", "away"], [game.home_team_name, game.away_team_name]):
        if not isinstance(name, str):
            raise TypeError(f"{team} team name should be a string, not a {type(name)}")

    # team scores
    for team, score in zip(["home", "away"], [game.home_score, game.away_score]):
        if not pd.isnull(score) and not score == MISSING_INT:
            if not isinstance(score, (int, np.integer)):
                raise TypeError(
                    f"{team} team score should be an integer, not a {type(score)}"
                )
            if score < 0:
                raise ValueError(f"{team} team score should positive, not {score}")

    # team formations
    for team, form in zip(["home", "away"], [game.home_formation, game.away_formation]):
        if form is not None and not form == MISSING_INT:
            if not isinstance(form, str):
                raise TypeError(
                    f"{team} team formation should be a string, not a {type(form)}"
                )
            if len(form) > 5:
                raise ValueError(
                    f"{team} team formation should be of length 5 or smaller "
                    f"('1433'), not {len(form)}"
                )

    # team players
    for players_df in [game.home_players, game.away_players]:
        if not isinstance(players_df, pd.DataFrame):
            raise TypeError(
                f"home and away players should be a pd df, not {type(players_df)}"
            )
        PlayersSchema.validate(players_df)

    # check for direction of play
    for _, period_row in game.periods.iterrows():
        if "start_frame" not in period_row.index:
            continue
        frame = period_row["start_frame"]
        if (
            game.tracking_data.empty
            or len(game.tracking_data[game.tracking_data["frame"] == frame].index) == 0
        ):
            continue
        idx = game.tracking_data[game.tracking_data["frame"] == frame].index[0]
        period = period_row["period_id"]
        home_x = [
            x + "_x" for x in game.get_column_ids(team="home", min_minutes_played=0.0)
        ]
        away_x = [
            x + "_x" for x in game.get_column_ids(team="away", min_minutes_played=0.0)
        ]
        if game.tracking_data.loc[idx, home_x].mean() > 0:
            centroid_x = game.tracking_data.loc[idx, home_x].mean()
            warnings.warn(
                "The home team should be represented as playing from left to "
                f"right the whole game. At the start of period {period} the x "
                f"centroid of the home team is {centroid_x}.",
                category=DataBallPyWarning,
            )

        if game.tracking_data.loc[idx, away_x].mean() < 0:
            centroid_x = game.tracking_data.loc[idx, away_x].mean()
            warnings.warn(
                "The away team should be represented as playing from right to "
                f"left the whole game. At the start of period {period} the x "
                f"centroid of the away team is {centroid_x}.",
                category=DataBallPyWarning,
            )

    # check the extra information of the shot, pass and dribble events
    for event_type in EVENT_TYPES:
        extras = getattr(game, f"{event_type}_extras")
        if not isinstance(extras, pd.DataFrame):
            raise TypeError(
                f"{event_type}_extras should be a dataframe, not a {type(extras)}"
            )

    # freeze frame data
    if not isinstance(game.freeze_frame_data, FreezeFrameData):
        raise TypeError(
            "freeze frame data should be an instance of the FreezeFrameData class, "
            f"not a {type(game.freeze_frame_data)}"
        )
    if not game.freeze_frame_data.index.is_unique:
        raise ValueError("The index (event_id) of the freeze frame data is not unique")

    # country
    if not isinstance(game.country, (str, type(None))):
        raise TypeError(
            f"country should be a string or None, not a {type(game.country)}"
        )
