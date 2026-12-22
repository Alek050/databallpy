import json
import os
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from databallpy.data_parsers import Metadata
from databallpy.data_parsers.event_data_parsers import (
    download_statsbomb_api_game,
    download_statsbomb_open_game,
    download_wyscout_open_game,
    load_fifa_event_data,
    load_instat_event_data,
    load_metrica_event_data,
    load_metrica_open_event_data,
    load_opta_event_data,
    load_scisports_event_data,
    load_sportec_event_data,
    load_sportec_open_event_data,
    load_statsbomb_360_data,
    load_statsbomb_event_data,
    load_wyscout_event_data,
)
from databallpy.data_parsers.event_data_parsers.utils import _add_spadl_columns
from databallpy.data_parsers.kloppy_parsers import (
    convert_kloppy_event_dataset,
    convert_kloppy_tracking_dataset,
    periods_from_kloppy,
    players_from_kloppy,
)
from databallpy.data_parsers.tracking_data_parsers import (
    load_inmotio_tracking_data,
    load_metrica_open_tracking_data,
    load_metrica_tracking_data,
    load_sportec_open_tracking_data,
    load_tracab_tracking_data,
)
from databallpy.data_parsers.tracking_data_parsers.utils import (
    _quality_check_tracking_data,
)
from databallpy.events.spadl import add_carries_to_event_data
from databallpy.features.expected_values import get_xt
from databallpy.game import Game
from databallpy.schemas import (
    EventData,
    EventDataSchema,
    FreezeFrameData,
    TrackingData,
    TrackingDataSchema,
)
from databallpy.utils.align_player_ids import (
    align_player_ids_jersey,
    align_player_ids_name_similarity,
)
from databallpy.utils.constants import MISSING_INT
from databallpy.utils.event_extras import (
    EVENT_TYPES,
    create_all_event_extras,
    get_event_extras_from_dataframe,
)
from databallpy.utils.logging import create_logger, logging_wrapper
from databallpy.utils.utils import get_databallpy_events, resolve_cache_dir

if TYPE_CHECKING:
    from kloppy.domain import EventDataset, TrackingDataset

LOGGER = create_logger(__name__)


logging_wrapper(__file__)


def get_game(
    tracking_data_loc: str | None = None,
    tracking_metadata_loc: str | None = None,
    event_data_loc: str | None = None,
    event_metadata_loc: str | None = None,
    event_match_loc: str | None = None,
    event_lineup_loc: str | None = None,
    tracking_data_provider: str | None = None,
    event_data_provider: str | None = None,
    check_quality: bool = True,
    _check_game_class_: bool = True,
    verbose: bool = True,
    *,
    period_id: int | list[int] | None = None,
    frames: tuple[int, int] | None = None,
    event_360_loc: str | None = None,
    event_game_id: int | None = None,
    event_competition_id: int | None = None,
    event_season_id: int | None = None,
    event_credentials: dict[str, str] | None = None,
) -> Game:
    """
    Function to get all information of a game given its datasources

    Args:
        tracking_data_loc (str, optional): location of the tracking data.
            Defaults to None.
        tracking_metadata_loc (str, optional): location of the metadata of the tracking
            data. Defaults to None.
        event_data_loc (str, optional): location of the event data. Defaults to None.
        event_metadata_loc (str, optional): location of the metadata of the event data.
            Defaults to None.
        event_match_loc (str, optional): location of the game file of the event data.
            Only used for statsbomb and wyscout event data. For wyscout, it is only
            needed when the event data file has no match information, like the open
            data. Defaults to None.
        event_lineup_loc (str, optional): location of the lineup file of the event data.
            Only used for statsbomb event data. Defaults to None.
        tracking_data_provider (str, optional): provider of the tracking data. Defaults
            to None. Supported providers are [tracab, metrica, inmotio]
        event_data_provider (str, optional): provider of the event data. Defaults to
            None. Supported providers are [opta, statsperform, metrica, instat,
            scisports, statsbomb, sportec, dfl, fifa, wyscout]. "statsperform" is an
            alias for "opta" (StatsPerform acquired Opta) and behaves identically.
        check_quality (bool, optional): whether you want to check the quality of the
            tracking data. Defaults to True
        verbose (bool, optional): whether or not to print info about progress
        period_id (int | list[int], optional): only load the tracking data frames of
            these period(s). Defaults to None (load all periods).
        frames (tuple[int, int], optional): only load the tracking data frames between
            the first and the last frame, inclusive. Defaults to None (load all frames).
        event_360_loc (str, optional): location of the StatsBomb 360 file with the
            freeze frames of the events, stored in ``game.freeze_frame_data``. Only
            used for statsbomb event data. Defaults to None.
        event_game_id (int, optional): the StatsBomb id of the game, to load the event
            data (and the 360 data if available) with the StatsBomb API instead of
            from files. Requires ``event_competition_id``, ``event_season_id`` and the
            statsbombpy package: ``pip install 'databallpy[statsbombpy]'``. Only used
            for statsbomb event data. Defaults to None.
        event_competition_id (int, optional): the StatsBomb id of the competition of
            the game. Only used with ``event_game_id``. Defaults to None.
        event_season_id (int, optional): the StatsBomb id of the season of the game.
            Only used with ``event_game_id``. Defaults to None.
        event_credentials (dict[str, str], optional): the credentials of the StatsBomb
            API, with the keys "user" and "passwd". Only used with ``event_game_id``.
            Defaults to None, which uses the environment variables ``SB_USERNAME`` and
            ``SB_PASSWORD``. Without credentials, only the open data of StatsBomb is
            available.

    Returns:
        (Game): a game object with all information available of the game.

    Note:
        The metadata, and thus the periods and the event data, always describe the
        full game, also when only a part of the tracking data is loaded.
    """
    api_ids = (event_game_id, event_competition_id, event_season_id)
    if any(api_id is not None for api_id in api_ids) or event_credentials is not None:
        event_locs = (event_data_loc, event_match_loc, event_lineup_loc, event_360_loc)
        if event_data_provider != "statsbomb":
            raise ValueError(
                "event_game_id, event_competition_id, event_season_id and "
                "event_credentials are only supported with statsbomb as event data "
                "provider"
            )
        if any(api_id is None for api_id in api_ids):
            raise ValueError(
                "Please provide event_game_id, event_competition_id and event_season_id"
                " to load the event data with the StatsBomb API"
            )
        if any(event_loc is not None for event_loc in event_locs):
            raise ValueError(
                "Please provide either the locations of the statsbomb event data files, "
                "or the ids to load the event data with the StatsBomb API, not both"
            )
        with tempfile.TemporaryDirectory() as directory:
            return get_game(
                tracking_data_loc=tracking_data_loc,
                tracking_metadata_loc=tracking_metadata_loc,
                tracking_data_provider=tracking_data_provider,
                event_data_provider=event_data_provider,
                check_quality=check_quality,
                _check_game_class_=_check_game_class_,
                verbose=verbose,
                period_id=period_id,
                frames=frames,
                **download_statsbomb_api_game(
                    *api_ids, Path(directory), event_credentials
                ),
            )

    LOGGER.info(
        "Trying to load a new game in get_game();"
        f"\n\tTracking data loc: {str(tracking_data_loc)}"
        f"\n\tTracking data provider: {str(tracking_data_provider)}"
        f"\n\tEvent data loc: {str(event_data_loc)}"
        f"\n\tEven data provider: {str(event_data_provider)}"
        f"\n\tCheck quality: {str(check_quality)}"
        f"\n\tVerbose: {str(verbose)}"
    )

    if (
        event_data_loc
        and event_metadata_loc is None
        and event_data_provider not in ["scisports", "statsbomb", "wyscout"]
    ):
        raise ValueError(
            "Please provide an event metadata location when providing an event"
            " data location"
        )
    elif event_data_loc and event_data_provider is None:
        raise ValueError(
            "Please provide an event data provider when providing an event data location"
        )
    elif event_metadata_loc and event_data_provider is None:
        raise ValueError(
            "Please provide an event data provider when providing an event"
            " metadata location"
        )
    elif event_data_provider == "statsbomb" and (
        event_match_loc is None or event_lineup_loc is None
    ):
        raise ValueError(
            "Please provivde both event_match_loc and event_lineup_loc when using statsbomb as event data provider"
        )
    elif event_360_loc is not None and event_data_provider != "statsbomb":
        raise ValueError(
            "event_360_loc is only supported with statsbomb as event data provider"
        )
    elif event_360_loc is not None and event_data_loc is None:
        raise ValueError(
            "Please provide the statsbomb event data (event_data_loc) when providing"
            " event_360_loc"
        )
    elif tracking_data_loc and tracking_data_provider is None:
        raise ValueError(
            "Please provide a tracking data provider when providing a tracking"
            " data location"
        )
    elif tracking_data_loc and tracking_metadata_loc is None:
        raise ValueError(
            "Please provide a tracking metadata location when providing a tracking"
            " data location"
        )

    uses_tracking_data = False
    uses_event_data = False

    tracking_precise_timestamps = {
        "tracab": True,
        "metrica": True,
        "inmotio": False,
        "sportec": True,
        "dfl": True,
    }

    event_precise_timestamps = {
        "opta": True,
        "statsperform": True,
        "metrica": True,
        "instat": False,
        "scisports": False,
        "sportec": True,
        "dfl": True,
        "statsbomb": False,
        "fifa": True,
        "wyscout": False,
    }

    uses_tracking_data = False
    uses_event_data = False

    # Check if event data should be loaded
    if event_data_loc and event_data_provider:
        event_data, event_metadata, databallpy_events = load_event_data(
            event_data_loc=event_data_loc,
            event_metadata_loc=event_metadata_loc,
            event_data_provider=event_data_provider,
            event_match_loc=event_match_loc,
            event_lineup_loc=event_lineup_loc,
        )
        if len(event_data) > 0:
            team_name_map = {
                event_metadata.home_team_id: event_metadata.home_team_name,
                event_metadata.away_team_id: event_metadata.away_team_name,
            }
            event_data["team_name"] = event_data["team_id"].map(team_name_map)
        if _check_game_class_:
            EventDataSchema.validate(event_data)
        uses_event_data = True

    LOGGER.info(
        "Succesfully passed input checks. Attempting to load the base data (get_game())."
    )

    # Check if tracking data should be loaded
    if tracking_data_loc and tracking_metadata_loc and tracking_data_provider:
        tracking_data, tracking_metadata = load_tracking_data(
            tracking_data_loc=tracking_data_loc,
            tracking_metadata_loc=tracking_metadata_loc,
            tracking_data_provider=tracking_data_provider,
            verbose=verbose,
            period_id=period_id,
            frames=frames,
        )
        if not uses_event_data:
            databallpy_events = create_all_event_extras({})
        if _check_game_class_:
            TrackingDataSchema.validate(tracking_data)
        uses_tracking_data = True

    if not uses_event_data and not uses_tracking_data:
        raise ValueError("No data loaded, please provide data locations and providers")

    LOGGER.info(
        f"Loaded data in get_game():\n\tTracking data: {str(uses_tracking_data)}"
        f"\n\tEvent data: {str(uses_event_data)}"
    )

    # extra checks when using both tracking and event data
    LOGGER.info("Combining info from tracking and event data in get_game()")
    if uses_tracking_data and uses_event_data:
        tracking_metadata.periods_frames = merge_metadata_periods(
            tracking_metadata.periods_frames, event_metadata.periods_frames
        )
        event_data, databallpy_events = rescale_event_data(
            tracking_metadata.pitch_dimensions,
            event_metadata.pitch_dimensions,
            event_data,
            databallpy_events,
        )
        tracking_metadata = align_player_and_team_ids(event_metadata, tracking_metadata)
        (
            event_metadata.home_players,
            event_metadata.away_players,
        ) = merge_player_info(tracking_metadata, event_metadata)

    # check quality of tracking data
    allow_synchronise = False
    if check_quality and uses_tracking_data:
        allow_synchronise = _quality_check_tracking_data(
            tracking_data,
            tracking_metadata.frame_rate,
            tracking_metadata.periods_frames,
        )
        allow_synchronise = False if not uses_event_data else allow_synchronise

    changed_periods = None
    if uses_tracking_data:
        changed_periods = tracking_metadata.periods_changed_playing_direction

    if uses_event_data:
        event_data = _add_carries(
            event_data,
            tracking_metadata.pitch_dimensions
            if uses_tracking_data
            else event_metadata.pitch_dimensions,
            list(databallpy_events.values()),
        )
        # the xT is computed in the coordinates of the event data provider, like it
        # was before the event data was rescaled to the tracking data dimensions
        xt_event_data = event_data
        if uses_tracking_data:
            xt_event_data, _ = rescale_event_data(
                event_metadata.pitch_dimensions,
                tracking_metadata.pitch_dimensions,
                event_data[["action_type", "team_id", "start_x", "start_y"]].copy(),
            )
        event_data["xt"] = get_xt(xt_event_data, event_metadata.home_team_id)
        home_players = event_metadata.home_players
        away_players = event_metadata.away_players
    else:
        home_players = tracking_metadata.home_players
        away_players = tracking_metadata.away_players

    freeze_frame_data = FreezeFrameData()
    if event_360_loc is not None:
        # loaded after the carries are added and the event data is rescaled, so the
        # freeze frames match the final event ids and pitch dimensions
        freeze_frame_data = load_statsbomb_360_data(
            three_sixty_loc=event_360_loc,
            lineup_loc=event_lineup_loc,
            event_data=event_data,
            metadata=event_metadata,
            pitch_dimensions=tracking_metadata.pitch_dimensions
            if uses_tracking_data
            else event_metadata.pitch_dimensions,
        )

    LOGGER.info("Creating game object in get_game()")
    game = Game(
        tracking_data=TrackingData(
            tracking_data,
            provider=tracking_data_provider,
            frame_rate=tracking_metadata.frame_rate,
        )
        if uses_tracking_data
        else TrackingData(),
        event_data=EventData(event_data, provider=event_data_provider)
        if uses_event_data
        else EventData(),
        pitch_dimensions=tracking_metadata.pitch_dimensions
        if uses_tracking_data
        else event_metadata.pitch_dimensions,
        periods=tracking_metadata.periods_frames
        if uses_tracking_data
        else event_metadata.periods_frames,
        home_team_id=event_metadata.home_team_id
        if uses_event_data
        else tracking_metadata.home_team_id,
        home_formation=event_metadata.home_formation
        if uses_event_data
        else tracking_metadata.home_formation,
        home_score=event_metadata.home_score
        if uses_event_data
        else tracking_metadata.home_score,
        home_team_name=event_metadata.home_team_name
        if uses_event_data
        else tracking_metadata.home_team_name,
        home_players=home_players,
        away_team_id=event_metadata.away_team_id
        if uses_event_data
        else tracking_metadata.away_team_id,
        away_formation=event_metadata.away_formation
        if uses_event_data
        else tracking_metadata.away_formation,
        away_score=event_metadata.away_score
        if uses_event_data
        else tracking_metadata.away_score,
        away_team_name=event_metadata.away_team_name
        if uses_event_data
        else tracking_metadata.away_team_name,
        away_players=away_players,
        country=event_metadata.country if uses_event_data else tracking_metadata.country,
        allow_synchronise_tracking_and_event_data=allow_synchronise,
        shot_extras=databallpy_events["shot_events"],
        dribble_extras=databallpy_events["dribble_events"],
        pass_extras=databallpy_events["pass_events"],
        freeze_frame_data=freeze_frame_data,
        _event_timestamp_is_precise=event_precise_timestamps[event_data_provider]
        if uses_event_data
        else False,
        _tracking_timestamp_is_precise=tracking_precise_timestamps[
            tracking_data_provider
        ]
        if uses_tracking_data
        else False,
        _periods_changed_playing_direction=changed_periods,
        _check_inputs_=_check_game_class_,
    )
    LOGGER.info(f"Succesfully created game object: {game.name}")
    return game


@logging_wrapper(__file__)
def get_saved_game(name: str, path: str | None = None) -> Game:
    """Function to load a saved game object

    Args:
        name (str): the name with the to be loaded game, should be a folder.
        The folder should contain:
            - tracking_data.parquet
            - event_data.parquet
            - periods.parquet
            - pass_extras.parquet
            - shot_extras.parquet
            - dribble_extras.parquet
            - away_players.parquet
            - home_players.parquet
            - metadata.json
            - freeze_frame_data.parquet (only if the game has freeze frames)

            Games saved with databallpy versions before v0.8.2 contain
            pass_events.parquet, shot_events.parquet and dribble_events.parquet
            instead of the extras files.
       path (str, optional): path of directory where game is saved. If not
        provided, the current working directory will be used.

    Returns:
        Game: All information about the game
    """
    path = path if path is not None else os.getcwd()

    full_path = os.path.join(path, name)
    if not os.path.isdir(full_path):
        raise ValueError(f"Directory {full_path} does not exist")

    with open(os.path.join(full_path, "metadata.json"), "rb") as f:
        metadata = json.load(f)

    dataframes = {}
    for dataframe_name in (
        "tracking_data",
        "event_data",
        "periods",
        "home_players",
        "away_players",
        *[f"{event_type}_extras" for event_type in EVENT_TYPES],
        "freeze_frame_data",
    ):
        file_name = dataframe_name
        if dataframe_name == "freeze_frame_data" and not os.path.exists(
            os.path.join(full_path, "freeze_frame_data.parquet")
        ):
            continue
        if dataframe_name.endswith("_extras") and not os.path.exists(
            os.path.join(full_path, f"{dataframe_name}.parquet")
        ):
            # games saved before v0.8.2 store all attributes of the events
            file_name = dataframe_name.replace("_extras", "_events")
        dataframe = pd.read_parquet(os.path.join(full_path, f"{file_name}.parquet"))
        for column in metadata.get("json_encoded_columns", {}).get(file_name, []):
            dataframe[column] = _decode_json_column(dataframe[column])
        if file_name != dataframe_name:
            dataframe = get_event_extras_from_dataframe(
                dataframe, dataframe_name.removesuffix("_extras")
            )
        dataframes[dataframe_name] = dataframe

    # games saved before the SPADL columns were introduced do not have them yet, derive
    # a coarse action type from the databallpy event
    event_data = dataframes["event_data"]
    if len(event_data) > 0:
        if (
            "action_type" not in event_data.columns
            and "databallpy_event" in event_data.columns
        ):
            event_data["action_type"] = event_data["databallpy_event"].map(
                {
                    "pass": "pass",
                    "shot": "shot",
                    "dribble": "take_on",
                    "tackle": "tackle",
                }
            )
            event_data["action_type"] = event_data["action_type"].astype(object)
            event_data.loc[event_data["action_type"].isna(), "action_type"] = None
        dataframes["event_data"] = _add_spadl_columns(event_data)
        if "xt" not in dataframes["event_data"].columns:
            dataframes["event_data"]["xt"] = get_xt(
                dataframes["event_data"], metadata["home_team_id"]
            )

    return Game(
        tracking_data=TrackingData(
            dataframes["tracking_data"],
            provider=metadata["tracking_data_provider"],
            frame_rate=metadata["tracking_data_frame_rate"],
        ),
        event_data=EventData(
            dataframes["event_data"],
            provider=metadata["event_data_provider"],
        ),
        pitch_dimensions=metadata["pitch_dimensions"],
        periods=dataframes["periods"],
        home_team_id=metadata["home_team_id"],
        home_formation=metadata["home_formation"],
        home_score=metadata["home_score"],
        home_team_name=metadata["home_team_name"],
        home_players=dataframes["home_players"],
        away_team_id=metadata["away_team_id"],
        away_formation=metadata["away_formation"],
        away_score=metadata["away_score"],
        away_team_name=metadata["away_team_name"],
        away_players=dataframes["away_players"],
        country=metadata["country"],
        allow_synchronise_tracking_and_event_data=metadata[
            "allow_synchronise_tracking_and_event_data"
        ],
        shot_extras=dataframes["shot_extras"],
        dribble_extras=dataframes["dribble_extras"],
        pass_extras=dataframes["pass_extras"],
        freeze_frame_data=FreezeFrameData(
            dataframes.get("freeze_frame_data"),
            provider=metadata.get("freeze_frame_data_provider", "unspecified"),
        ),
        _tracking_timestamp_is_precise=metadata["_tracking_timestamp_is_precise"],
        _event_timestamp_is_precise=metadata["_event_timestamp_is_precise"],
        _periods_changed_playing_direction=metadata[
            "_periods_changed_playing_direction"
        ],
        _is_synchronised=metadata["_is_synchronised"],
        _check_inputs_=False,
    )


@logging_wrapper(__file__)
def load_tracking_data(
    *,
    tracking_data_loc: str,
    tracking_metadata_loc: str,
    tracking_data_provider: str,
    verbose: bool = True,
    period_id: int | list[int] | None = None,
    frames: tuple[int, int] | None = None,
) -> tuple[pd.DataFrame, Metadata]:
    """Function to load the tracking data of a game

    Args:
        tracking_data_loc (str): location of the tracking data file
        tracking_metadata_loc (str): location of the tracking metadata file
        tracking_data_provider (str): provider of the tracking data
        verbose (bool, optional): whether or not to print info about progress
        period_id (int | list[int], optional): only load the frames of these
            period(s). Defaults to None (load all periods).
        frames (tuple[int, int], optional): only load the frames between the first
            and the last frame, inclusive. Defaults to None (load all frames).

    Returns:
        Tuple[pd.DataFrame, Metadata]: tracking data and metadata of the game

    Note:
        The metadata always describes the full game, also when only a part of the
        tracking data is loaded.
    """

    if tracking_data_provider not in ["tracab", "metrica", "inmotio", "sportec", "dfl"]:
        raise ValueError(
            f"We do not support '{tracking_data_provider}' as tracking data provider"
            " yet, please open an issue in our Github repository."
        )

    # Get tracking data and tracking metadata
    if tracking_data_provider in ["tracab", "sportec", "dfl"]:
        tracking_data, tracking_metadata = load_tracab_tracking_data(
            tracking_data_loc,
            tracking_metadata_loc,
            verbose=verbose,
            period_id=period_id,
            frames=frames,
        )
    elif tracking_data_provider == "metrica":
        tracking_data, tracking_metadata = load_metrica_tracking_data(
            tracking_data_loc=tracking_data_loc,
            metadata_loc=tracking_metadata_loc,
            verbose=verbose,
            period_id=period_id,
            frames=frames,
        )
    elif tracking_data_provider == "inmotio":
        tracking_data, tracking_metadata = load_inmotio_tracking_data(
            tracking_data_loc=tracking_data_loc,
            metadata_loc=tracking_metadata_loc,
            verbose=verbose,
            period_id=period_id,
            frames=frames,
        )
    return tracking_data, tracking_metadata


@logging_wrapper(__file__)
def load_event_data(
    *,
    event_data_loc: str,
    event_metadata_loc: str,
    event_data_provider: str,
    event_match_loc: str,
    event_lineup_loc: str,
) -> tuple[pd.DataFrame, Metadata, dict]:
    """Function to load the event data of a game

    Args:
        event_data_loc (str): location of the event data file
        event_metadata_loc (str): location of the event metadata file
        event_data_provider (str): provider of the event data
        event_match_loc (str): location of match file (specific to statsbomb and
            wyscout)
        event_lineup_loc (str): location of lineup file (specific to statsbomb)

    Returns:
        Tuple[pd.DataFrame, Metadata]: event data and metadata of the game
    """

    if event_data_provider not in [
        "opta",
        "statsperform",
        "metrica",
        "instat",
        "scisports",
        "statsbomb",
        "sportec",
        "dfl",
        "fifa",
        "wyscout",
    ]:
        raise ValueError(
            f"We do not support '{event_data_provider}' as event data provider yet, "
            "please open an issue in our Github repository."
        )

    # Get event data and event metadata
    databallpy_events = create_all_event_extras({})
    if event_data_provider in ("opta", "statsperform"):
        event_data, event_metadata, databallpy_events = load_opta_event_data(
            f7_loc=event_metadata_loc, f24_loc=event_data_loc
        )
    elif event_data_provider == "metrica":
        event_data, event_metadata, databallpy_events = load_metrica_event_data(
            event_data_loc=event_data_loc, metadata_loc=event_metadata_loc
        )
    elif event_data_provider == "instat":
        warnings.warn(
            "event_data_provider 'instat' is deprecated and will be removed in "
            "version 0.10.0, since InStat Football has been merged into Hudl Wyscout.",
            category=DeprecationWarning,
            stacklevel=2,
        )
        event_data, event_metadata, _ = load_instat_event_data(
            event_data_loc=event_data_loc, metadata_loc=event_metadata_loc
        )
    elif event_data_provider == "scisports":
        event_data, event_metadata, databallpy_events = load_scisports_event_data(
            events_json=event_data_loc,
        )
    elif event_data_provider == "statsbomb":
        event_data, event_metadata, databallpy_events = load_statsbomb_event_data(
            events_loc=event_data_loc,
            match_loc=event_match_loc,
            lineup_loc=event_lineup_loc,
        )
    elif event_data_provider in ["sportec", "dfl"]:
        event_data, event_metadata, databallpy_events = load_sportec_event_data(
            event_data_loc=event_data_loc, metadata_loc=event_metadata_loc
        )
    elif event_data_provider == "fifa":
        event_data, event_metadata, databallpy_events = load_fifa_event_data(
            events_loc=event_data_loc,
            metadata_loc=event_metadata_loc,
        )
    elif event_data_provider == "wyscout":
        event_data, event_metadata, databallpy_events = load_wyscout_event_data(
            events_loc=event_data_loc,
            match_loc=event_match_loc,
        )
    return event_data, event_metadata, databallpy_events


@logging_wrapper(__file__)
def get_open_game(
    provider: str = "sportec",
    game_id: str | int | None = None,
    verbose: bool = True,
    use_cache: bool = True,
) -> Game:
    """Function to load a game object from an open datasource

    Args:
        provider (str, optional): What provider to get the open data from. Defaults to
            "sportec". Options are ["metrica", "dfl", "sportec", "tracab",
            "statsbomb", "wyscout"]. The games of "statsbomb" and "wyscout" have event
            data and no tracking data, and some of the games of "statsbomb" have
            freeze frames (StatsBomb 360).
        game_id (str | int, optional): The Game id of the open game. All options are in
            ``databallpy.utils.constants.OPEN_GAME_IDS_DFL`` for "dfl", "sportec" and
            "tracab", in ``databallpy.get_statsbomb_open_match_ids()`` for
            "statsbomb" and in ``databallpy.get_wyscout_open_match_ids()`` for
            "wyscout". Not used for "metrica", which has one open game. Defaults to
            None, which loads "J03WMX" for "dfl", "sportec" and "tracab", 3795506
            (the final of Euro 2020) for "statsbomb" and 2058017 (the final of the
            2018 World Cup) for "wyscout".
        verbose (bool, optional): Whether or not to print info about progress
        in the terminal, Defaults to True.
        use_cache (bool, optional): Use cached version of match if available.

    Returns:
        Game: All information about the game

    Note:
        The StatsBomb open data is not covered by the license of databallpy. The terms
        of StatsBomb do not allow commercial use of the data or of analyses based on
        it, and require you to name StatsBomb as the data source and to use their logo
        when you publish or share your work, see https://github.com/hudl/open-data.
        The Wyscout open data is released under the CC BY 4.0 licence. When you publish
        or share work that is based on it, cite Pappalardo et al. (2019), "A public data
        set of spatio-temporal match events in soccer competitions", Scientific Data 6,
        236, https://doi.org/10.1038/s41597-019-0247-7.
    """
    provider_options = ["metrica", "dfl", "sportec", "tracab", "statsbomb", "wyscout"]
    if provider not in provider_options:
        raise ValueError(
            f"Open game provider should be in {provider_options}, not {provider}."
        )

    if game_id is None:
        game_id = {"statsbomb": "3795506", "wyscout": "2058017"}.get(provider, "J03WMX")
    game_id = str(game_id)
    if provider in OPEN_EVENT_GAMES and not game_id.isdecimal():
        name = OPEN_EVENT_GAMES[provider][1]
        raise ValueError(
            f"The game id of a {name} open game should be a number, not '{game_id}'."
            f" See `databallpy.get_{provider}_open_match_ids()` for all options."
        )

    if use_cache:
        game = try_cache(provider, game_id)
        if game is not None:
            return game

    # no cache available or used
    if provider in OPEN_EVENT_GAMES:
        return _load_open_event_game(provider, game_id, verbose=verbose)

    if provider == "metrica":
        cache_path = resolve_cache_dir(os.getenv("DATABALLPY_CACHE_DIR")) / "metrica"
        tracking_data, metadata = load_metrica_open_tracking_data(verbose=verbose)
        event_data, ed_metadata, databallpy_events = load_metrica_open_event_data()

    else:  # ["dfl", "tracab", "sportec"]:
        cache_path = (
            resolve_cache_dir(os.getenv("DATABALLPY_CACHE_DIR")) / "IDSSE" / game_id
        )
        tracking_data, metadata = load_sportec_open_tracking_data(
            game_id=game_id, verbose=verbose, cache_path=cache_path
        )
        event_data, ed_metadata, databallpy_events = load_sportec_open_event_data(
            game_id=game_id, cache_path=cache_path
        )

        os.remove(str(cache_path / "tracking_data_temp.xml"))
        os.remove(str(cache_path / "metadata_temp.xml"))
        os.remove(str(cache_path / "event_data.xml"))
        os.remove(str(cache_path / "metadata.xml"))

    periods_cols = ed_metadata.periods_frames.columns.difference(
        metadata.periods_frames.columns
    ).to_list()
    periods_cols.sort(reverse=True)
    merged_periods = pd.concat(
        (
            metadata.periods_frames,
            ed_metadata.periods_frames[periods_cols],
        ),
        axis=1,
    )

    if len(event_data) > 0:
        team_name_map = {
            ed_metadata.home_team_id: ed_metadata.home_team_name,
            ed_metadata.away_team_id: ed_metadata.away_team_name,
        }
        event_data["team_name"] = event_data["team_id"].map(team_name_map)

    event_data = _add_carries(
        event_data,
        metadata.pitch_dimensions,
        list(databallpy_events.values()),
    )
    if len(event_data) > 0:
        event_data["xt"] = get_xt(event_data, metadata.home_team_id)

    game = Game(
        tracking_data=TrackingData(
            tracking_data, provider=provider, frame_rate=metadata.frame_rate
        ),
        event_data=EventData(event_data, provider=provider),
        pitch_dimensions=metadata.pitch_dimensions,
        periods=merged_periods,
        home_team_id=metadata.home_team_id,
        home_formation=metadata.home_formation,
        home_score=metadata.home_score,
        home_team_name=metadata.home_team_name,
        home_players=metadata.home_players,
        away_team_id=metadata.away_team_id,
        away_formation=metadata.away_formation,
        away_score=metadata.away_score,
        away_team_name=metadata.away_team_name,
        away_players=metadata.away_players,
        country=ed_metadata.country,
        allow_synchronise_tracking_and_event_data=True,
        shot_extras=databallpy_events["shot_events"],
        dribble_extras=databallpy_events["dribble_events"],
        pass_extras=databallpy_events["pass_events"],
        _tracking_timestamp_is_precise=True,
        _event_timestamp_is_precise=True,
        _periods_changed_playing_direction=(metadata.periods_changed_playing_direction),
    )

    game.save_game(str(cache_path), verbose=False, allow_overwrite=True)
    return game


OPEN_EVENT_GAMES = {
    "statsbomb": (download_statsbomb_open_game, "StatsBomb"),
    "wyscout": (download_wyscout_open_game, "Wyscout"),
}
"""The function to download an open game and the name of the cache directory of the
providers with open event data."""


def _load_open_event_game(provider: str, game_id: str, verbose: bool = True) -> Game:
    """Function to download a game of the open event data of StatsBomb or Wyscout and
    cache it.

    Args:
        provider (str): the provider, "statsbomb" or "wyscout"
        game_id (str): the id of the game
        verbose (bool, optional): whether or not to print info about progress

    Returns:
        Game: All information about the game
    """
    download_open_game, cache_name = OPEN_EVENT_GAMES[provider]
    with tempfile.TemporaryDirectory() as directory:
        locations = download_open_game(int(game_id), Path(directory))
        game = get_game(**locations, event_data_provider=provider, verbose=verbose)

    cache_path = resolve_cache_dir(os.getenv("DATABALLPY_CACHE_DIR"))
    game.save_game(
        str(cache_path / cache_name / game_id), verbose=False, allow_overwrite=True
    )
    return game


def _add_carries(
    event_data: pd.DataFrame,
    pitch_dimensions: list[float],
    event_dfs: list[pd.DataFrame],
) -> pd.DataFrame:
    """Helper function to add the SPADL carries to the event data and update the
    event ids of the shot, pass and dribble events dataframes in place."""
    if len(event_data) == 0:
        return event_data
    event_data, event_id_map = add_carries_to_event_data(event_data, pitch_dimensions)
    for df in event_dfs:
        if "event_id" in df.columns:
            df["event_id"] = df["event_id"].map(event_id_map)
    return event_data


def try_cache(provider: str, game_id: str) -> Game | None:
    cache_path = resolve_cache_dir(os.getenv("DATABALLPY_CACHE_DIR"))
    old_cache_path = (Path(__file__).parent.parent.parent / "datasets").resolve()

    sub_path = {
        "metrica": Path("metrica"),
        "statsbomb": Path("StatsBomb") / game_id,
        "wyscout": Path("Wyscout") / game_id,
    }.get(provider, Path("IDSSE") / game_id)
    cache_path = cache_path / sub_path
    old_cache_path = old_cache_path / sub_path

    if not cache_path.is_dir() and old_cache_path.is_dir():
        os.makedirs(cache_path, exist_ok=True)
        for file in old_cache_path.iterdir():
            if file.is_file():
                shutil.copy(file, cache_path)

    if cache_path.is_dir():
        try:
            return get_saved_game(cache_path)
        except FileNotFoundError:
            return None
    return None


@logging_wrapper(__file__)
def merge_metadata_periods(
    tracking_periods: pd.DataFrame, event_periods: pd.DataFrame
) -> pd.DataFrame:
    """Function to merge the periods of the event and tracking metadata

    Args:
        tracking_periods (pd.DataFrame): periods of the tracking metadata
        event_periods (pd.DataFrame): periods of the event metadata

    Returns:
        pd.DataFrame: merged periods
    """
    periods_cols = event_periods.columns.difference(tracking_periods.columns).to_list()
    periods_cols.sort(reverse=True)
    merged_periods = pd.concat(
        (
            tracking_periods,
            event_periods[periods_cols],
        ),
        axis=1,
    )
    return merged_periods


@logging_wrapper(__file__)
def rescale_event_data(
    tracking_pitch_dimensions: list[float, float],
    event_pitch_dimensions: list[float, float],
    event_data: pd.DataFrame,
    databallpy_events: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame] | None]:
    """Function to rescale the event data to the tracking data dimensions if the
    event data is not scaled in the same dimensions of the tracking data. The extra
    information of the events holds no locations and is returned unchanged.

    Args:
        tracking_pitch_dimensions (list): pitch dimensions of the tracking data
        event_pitch_dimensions (list): pitch dimensions of the event data
        event_data (pd.DataFrame): event data
        databallpy_events (dict): the extra information of the shot, pass and
            dribble events

    Returns:
        Tuple[pd.DataFrame, dict]: rescaled event data and databallpy events
    """
    if (
        tracking_pitch_dimensions == event_pitch_dimensions
        or pd.isnull(list(event_pitch_dimensions)).any()
        or pd.isnull(list(tracking_pitch_dimensions)).any()
    ):
        LOGGER.info(
            "Scaling is not needed because pitch dimensions are equal, "
            "or scaling is not possible because pitch dimensions have nan values."
            "(rescale_event_data())"
        )
        return event_data, databallpy_events

    x_correction = tracking_pitch_dimensions[0] / event_pitch_dimensions[0]
    y_correction = tracking_pitch_dimensions[1] / event_pitch_dimensions[1]
    event_data["start_x"] *= x_correction
    event_data["start_y"] *= y_correction
    for col, correction in [("end_x", x_correction), ("end_y", y_correction)]:
        if col in event_data.columns:
            event_data[col] *= correction

    return event_data, databallpy_events


@logging_wrapper(__file__)
def align_player_and_team_ids(
    event_metadata: Metadata, tracking_metadata: Metadata
) -> pd.DataFrame:
    """Function to align the player and team id's of the tracking data with the event
    data.

    Args:
        event_metadata (Metadata): event metadata
        tracking_metadata (Metadata): tracking metadata

    Returns:
        pd.DataFrame: tracking data with aligned player and team id's
    """

    home_eq = (
        tracking_metadata.home_players["id"]
        .isin(event_metadata.home_players["id"])
        .sum()
        > 11
    )
    away_eq = (
        tracking_metadata.away_players["id"]
        .isin(event_metadata.away_players["id"])
        .sum()
        > 11
    )

    if not home_eq or not away_eq:
        if (tracking_metadata.home_players["shirt_num"] == MISSING_INT).all() or (
            event_metadata.home_players["shirt_num"] == MISSING_INT
        ).all():
            tracking_metadata = align_player_ids_name_similarity(
                tracking_metadata, event_metadata
            )
        else:
            tracking_metadata = align_player_ids_jersey(
                tracking_metadata, event_metadata
            )

    # Align team id's
    tracking_metadata.home_team_id = event_metadata.home_team_id
    tracking_metadata.away_team_id = event_metadata.away_team_id
    tracking_metadata.home_team_name = event_metadata.home_team_name
    tracking_metadata.away_team_name = event_metadata.away_team_name

    return tracking_metadata


@logging_wrapper(__file__)
def merge_player_info(
    tracking_metadata: Metadata, event_metadata: Metadata
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Function to merge the player information of the tracking and event metadata

    Args:
        tracking_metadata (Metadata): metadata of the tracking data
        event_metadata (Metadata): metadata of the event data

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: merged home player information
            and merged away player information.
    """
    player_cols = event_metadata.home_players.columns.difference(
        tracking_metadata.home_players.columns
    ).to_list()
    player_cols.append("id")
    home_players = tracking_metadata.home_players.merge(
        event_metadata.home_players[player_cols], on="id"
    )
    away_players = tracking_metadata.away_players.merge(
        event_metadata.away_players[player_cols], on="id"
    )
    away_players["position"] = event_metadata.away_players["position"]
    home_players["position"] = event_metadata.home_players["position"]
    return home_players, away_players


def get_game_from_kloppy(
    tracking_dataset: "TrackingDataset" = None,
    event_dataset: "EventDataset" = None,
    check_game_inputs: bool = True,
) -> Game:
    """
    Function to get all information of a game given kloppy dataset(s)

    Args:
        tracking_dataset (kloppy.domain.TrackingDataset, optional): location of the tracking data.
            Defaults to None.
        event_dataset (kloppy.domain.EventDataset, optional): location of the event data.
            Defaults to None.
        check_game_inputs (bool) : whether to check the Game object inputs for validation of the data for
            a workable DataBallPy Game object. Set to False to skip validation checks. Defaults to True.
    Returns:
        (Game): a game object with all information available of the game.
    """
    LOGGER.info(
        "Trying to load a new game in get_game();\n\tTracking data\n\tEvent data"
    )
    try:
        from kloppy.domain import BallState, EventDataset, Orientation, TrackingDataset
    except ImportError:
        raise ImportError(
            "Seems like you don't have kloppy installed. Please"
            " install it using: pip install kloppy>=3.18.0"
        )

    if tracking_dataset is None and event_dataset is None:
        raise ValueError(
            "Please provide at least one of 'tracking_dataset' or 'event_dataset'"
        )

    if tracking_dataset is not None and not isinstance(
        tracking_dataset, TrackingDataset
    ):
        raise TypeError(
            "'tracking_dataset' should be of type kloppy.domain.TrackingDataset"
        )

    if event_dataset is not None and not isinstance(event_dataset, EventDataset):
        raise TypeError("'event_dataset' should be of type kloppy.domain.EventDataset")

    if tracking_dataset is not None and event_dataset is not None:
        if (
            not tracking_dataset.metadata.pitch_dimensions.pitch_length
            == event_dataset.metadata.pitch_dimensions.pitch_length
        ) or (
            not tracking_dataset.metadata.pitch_dimensions.pitch_width
            == event_dataset.metadata.pitch_dimensions.pitch_width
        ):
            raise ValueError(
                "kloppy.domain.TrackingDataset and kloppy.domain.EventDataset dimensions aren't equal. To fix this apply a custom coordinate system with the same pitch_length and pitch_dimensions to one of your kloppy Datasets."
            )

        if tracking_dataset.metadata.provider != event_dataset.metadata.provider:
            tracking_dataset.metadata.teams[0].name = event_dataset.metadata.teams[
                0
            ].name
            tracking_dataset.metadata.teams[1].name = event_dataset.metadata.teams[
                1
            ].name
            tracking_dataset.metadata.teams[0].team_id = event_dataset.metadata.teams[
                0
            ].team_id
            tracking_dataset.metadata.teams[1].team_id = event_dataset.metadata.teams[
                1
            ].team_id

        if tracking_dataset.metadata.date != event_dataset.metadata.date:
            warnings.warn(
                "Game dates in kloppy TrackingDataset and EventDataset are not equal. Setting both to pd.Timestamp('1975-01-01').",
                UserWarning,
            )
            tracking_dataset.metadata.date = event_dataset.metadata.date = pd.Timestamp(
                "1975-01-01", tz="UTC"
            )

    uses_tracking_data = False
    uses_event_data = False

    periods = periods_from_kloppy(event_dataset, tracking_dataset)

    if tracking_dataset is not None:
        tracking_dataset = tracking_dataset.transform(
            to_coordinate_system="secondspectrum",
            to_orientation=Orientation.STATIC_HOME_AWAY,
        )
        if (
            all([x.ball_state == BallState.ALIVE for x in tracking_dataset])
            and check_game_inputs
        ):
            warnings.warn(
                "All frames in 'tracking_dataset' are 'ALIVE', databallpy expects 'DEAD' frames as well (e.g. for more accurate event synchronization). Set `only_alive=False` in your kloppy `.load_tracking()` call to include 'DEAD' frames.",
                UserWarning,
            )

        tracking_data: TrackingData = convert_kloppy_tracking_dataset(
            tracking_dataset, periods
        )

        TrackingDataSchema.validate(tracking_data)
        uses_tracking_data = True
    else:
        tracking_data = TrackingData()

    if event_dataset is not None:
        event_dataset = event_dataset.transform(
            to_coordinate_system="secondspectrum",
            to_orientation=Orientation.STATIC_HOME_AWAY,
        )

        event_data: EventData = convert_kloppy_event_dataset(event_dataset, periods)
        EventDataSchema.validate(event_data)
        uses_event_data = True
    else:
        event_data = EventData()

    pitch_dimensions = (
        float(tracking_dataset.metadata.pitch_dimensions.pitch_length)
        if uses_tracking_data
        else float(event_dataset.metadata.pitch_dimensions.pitch_length),
        float(tracking_dataset.metadata.pitch_dimensions.pitch_width)
        if uses_tracking_data
        else float(event_dataset.metadata.pitch_dimensions.pitch_width),
    )

    if uses_event_data:
        event_data = EventData(
            _add_carries(event_data, pitch_dimensions, []),
            provider=event_data.provider,
        )
    databallpy_events = get_databallpy_events(event_data)
    extras = {}
    for event_type in EVENT_TYPES:
        event_df = (
            event_data[databallpy_events == event_type].rename(
                columns={"is_successful": "outcome"}
            )
            if uses_event_data
            else None
        )
        extras[f"{event_type}_extras"] = get_event_extras_from_dataframe(
            event_df, event_type
        )
    home_players, away_players = players_from_kloppy(
        event_dataset if uses_event_data else tracking_dataset
    )

    home_team = (
        tracking_dataset.metadata.teams[0]
        if uses_tracking_data
        else event_dataset.metadata.teams[0]
    )
    away_team = (
        tracking_dataset.metadata.teams[1]
        if uses_tracking_data
        else event_dataset.metadata.teams[1]
    )

    home_score = (
        (
            MISSING_INT
            if event_dataset.metadata.score is None
            or event_dataset.metadata.score.home is None
            else int(event_dataset.metadata.score.home)
        )
        if uses_event_data
        else MISSING_INT
    )
    away_score = (
        (
            MISSING_INT
            if event_dataset.metadata.score is None
            or event_dataset.metadata.score.away is None
            else int(event_dataset.metadata.score.away)
        )
        if uses_event_data
        else MISSING_INT
    )

    if uses_event_data:
        event_data["xt"] = get_xt(event_data, home_team.team_id)

    return Game(
        tracking_data=tracking_data,
        event_data=event_data,
        pitch_dimensions=pitch_dimensions,
        periods=periods,
        home_team_id=home_team.team_id,
        home_team_name=str(home_team.name),
        home_players=home_players,
        home_score=home_score,
        home_formation=None,
        away_team_id=away_team.team_id,
        away_team_name=str(away_team.name),
        away_players=away_players,
        away_formation=None,
        away_score=away_score,
        country=None,
        **extras,
        allow_synchronise_tracking_and_event_data=True
        if uses_tracking_data and uses_event_data
        else False,
        _check_inputs_=check_game_inputs,
    )


def _decode_json_column(series: pd.Series) -> pd.Series:
    """Function to decode a column that was JSON-encoded by Game.save_game. Missing
    values are returned as None on both pandas 2 and 3; pandas 3 reads the encoded
    column as a ``str`` column with NaN for missing values.

    Args:
        series (pd.Series): The JSON-encoded column

    Returns:
        pd.Series: The decoded column with dtype object
    """
    decoded = series.astype(object).map(json.loads, na_action="ignore")
    return decoded.where(series.notna(), None)
