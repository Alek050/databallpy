import json
import os
import warnings

import numpy as np
import pandas as pd

from databallpy.data_parsers.event_data_parsers.utils import (
    _add_card_results,
    _add_spadl_columns,
)
from databallpy.data_parsers.metadata import Metadata
from databallpy.utils.constants import MISSING_INT, PERIOD_START_MINUTES
from databallpy.utils.event_extras import create_all_event_extras
from databallpy.utils.logging import create_logger
from databallpy.utils.utils import get_databallpy_events
from databallpy.utils.warnings import DataBallPyWarning

LOGGER = create_logger(__name__)

# Wyscout does not always give shirt numbers (the open data of Pappalardo et al. has
# none). Players then get made-up numbers, counting down from this number, so they are
# easy to recognise as not real.
MADE_UP_SHIRT_NUMBER_START = 59

# the distance in meters from the goal line at which goal kicks start, Wyscout puts
# them in the corner of the six yard box or on the goal line
GOAL_KICK_DISTANCE = 5.0

# The Wyscout grid (0 to 100 in both directions) is not proportional to a real pitch:
# the pitch markings are at fixed positions on the grid, for instance the goal is 12%
# of the width. Locations are therefore mapped to meters zone by zone between the
# markings, as kloppy does. These are the markings of one half (goal line, six yard
# box, penalty spot, penalty area, penalty arc, centre circle and halfway line in x;
# side line, penalty area, six yard box, goal post and centre in y) in Wyscout units.
WYSCOUT_X_MARKINGS = (0.0, 6.0, 10.0, 16.0, 17.74, 41.16, 50.0)
WYSCOUT_Y_MARKINGS = (0.0, 19.0, 37.0, 44.0, 50.0)

# the largest difference in Wyscout units (percentage of the pitch) between the end
# of a touch and the start of the next event for which the touch is a pass
MAX_TOUCH_PASS_DIFFERENCE = 3.0

PERIODS = {"1H": 1, "2H": 2, "E1": 3, "E2": 4, "P": 5}

POSITIONS = {"GK": "goalkeeper", "DF": "defender", "MD": "midfielder", "FW": "forward"}

SPADL_PASS_TYPES = [
    "pass",
    "cross",
    "throw_in",
    "freekick_crossed",
    "freekick_short",
    "corner_crossed",
    "corner_short",
    "goalkick",
]
SPADL_SHOT_TYPES = ["shot", "shot_freekick", "shot_penalty"]

SET_PIECES = {
    "corner_crossed": "corner_kick",
    "corner_short": "corner_kick",
    "freekick_crossed": "free_kick",
    "freekick_short": "free_kick",
    "shot_freekick": "free_kick",
    "goalkick": "goal_kick",
    "throw_in": "throw_in",
    "shot_penalty": "penalty",
}

BODY_PARTS = {
    "foot_left": "left_foot",
    "foot_right": "right_foot",
    "foot": "foot",
    "head": "head",
    "head/other": "head",
    "other": "other",
}

# Wyscout v2 tags
GOAL = 101
OWN_GOAL = 102
LEFT_FOOT = 401
RIGHT_FOOT = 402
HEAD_BODY = 403
TAKE_ON_TAGS = {503, 504}
HIGH = 801
THROUGH = 901
FAIRPLAY = 1001
SHOT_ON_TARGET_TAGS = set(range(1201, 1210))
SHOT_OFF_TARGET_TAGS = set(range(1210, 1217))
SHOT_POST_TAGS = set(range(1217, 1224))
MISSED_BALL = 1302
INTERCEPTION = 1401
SLIDING_TACKLE = 1601
RED_CARD = 1701
YELLOW_CARD = 1702
SECOND_YELLOW_CARD = 1703
ACCURATE = 1801
NOT_ACCURATE = 1802
BLOCKED = 2101

# the y location (in Wyscout units) of the shot end location per Wyscout v2 tag
SHOT_END_Y_V2 = {
    **dict.fromkeys([1201, 1203, 1207, 1214, 1221], 50.0),  # center (and over)
    **dict.fromkeys([1202, 1206, 1209], 55.0),  # goal right
    **dict.fromkeys([1204, 1205, 1208], 45.0),  # goal left
    **dict.fromkeys([1210, 1213, 1216], 60.0),  # out right
    **dict.fromkeys([1211, 1212, 1215], 40.0),  # out left
    **dict.fromkeys([1218, 1219, 1222], 56.0),  # post left
    **dict.fromkeys([1217, 1220, 1223], 44.0),  # post right
}

# the y location (in Wyscout units) of the shot end location per Wyscout v3 goal zone
SHOT_END_Y_V3 = {
    **dict.fromkeys(["glb", "gl", "gtl"], 45.0),
    **dict.fromkeys(["gb", "gc", "gt", "pt", "ot"], 50.0),
    **dict.fromkeys(["gbr", "gr", "gtr"], 55.0),
    **dict.fromkeys(["plb", "pl", "ptl"], 44.0),
    **dict.fromkeys(["pbr", "pr", "ptr"], 56.0),
    **dict.fromkeys(["olb", "ol", "otl"], 40.0),
    **dict.fromkeys(["obr", "or", "otr"], 60.0),
}


def load_wyscout_event_data(
    events_loc: str,
    match_loc: str | None = None,
    pitch_dimensions: tuple = (105.0, 68.0),
) -> tuple[pd.DataFrame, Metadata, dict]:
    """This function loads the event data and metadata of a Wyscout game, of version 2
    (like the open data of Pappalardo et al., 2019) or version 3 of the Wyscout API.
    The version is recognised from the events. The x and y coordinates are converted
    to meters, with (0, 0) being the center, and the home team is represented as
    playing from left to right for the full game. The Wyscout grid is not
    proportional to a real pitch (the goal, for instance, is 12% of the width), so
    the coordinates are mapped zone by zone between the pitch markings, as kloppy
    does.

    The events are mapped to SPADL like socceraction does for version 2 (Decroos et
    al., 2019). For example, duels are only actions when they are a take on or a
    sliding tackle, and interceptions with a pass get an extra interception row
    before the pass.

    Wyscout does not always give shirt numbers, the open data has none. Players
    without a shirt number get made-up numbers, counting down from 59 (59, 58, ...),
    with a warning.

    Args:
        events_loc (str): location of the .json file with the events, the teams and
            the players of the game, as given by the Wyscout API.
        match_loc (str, optional): location of the .json file with the match
            information (date, teams, score and lineups). Only needed when the events
            file has no ``match`` key, like the open data. Defaults to None.
        pitch_dimensions (tuple, optional): the length and width of the pitch in
            meters. Defaults to (105.0, 68.0).

    Returns:
        Tuple[pd.DataFrame, Metadata, dict]: the event data of the game, the metadata,
        and the extra information of the shot, pass and dribble events.
    """
    LOGGER.info(f"Loading Wyscout event data: events_loc: {events_loc}")
    _check_input_values(events_loc, "events_loc")
    if match_loc is not None:
        _check_input_values(match_loc, "match_loc")
    if not isinstance(pitch_dimensions, (tuple, list)) or len(pitch_dimensions) != 2:
        raise ValueError(
            f"Invalid pitch_dimensions: {pitch_dimensions}. Must be a tuple of length 2."
        )
    pitch_dimensions = tuple(float(x) for x in pitch_dimensions)

    with open(events_loc, "r", encoding="utf-8") as f:
        events_json = json.load(f)
    if match_loc is not None:
        with open(match_loc, "r", encoding="utf-8") as f:
            match_json = json.load(f)
        if isinstance(match_json, list):
            match_json = match_json[0]
    else:
        match_json = events_json.get("match")
    if not isinstance(match_json, dict) or "teamsData" not in match_json:
        raise ValueError(
            "The match information (with the teamsData) is missing, please provide "
            "the match file of the game with match_loc."
        )

    events = events_json.get("events", [])
    version = _get_version(events)
    metadata = _load_metadata(events_json, match_json, pitch_dimensions)
    if version == 2:
        rows, cards = _get_v2_rows(events, pitch_dimensions)
    else:
        rows, cards = _get_v3_rows(events, pitch_dimensions)
    event_data, extras = _get_event_data(rows, cards, metadata, pitch_dimensions)
    LOGGER.info("Successfully loaded Wyscout event data and metadata.")
    return event_data, metadata, extras


def _check_input_values(loc: str, str_type: str) -> None:
    """Function to check the location of an input file.

    Args:
        loc (str): location of the file
        str_type (str): name of the argument, used in the error messages
    """
    if not isinstance(loc, str):
        raise TypeError(f"{str_type} should be a string, not a {type(loc)}")
    if not loc.endswith(".json"):
        raise ValueError(
            f"{str_type} should be of .json format, not {loc.split('.')[-1]}"
        )
    if not os.path.exists(loc):
        raise FileNotFoundError(f"File {loc} does not exist.")


def _get_version(events: list[dict]) -> int:
    """Function to get the version of the Wyscout events.

    Args:
        events (list[dict]): the Wyscout events

    Raises:
        ValueError: if there are no events or the version is not recognised

    Returns:
        int: 2 or 3
    """
    if len(events) == 0:
        raise ValueError("The Wyscout events file has no events.")
    if "eventId" in events[0]:
        return 2
    if isinstance(events[0].get("type"), dict) and "primary" in events[0]["type"]:
        return 3
    raise ValueError(
        "The version of the Wyscout events is not recognised, only version 2 and 3 "
        "are supported."
    )


def _load_metadata(
    events_json: dict, match_json: dict, pitch_dimensions: tuple
) -> Metadata:
    """Function to load the metadata of a Wyscout game.

    Args:
        events_json (dict): the content of the events file
        match_json (dict): the match information
        pitch_dimensions (tuple): the length and width of the pitch in meters

    Returns:
        Metadata: the metadata of the game
    """
    teams_data = {
        int(team_id): data for team_id, data in match_json["teamsData"].items()
    }
    sides = {data["side"]: team_id for team_id, data in teams_data.items()}
    home_team_id, away_team_id = sides["home"], sides["away"]

    teams = events_json.get("teams", {})
    label_names = match_json.get("label", "").rsplit(", ", 1)[0].split(" - ")
    team_names = {}
    for team_id, label_name in zip([home_team_id, away_team_id], label_names + ["", ""]):
        team = teams.get(str(team_id), {}).get("team", {})
        team_names[team_id] = _fix_text(
            team.get("name") or label_name or f"Team {team_id}"
        )

    players = {}
    made_up_numbers = []
    for team_id in [home_team_id, away_team_id]:
        players[team_id], has_made_up_numbers = _get_players(
            events_json.get("players", {}).get(str(team_id), []),
            teams_data[team_id].get("formation") or {},
        )
        if has_made_up_numbers:
            made_up_numbers.append(team_names[team_id])
    if len(made_up_numbers) > 0:
        message = (
            "Wyscout does not give the shirt numbers of the players of "
            f"{' and '.join(made_up_numbers)}, they got made-up shirt numbers, "
            f"counting down from {MADE_UP_SHIRT_NUMBER_START}."
        )
        LOGGER.warning(message)
        warnings.warn(message=message, category=DataBallPyWarning)

    formations = events_json.get("formations", {})
    area = teams.get(str(home_team_id), {}).get("team", {}).get("area") or {}

    return Metadata(
        game_id=match_json.get("wyId", MISSING_INT),
        pitch_dimensions=list(pitch_dimensions),
        periods_frames=_get_periods_frames(match_json),
        frame_rate=MISSING_INT,
        home_team_id=home_team_id,
        home_team_name=team_names[home_team_id],
        home_players=players[home_team_id],
        home_score=_get_score(teams_data[home_team_id], match_json),
        home_formation=_get_formation(formations.get(str(home_team_id))),
        away_team_id=away_team_id,
        away_team_name=team_names[away_team_id],
        away_players=players[away_team_id],
        away_score=_get_score(teams_data[away_team_id], match_json),
        away_formation=_get_formation(formations.get(str(away_team_id))),
        country=_fix_text(area.get("name", "")),
    )


def _get_score(team_data: dict, match_json: dict) -> int:
    """Function to get the score of a team, after extra time if it is played. The
    goals in the penalty shootout are not counted.

    Args:
        team_data (dict): the teamsData of the team in the match information
        match_json (dict): the match information

    Returns:
        int: the score of the team
    """
    if match_json.get("duration") in ["ExtraTime", "Penalties"]:
        return team_data.get("scoreET", team_data.get("score", MISSING_INT))
    return team_data.get("score", MISSING_INT)


def _fix_text(text: str) -> str:
    """Function to decode the unicode escapes that are left in some names of the open
    data (e.g. 'Kylian Mbapp\\u00e9').

    Args:
        text (str): the text

    Returns:
        str: the text with the unicode escapes decoded
    """
    if "\\u" not in text:
        return text
    try:
        return text.encode("latin-1", "backslashreplace").decode("unicode_escape")
    except UnicodeDecodeError:
        return text


def _get_players(players_json: list, formation: dict) -> tuple[pd.DataFrame, bool]:
    """Function to get the players of a team. The starters come first, then the
    substitutes and then the other players in the events file.

    Args:
        players_json (list): the players of the team in the events file
        formation (dict): the formation of the team in the match information, with
            the lineup and the bench

    Returns:
        tuple[pd.DataFrame, bool]: the players, and whether they got made-up shirt
            numbers.
    """
    # some files of the open data have null entries in the players list
    info = {
        player["player"]["wyId"]: player["player"]
        for player in players_json
        if isinstance(player, dict) and isinstance(player.get("player"), dict)
    }
    lineup = [player["playerId"] for player in formation.get("lineup") or []]
    bench = [player["playerId"] for player in formation.get("bench") or []]
    shirt_numbers = {
        player["playerId"]: player.get("shirtNumber")
        for player in (formation.get("lineup") or []) + (formation.get("bench") or [])
    }
    player_ids = list(dict.fromkeys(lineup + bench + list(info.keys())))

    numbers = [shirt_numbers.get(player_id) for player_id in player_ids]
    has_made_up_numbers = not (
        all(isinstance(number, int) and 0 <= number <= 100 for number in numbers)
        and len(set(numbers)) == len(numbers)
    )
    if has_made_up_numbers:
        numbers = [MADE_UP_SHIRT_NUMBER_START - i for i in range(len(player_ids))]

    names = []
    for player_id in player_ids:
        player = info.get(player_id, {})
        name = " ".join(
            part
            for part in [player.get("firstName", ""), player.get("lastName", "")]
            if part
        )
        name = " ".join(
            _fix_text(name or player.get("shortName", "") or str(player_id)).split()
        )
        if name in names:
            name = f"{name} ({player_id})"
        names.append(name)

    return (
        pd.DataFrame(
            {
                "id": player_ids,
                "full_name": names,
                "formation_place": [MISSING_INT] * len(player_ids),
                "position": [
                    POSITIONS.get(
                        (info.get(player_id, {}).get("role") or {}).get("code2"),
                        "unspecified",
                    )
                    for player_id in player_ids
                ],
                "starter": [player_id in lineup for player_id in player_ids],
                "shirt_num": numbers,
            }
        ),
        has_made_up_numbers,
    )


def _get_formation(formations: dict | None) -> str:
    """Function to get the formation at the start of the game from the formations of
    a team in the Wyscout v3 events file, e.g. "3-4-2-1" becomes "3421".

    Args:
        formations (dict | None): the formations of the team per period

    Returns:
        str: the formation, an empty string if it is unknown
    """
    try:
        first = next(iter(formations["1H"].values()))
        return next(iter(first.keys())).replace("-", "")
    except (KeyError, TypeError, StopIteration, AttributeError):
        return ""


def _get_periods_frames(match_json: dict) -> pd.DataFrame:
    """Function to get the start and end of the periods. The start of the second half
    is assumed to be 60 minutes after the kick-off, the start of extra time and of
    the penalty shootout is unknown. The end of a period is updated with the time of
    its last event in _get_event_data().

    Args:
        match_json (dict): the match information

    Returns:
        pd.DataFrame: the start and end datetime of every period
    """
    # in nanoseconds, like the event datetimes (pandas 3 parses it in seconds)
    kick_off = pd.to_datetime(match_json["dateutc"], utc=True).as_unit("ns")
    starts = [kick_off, kick_off + pd.to_timedelta(60, unit="minutes")]
    return pd.DataFrame(
        {
            "period_id": [1, 2, 3, 4, 5],
            "start_datetime_ed": starts + [pd.NaT] * 3,
            "end_datetime_ed": [
                kick_off + pd.to_timedelta(45, unit="minutes"),
                kick_off + pd.to_timedelta(105, unit="minutes"),
            ]
            + [pd.NaT] * 3,
        }
    )


def _new_row(
    event_id, period_id, period_seconds, team_id, player_id, original_event, start
) -> dict:
    """Function to create a row of the event data, with the locations in Wyscout
    units (percentages of the pitch), seen from the team of the event."""
    return {
        "original_event_id": event_id,
        "period_id": period_id,
        "period_seconds": period_seconds,
        "team_id": team_id,
        "player_id": player_id if player_id not in (0, None) else MISSING_INT,
        "original_event": original_event,
        "original_outcome": None,
        "start": start,
        "end": None,
        "action_type": None,
        "action_result": None,
        "action_bodypart": None,
        "extras_type": None,
        "extras": {},
    }


def _interception_row(row: dict) -> dict:
    """Function to create the interception row before a row of an event that is also
    an interception, like socceraction does."""
    return {
        **row,
        "original_event": "interception",
        "original_outcome": None,
        "end": row["start"],
        "action_type": "interception",
        "action_result": "success",
        "action_bodypart": "foot",
        "extras_type": None,
        "extras": {},
    }


def _get_v2_end_location(position: dict) -> tuple[float, float] | None:
    """Function to get the end location of a Wyscout v2 event. The locations (0, 0)
    and (100, 100) are used by Wyscout when the end location is unknown."""
    location = (float(position["x"]), float(position["y"]))
    return None if location in [(0.0, 0.0), (100.0, 100.0)] else location


def _get_v2_duel_passes(events: list[dict]) -> dict[int, tuple[float, float]]:
    """Function to find the duels that end with the ball out of the field. Like
    socceraction, the duel of the team that is not the team of the ball out event
    becomes a failed pass to the location where the ball goes out.

    Args:
        events (list[dict]): the Wyscout v2 events

    Returns:
        dict[int, tuple[float, float]]: the end location of the pass, seen from the
            team of the duel, by index of the duel
    """
    duel_passes = {}
    for i in range(len(events) - 2):
        duel, other_duel, out = events[i : i + 3]
        if (
            duel["eventId"] == 1
            and other_duel["eventId"] == 1
            and out["subEventId"] == 50
            and duel["matchPeriod"] == out["matchPeriod"]
        ):
            for j, event in [(i, duel), (i + 1, other_duel)]:
                if event["teamId"] != out["teamId"]:
                    # the location of the ball out event is seen from the other team
                    location = out["positions"][0]
                    duel_passes[j] = (100.0 - location["x"], 100.0 - location["y"])
    return duel_passes


def _get_v2_rows(events: list[dict], pitch_dimensions: tuple) -> tuple[list, dict]:
    """Function to get the rows of the event data of Wyscout v2 events, with the
    SPADL action of every event like socceraction maps it.

    Args:
        events (list[dict]): the Wyscout v2 events
        pitch_dimensions (tuple): the length and width of the pitch in meters

    Returns:
        tuple[list, dict]: the rows, and the card result by row index of the cards
            that are not given with a foul.
    """
    tags = [{tag["id"] for tag in event["tags"]} for event in events]
    duel_passes = _get_v2_duel_passes(events)
    goal_kick_x = _meters_to_wyscout_x(GOAL_KICK_DISTANCE, pitch_dimensions[0])

    rows, cards = [], {}
    for i, event in enumerate(events):
        tag = tags[i]
        next_event = events[i + 1] if i + 1 < len(events) else None
        positions = event["positions"]
        start = (
            (float(positions[0]["x"]), float(positions[0]["y"]))
            if len(positions) > 0
            else None
        )
        end = _get_v2_end_location(positions[1]) if len(positions) > 1 else start
        event_type, sub_type = event["eventId"], event["subEventId"]

        row = _new_row(
            event["id"],
            PERIODS.get(event["matchPeriod"], MISSING_INT),
            float(event["eventSec"]),
            event["teamId"],
            event["playerId"],
            (event.get("subEventName") or event["eventName"]).lower(),
            start,
        )
        row["end"] = end
        row["original_outcome"] = (
            "goal"
            if GOAL in tag
            else "accurate"
            if ACCURATE in tag
            else "not accurate"
            if NOT_ACCURATE in tag
            else None
        )
        if INTERCEPTION in tag and (event_type == 8 or sub_type in [70, 71]):
            rows.append(_interception_row(row))

        is_offside = next_event is not None and next_event["eventId"] == 6
        if i in duel_passes:
            # a duel that ends with the ball out of the field
            event_type, sub_type = 8, 82 if sub_type == 10 else 85
            tag = (tag - {ACCURATE}) | {NOT_ACCURATE}
            row["end"] = duel_passes[i]

        action_type = _get_v2_action_type(event_type, sub_type, tag)
        if (
            sub_type == 72
            and action_type in [None, "bad_touch"]
            and OWN_GOAL not in tag
            and _is_touch_pass(event, next_event, tag, end)
        ):
            # touches that end where the next player, a teammate or an opponent,
            # gets the ball are passes
            action_type = "pass"
            same_team = next_event["teamId"] == event["teamId"]
            tag = (tag - {ACCURATE, NOT_ACCURATE}) | {
                ACCURATE if same_team else NOT_ACCURATE
            }
        if sub_type == 25:
            # simulations are failed take ons, unless they follow a failed take on
            previous = events[i - 1] if i > 0 else None
            if (
                previous is not None
                and previous["eventId"] == 1
                and tags[i - 1] & TAKE_ON_TAGS
                and NOT_ACCURATE in tags[i - 1]
            ):
                action_type = None
            else:
                action_type = "take_on"
                tag = (tag - {ACCURATE}) | {NOT_ACCURATE}
        if sub_type == 22:
            # late card fouls give the card of an earlier foul
            card = _get_v2_card(tag)
            if card is not None:
                cards[len(rows)] = card

        if action_type is not None:
            row["action_type"] = action_type
            row["action_result"] = _get_v2_result(
                action_type, event_type, sub_type, tag, is_offside
            )
            row["action_bodypart"] = _get_v2_bodypart(event_type, sub_type, tag)
            _fix_v2_locations(row, positions, tag, goal_kick_x)
            _add_extras(row, tag, event_type, sub_type, version=2)
        rows.append(row)

    _set_goal_kick_results(rows)
    return rows, cards


def _is_touch_pass(
    event: dict, next_event: dict | None, tag: set, end: tuple | None
) -> bool:
    """Function to check if a Wyscout v2 touch is a pass, like socceraction: the touch
    is not an interception or a missed ball, and it ends close to the start of the
    next event of another player.

    Args:
        event (dict): the Wyscout v2 touch event
        next_event (dict | None): the next Wyscout v2 event
        tag (set): the Wyscout tags of the touch
        end (tuple | None): the end location of the touch

    Returns:
        bool: whether the touch is a pass
    """
    if (
        INTERCEPTION in tag
        or MISSED_BALL in tag
        or next_event is None
        or end is None
        or next_event["playerId"] == event["playerId"]
        or len(next_event["positions"]) == 0
    ):
        return False
    next_x, next_y = next_event["positions"][0]["x"], next_event["positions"][0]["y"]
    if next_event["teamId"] != event["teamId"]:
        # the locations are seen from the team of the event
        next_x, next_y = 100 - next_x, 100 - next_y
    return (
        abs(end[0] - next_x) < MAX_TOUCH_PASS_DIFFERENCE
        and abs(end[1] - next_y) < MAX_TOUCH_PASS_DIFFERENCE
    )


def _get_v2_action_type(event_type: int, sub_type, tag: set) -> str | None:
    """Function to get the SPADL action type of a Wyscout v2 event, like socceraction.

    Args:
        event_type (int): the Wyscout event id
        sub_type (int | str): the Wyscout sub event id
        tag (set): the Wyscout tags of the event

    Returns:
        str | None: the SPADL action type, None if the event is not an action
    """
    if FAIRPLAY in tag:
        return None
    if OWN_GOAL in tag:
        return "bad_touch"
    if event_type == 8:
        return "cross" if sub_type == 80 else "pass"
    set_pieces = {
        36: "throw_in",
        30: "corner_crossed" if HIGH in tag else "corner_short",
        32: "freekick_crossed",
        31: "freekick_short",
        34: "goalkick",
    }
    if sub_type in set_pieces:
        return set_pieces[sub_type]
    if event_type == 2 and sub_type not in [22, 23, 24, 26]:
        return "foul"
    if event_type == 10:
        return "shot"
    if sub_type == 35:
        return "shot_penalty"
    if sub_type == 33:
        return "shot_freekick"
    if event_type == 9:
        # the save of a shot that is a goal is no action
        return None if GOAL in tag else "keeper_save"
    if sub_type == 71:
        return "clearance"
    if sub_type == 72 and NOT_ACCURATE in tag:
        return "bad_touch"
    if sub_type == 70:
        return "dribble"
    if event_type == 1 and sub_type == 11 and tag & TAKE_ON_TAGS:
        return "take_on"
    if SLIDING_TACKLE in tag:
        return "tackle"
    if INTERCEPTION in tag and event_type in [1, 7]:
        return "interception"
    return None


def _get_v2_card(tag: set) -> str | None:
    """Function to get the SPADL card result from the Wyscout v2 tags."""
    if RED_CARD in tag or SECOND_YELLOW_CARD in tag:
        return "red_card"
    if YELLOW_CARD in tag:
        return "yellow_card"
    return None


def _get_v2_result(
    action_type: str, event_type: int, sub_type, tag: set, is_offside: bool
) -> str | None:
    """Function to get the SPADL result of a Wyscout v2 action, like socceraction.
    Goal kicks get their result in _set_goal_kick_results().

    Args:
        action_type (str): the SPADL action type
        event_type (int): the Wyscout event id
        sub_type (int | str): the Wyscout sub event id
        tag (set): the Wyscout tags of the event
        is_offside (bool): whether the next event is an offside

    Returns:
        str | None: the SPADL result
    """
    if action_type == "goalkick":
        return None
    if is_offside and action_type in SPADL_PASS_TYPES:
        return "offside"
    if action_type == "foul":
        return _get_v2_card(tag) or "fail"
    if OWN_GOAL in tag:
        return "owngoal"
    if GOAL in tag:
        return "success"
    if action_type in SPADL_SHOT_TYPES:
        return "fail"
    if ACCURATE in tag:
        return "success"
    if NOT_ACCURATE in tag:
        return "fail"
    return "success"


def _get_v2_bodypart(event_type: int, sub_type, tag: set) -> str:
    """Function to get the SPADL body part of a Wyscout v2 action, like socceraction."""
    if sub_type in [81, 36, 21, 90, 91]:
        return "other"
    if sub_type == 82:
        return "head"
    if event_type == 10 and HEAD_BODY in tag:
        return "head/other"
    if LEFT_FOOT in tag:
        return "foot_left"
    if RIGHT_FOOT in tag:
        return "foot_right"
    return "foot"


def _fix_v2_locations(row: dict, positions: list, tag: set, goal_kick_x: float) -> None:
    """Function to fix the locations of Wyscout v2 actions, like socceraction:

    - shots end at the goal zone of the tags, blocked shots and passes at their start
    - fouls end at their start
    - goal kicks start in front of the center of the goal
    - keeper saves start and end at their second position, the location of the
      shot seen from the keeper
    - own goals end in the own goal

    Args:
        row (dict): the row of the action, updated in place
        positions (list): the Wyscout positions of the event
        tag (set): the Wyscout tags of the event
        goal_kick_x (float): the x location of goal kicks in Wyscout units
    """
    action_type = row["action_type"]
    if action_type in SPADL_SHOT_TYPES:
        zone = next((t for t in tag if t in SHOT_END_Y_V2), None)
        row["end"] = (100.0, SHOT_END_Y_V2[zone]) if zone is not None else None
    if BLOCKED in tag and (
        action_type in SPADL_SHOT_TYPES or action_type in SPADL_PASS_TYPES
    ):
        row["end"] = row["start"]
    if action_type in ["foul", "take_on", "tackle"]:
        row["end"] = row["start"]
    if action_type == "goalkick":
        row["start"] = (goal_kick_x, 50.0)
    if action_type == "keeper_save" and len(positions) > 1:
        location = (float(positions[1]["x"]), float(positions[1]["y"]))
        row["start"] = row["end"] = location
    if row["action_result"] == "owngoal":
        row["end"] = (0.0, 50.0)


def _set_goal_kick_results(rows: list[dict]) -> None:
    """Function to set the result of goal kicks without a result: success when the
    next action is of the same team, like socceraction.

    Args:
        rows (list[dict]): the rows of the event data, updated in place
    """
    for i, row in enumerate(rows):
        if row["action_type"] != "goalkick" or row["action_result"] is not None:
            continue
        next_action = next(
            (other for other in rows[i + 1 :] if other["action_type"] is not None),
            None,
        )
        is_success = next_action is not None and next_action["team_id"] == row["team_id"]
        row["action_result"] = "success" if is_success else "fail"
        if row["extras_type"] == "pass":
            row["extras"]["outcome"] = is_success
            row["extras"]["outcome_str"] = "successful" if is_success else "unsuccessful"


def _get_v3_location(location: dict | None) -> tuple[float, float] | None:
    """Function to get a location of a Wyscout v3 event."""
    if not location or location.get("x") is None:
        return None
    return (float(location["x"]), float(location["y"]))


def _get_v3_seconds(event: dict, period_id: int) -> float:
    """Function to get the seconds since the start of the period of a Wyscout v3
    event. The match timestamp continues over the periods (the second half starts
    at 45:00)."""
    timestamp = event.get("matchTimestamp")
    if timestamp:
        hours, minutes, seconds = timestamp.split(":")
        total = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    else:
        total = event["minute"] * 60 + event["second"]
    return total - PERIOD_START_MINUTES.get(period_id, 0) * 60


def _get_v3_rows(events: list[dict], pitch_dimensions: tuple) -> tuple[list, dict]:
    """Function to get the rows of the event data of Wyscout v3 events, with the
    SPADL action of every event. The mapping follows the mapping of version 2.

    Args:
        events (list[dict]): the Wyscout v3 events
        pitch_dimensions (tuple): the length and width of the pitch in meters

    Returns:
        tuple[list, dict]: the rows, and the card result by row index of the cards
            that are not given with a foul.
    """
    goal_kick_x = _meters_to_wyscout_x(GOAL_KICK_DISTANCE, pitch_dimensions[0])
    rows, cards = [], {}
    for i, event in enumerate(events):
        primary = event["type"]["primary"]
        secondary = set(event["type"].get("secondary") or [])
        next_event = events[i + 1] if i + 1 < len(events) else None
        period_id = PERIODS.get(event["matchPeriod"], MISSING_INT)
        pass_info = event.get("pass") or {}
        shot_info = event.get("shot") or {}

        row = _new_row(
            event["id"],
            period_id,
            _get_v3_seconds(event, period_id),
            (event.get("team") or {}).get("id", MISSING_INT),
            (event.get("player") or {}).get("id", MISSING_INT),
            primary,
            _get_v3_location(event.get("location")),
        )
        is_offside = (
            next_event is not None and next_event["type"]["primary"] == "offside"
        )

        if primary == "interception" and "pass" in secondary and pass_info:
            # an interception with a pass: first the interception, then the pass
            rows.append(_interception_row(row))
            primary = "pass"
            row["original_event"] = "pass"

        action_type, action_result, bodypart = _get_v3_action(
            primary, secondary, event, is_offside
        )
        if primary == "infraction" and action_type is None:
            card = (
                "red_card"
                if "red_card" in secondary
                else "yellow_card"
                if "yellow_card" in secondary
                else None
            )
            if card is not None:
                cards[len(rows)] = card

        if pass_info:
            row["original_outcome"] = (
                "accurate" if pass_info.get("accurate") else "not accurate"
            )
        if shot_info:
            row["original_outcome"] = "goal" if shot_info.get("isGoal") else "no goal"

        if action_type is not None:
            row["action_type"] = action_type
            row["action_result"] = action_result
            row["action_bodypart"] = bodypart
            _fix_v3_locations(row, event, goal_kick_x)
            _add_extras(row, secondary, event, None, version=3)
        rows.append(row)

    _set_goal_kick_results(rows)
    return rows, cards


def _get_v3_action(
    primary: str, secondary: set, event: dict, is_offside: bool
) -> tuple[str | None, str | None, str | None]:
    """Function to get the SPADL action of a Wyscout v3 event.

    Args:
        primary (str): the primary type of the event
        secondary (set): the secondary types of the event
        event (dict): the Wyscout v3 event
        is_offside (bool): whether the next event is an offside

    Returns:
        tuple[str | None, str | None, str | None]: The SPADL action type, result and
            bodypart, all None for events that are not SPADL actions
    """
    pass_info = event.get("pass") or {}
    shot_info = event.get("shot") or {}
    ground_duel = event.get("groundDuel") or {}
    infraction = event.get("infraction") or {}

    def shot_result() -> str:
        return "success" if shot_info.get("isGoal") else "fail"

    def pass_result() -> str | None:
        if is_offside:
            return "offside"
        if pass_info.get("accurate") is None:
            return None
        return "success" if pass_info["accurate"] else "fail"

    def shot_bodypart() -> str:
        return {
            "left_foot": "foot_left",
            "right_foot": "foot_right",
            "head_or_other": "head/other",
        }.get(shot_info.get("bodyPart"), "foot")

    def pass_bodypart() -> str:
        if "head_pass" in secondary:
            return "head"
        if "hand_pass" in secondary:
            return "other"
        return "foot"

    is_crossed = pass_info.get("height") == "high" or "cross" in secondary
    if primary == "own_goal":
        return "bad_touch", "owngoal", "other"
    if primary == "pass":
        action_type = "cross" if "cross" in secondary else "pass"
        return action_type, pass_result() or "success", pass_bodypart()
    if primary == "throw_in":
        return "throw_in", pass_result() or "success", "other"
    if primary == "goal_kick":
        return "goalkick", pass_result(), "foot"
    if primary == "corner":
        if "shot" in secondary and shot_info:
            return "shot", shot_result(), shot_bodypart()
        action_type = "corner_crossed" if is_crossed else "corner_short"
        return action_type, pass_result() or "success", "foot"
    if primary == "free_kick":
        if "free_kick_shot" in secondary:
            return "shot_freekick", shot_result(), shot_bodypart()
        action_type = (
            "freekick_crossed" if "free_kick_cross" in secondary else "freekick_short"
        )
        return action_type, pass_result() or "success", "foot"
    if primary == "penalty":
        return "shot_penalty", shot_result(), shot_bodypart()
    if primary == "shot":
        return "shot", shot_result(), shot_bodypart()
    if primary == "infraction":
        if "foul" not in secondary:
            return None, None, None
        if infraction.get("redCard"):
            return "foul", "red_card", "foot"
        if infraction.get("yellowCard"):
            return "foul", "yellow_card", "foot"
        return "foul", "fail", "foot"
    if primary == "shot_against":
        if "save" in secondary:
            return "keeper_save", "success", "other"
        return None, None, None
    if primary == "clearance":
        return "clearance", "success", "head" if "head_pass" in secondary else "foot"
    if primary == "interception":
        return "interception", "fail" if "loss" in secondary else "success", "foot"
    if primary == "duel":
        if "dribble" in secondary and ground_duel:
            is_success = bool(ground_duel.get("keptPossession"))
            return "take_on", "success" if is_success else "fail", "foot"
        if "sliding_tackle" in secondary:
            is_success = bool(ground_duel.get("recoveredPossession"))
            return "tackle", "success" if is_success else "fail", "foot"
        return None, None, None
    if primary in ["touch", "acceleration"]:
        if (event.get("carry") or {}).get("endLocation"):
            return "dribble", "success", "foot"
        if primary == "touch" and "loss" in secondary:
            return "bad_touch", "fail", "foot"
    return None, None, None


def _fix_v3_locations(row: dict, event: dict, goal_kick_x: float) -> None:
    """Function to set the end locations of Wyscout v3 actions, and to fix the
    locations like for version 2.

    Args:
        row (dict): the row of the action, updated in place
        event (dict): the Wyscout v3 event
        goal_kick_x (float): the x location of goal kicks in Wyscout units
    """
    action_type = row["action_type"]
    pass_info = event.get("pass") or {}
    shot_info = event.get("shot") or {}
    if action_type in SPADL_PASS_TYPES:
        row["end"] = _get_v3_location(pass_info.get("endLocation"))
        if pass_info.get("height") == "blocked":
            row["end"] = row["start"]
    elif action_type in SPADL_SHOT_TYPES:
        zone = shot_info.get("goalZone")
        row["end"] = (
            row["start"]
            if zone == "bc"
            else (100.0, SHOT_END_Y_V3[zone])
            if zone in SHOT_END_Y_V3
            else None
        )
    elif action_type == "dribble":
        row["end"] = _get_v3_location((event.get("carry") or {}).get("endLocation"))
    elif action_type in ["foul", "take_on", "tackle", "interception", "keeper_save"]:
        row["end"] = row["start"]
    if action_type == "goalkick":
        row["start"] = (goal_kick_x, 50.0)
    if row["action_result"] == "owngoal":
        row["end"] = (0.0, 50.0)


def _add_extras(row: dict, tag: set, event, sub_type, version: int) -> None:
    """Function to add the extra information of shots, passes and take ons to a row.

    Args:
        row (dict): the row of the action, updated in place
        tag (set): the Wyscout v2 tags or the secondary types of a Wyscout v3 event
        event (int | dict): the Wyscout v2 event id or the Wyscout v3 event
        sub_type (int | str | None): the Wyscout v2 sub event id
        version (int): the version of the Wyscout events
    """
    action_type = row["action_type"]
    is_success = row["action_result"] == "success"
    common = {
        "outcome": is_success,
        "related_event_id": None,
        "body_part": BODY_PARTS.get(row["action_bodypart"], "unspecified"),
        "set_piece": SET_PIECES.get(action_type, "no_set_piece"),
        "possession_type": SET_PIECES.get(action_type, "open_play"),
    }
    if action_type in SPADL_SHOT_TYPES:
        if version == 2:
            outcome_str = (
                "goal"
                if is_success
                else "blocked"
                if BLOCKED in tag
                else "miss_hit_post"
                if tag & SHOT_POST_TAGS
                else "miss_on_target"
                if tag & SHOT_ON_TARGET_TAGS
                else "miss_off_target"
                if tag & SHOT_OFF_TARGET_TAGS
                else "miss"
            )
        else:
            shot_info = event.get("shot") or {}
            zone = shot_info.get("goalZone") or ""
            outcome_str = (
                "goal"
                if is_success
                else "blocked"
                if zone == "bc"
                else "miss_hit_post"
                if zone.startswith("p")
                else "miss_on_target"
                if shot_info.get("onTarget")
                else "miss_off_target"
            )
        row["extras_type"] = "shot"
        row["extras"] = {**common, "outcome_str": outcome_str}
    elif action_type in SPADL_PASS_TYPES:
        if version == 2:
            pass_type = (
                "cross"
                if action_type == "cross"
                else "through_ball"
                if sub_type == 86 or THROUGH in tag
                else "long_ball"
                if sub_type == 84
                else "unspecified"
            )
            receiver = MISSING_INT
        else:
            pass_type = (
                "cross"
                if action_type == "cross"
                else "through_ball"
                if "through_pass" in tag
                else "long_ball"
                if "long_pass" in tag
                else "unspecified"
            )
            recipient = (event.get("pass") or {}).get("recipient") or {}
            receiver = recipient.get("id") or MISSING_INT
        result = row["action_result"]
        row["extras_type"] = "pass"
        row["extras"] = {
            **common,
            "outcome_str": "offside"
            if result == "offside"
            else "successful"
            if result == "success"
            else "unsuccessful"
            if result == "fail"
            else "unspecified",
            "pass_type": pass_type,
            "receiver_player_id": receiver,
        }
    elif action_type == "take_on":
        row["extras_type"] = "dribble"
        row["extras"] = {
            **common,
            "set_piece": "no_set_piece",
            "possession_type": "open_play",
            "duel_type": "offensive",
            "with_opponent": True,
        }


def _get_marking_grids(length: float, width: float) -> tuple[np.ndarray, ...]:
    """Function to get the pitch markings over the full pitch in Wyscout units and in
    meters, with the origin in the corner of the pitch.

    Args:
        length (float): the length of the pitch in meters
        width (float): the width of the pitch in meters

    Returns:
        tuple[np.ndarray, ...]: the markings in x and y in Wyscout units, and in x and
            y in meters.
    """
    half_x = np.array([0.0, 5.5, 11.0, 16.5, 20.15, length / 2 - 9.15, length / 2])
    half_y = np.array(
        [0.0, (width - 40.32) / 2, (width - 18.32) / 2, (width - 7.32) / 2]
    )
    half_y = np.append(half_y, width / 2)

    def mirror(half: np.ndarray, total: float) -> np.ndarray:
        return np.concatenate([half, total - half[::-1][1:]])

    return (
        mirror(np.array(WYSCOUT_X_MARKINGS), 100.0),
        mirror(np.array(WYSCOUT_Y_MARKINGS), 100.0),
        mirror(half_x, length),
        mirror(half_y, width),
    )


def _wyscout_to_meters(values: np.ndarray, length: float, width: float) -> np.ndarray:
    """Function to map Wyscout locations to meters, zone by zone between the pitch
    markings. Locations outside the pitch are scaled linearly.

    Args:
        values (np.ndarray): the x and y locations in Wyscout units, shape (n, 2)
        length (float): the length of the pitch in meters
        width (float): the width of the pitch in meters

    Returns:
        np.ndarray: the locations in meters, with the origin in the centre of the
            pitch, shape (n, 2)
    """
    wyscout_x, wyscout_y, meters_x, meters_y = _get_marking_grids(length, width)
    meters = np.empty_like(values, dtype=float)
    for i, (wyscout, grid, size) in enumerate(
        [(wyscout_x, meters_x, length), (wyscout_y, meters_y, width)]
    ):
        v = values[:, i]
        outside = (v < 0) | (v > 100)
        meters[:, i] = np.where(outside, v / 100 * size, np.interp(v, wyscout, grid))
        meters[:, i] -= size / 2
    return meters


def _meters_to_wyscout_x(distance: float, length: float) -> float:
    """Function to get the x location in Wyscout units of a distance in meters from
    the goal line.

    Args:
        distance (float): the distance from the goal line in meters
        length (float): the length of the pitch in meters

    Returns:
        float: the x location in Wyscout units
    """
    wyscout_x, _, meters_x, _ = _get_marking_grids(length, 68.0)
    return float(np.interp(distance, meters_x, wyscout_x))


def _get_event_data(
    rows: list[dict], cards: dict, metadata: Metadata, pitch_dimensions: tuple
) -> tuple[pd.DataFrame, dict]:
    """Function to put the rows in the event data, with the locations in meters and
    the home team playing from left to right.

    Args:
        rows (list[dict]): the rows of the event data
        cards (dict): the card result by row index of the cards that are not given
            with a foul
        metadata (Metadata): the metadata of the game, the end of the periods is
            updated in place
        pitch_dimensions (tuple): the length and width of the pitch in meters

    Returns:
        tuple[pd.DataFrame, dict]: the event data and the extra information of the
            shots, passes and take ons
    """
    n = len(rows)
    length, width = pitch_dimensions

    def to_meters(locations: list) -> np.ndarray:
        values = np.array(
            [
                location if location is not None else (np.nan, np.nan)
                for location in locations
            ],
            dtype=float,
        ).reshape(n, 2)
        return _wyscout_to_meters(values, length, width)

    # actions without an end location end at their start
    start = to_meters([row["start"] for row in rows])
    end = to_meters(
        [
            row["start"]
            if row["end"] is None and row["action_type"] is not None
            else row["end"]
            for row in rows
        ]
    )
    period_seconds = np.array([row["period_seconds"] for row in rows], dtype=float)
    period_ids = np.array([row["period_id"] for row in rows], dtype=int)
    starts = metadata.periods_frames.set_index("period_id")["start_datetime_ed"]
    period_starts = pd.to_datetime(
        pd.Series(period_ids).map(starts), utc=True
    ).reset_index(drop=True)

    players = pd.concat([metadata.home_players, metadata.away_players])
    player_names = dict(zip(players["id"], players["full_name"]))
    team_names = {
        metadata.home_team_id: metadata.home_team_name,
        metadata.away_team_id: metadata.away_team_name,
    }
    event_data = pd.DataFrame(
        {
            "event_id": np.arange(n),
            "databallpy_event": [None] * n,
            "period_id": period_ids,
            "minutes": [
                PERIOD_START_MINUTES.get(p, 0) + int(s // 60)
                for p, s in zip(period_ids, period_seconds)
            ],
            "seconds": period_seconds % 60,
            "player_id": [row["player_id"] for row in rows],
            "player_name": [player_names.get(row["player_id"]) for row in rows],
            "team_id": [row["team_id"] for row in rows],
            "is_successful": [None] * n,
            "start_x": start[:, 0],
            "start_y": start[:, 1],
            "end_x": end[:, 0],
            "end_y": end[:, 1],
            "datetime": period_starts + pd.to_timedelta(period_seconds, unit="s"),
            "original_event": [row["original_event"] for row in rows],
            "original_event_id": [row["original_event_id"] for row in rows],
            "original_outcome": [row["original_outcome"] for row in rows],
            "team_name": [team_names.get(row["team_id"]) for row in rows],
            "action_type": [row["action_type"] for row in rows],
            "action_result": [row["action_result"] for row in rows],
            "action_bodypart": [row["action_bodypart"] for row in rows],
        }
    )
    event_data.loc[
        event_data["team_id"] == metadata.away_team_id, ["start_x", "end_x"]
    ] *= -1
    event_data.loc[
        event_data["team_id"] == metadata.home_team_id, ["start_y", "end_y"]
    ] *= -1

    event_data = _add_card_results(event_data, cards)
    event_data["databallpy_event"] = get_databallpy_events(event_data)
    is_databallpy_event = event_data["databallpy_event"].isin(
        ["pass", "shot", "dribble", "tackle"]
    )
    event_data["is_successful"] = (
        (event_data["action_result"] == "success")
        .where(is_databallpy_event, None)
        .astype("boolean")
    )
    event_data = _add_spadl_columns(event_data)

    # the end of the first two periods is the time of their last event
    for period_id in [1, 2]:
        times = event_data.loc[event_data["period_id"] == period_id, "datetime"]
        if len(times) > 0:
            metadata.periods_frames.loc[
                metadata.periods_frames["period_id"] == period_id, "end_datetime_ed"
            ] = times.max()

    extras = {f"{event_type}_events": {} for event_type in ["shot", "pass", "dribble"]}
    for event_id, row in enumerate(rows):
        if row["extras_type"] is not None:
            extras[f"{row['extras_type']}_events"][event_id] = row["extras"]
    return event_data, create_all_event_extras(extras)
