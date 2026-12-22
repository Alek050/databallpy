import datetime as dt

import numpy as np
import pandas as pd

from databallpy.data_parsers.metadata import Metadata
from databallpy.data_parsers.tracking_data_parsers.utils import _downcast_tracking_data
from databallpy.events import DribbleEvent, PassEvent, ShotEvent
from databallpy.schemas import EventData, TrackingData
from databallpy.utils.constants import MISSING_INT
from databallpy.utils.game_utils import create_event_attributes_dataframe

TD_TRACAB = TrackingData(
    {
        "frame": [1509993, 1509994, 1509995, 1509996, 1509997],
        "ball_x": [1.50, 1.81, 2.13, np.nan, 2.76],
        "ball_y": [
            -0.43,
            -0.49,
            -0.56,
            np.nan,
            -0.70,
        ],
        "ball_z": [0.07, 0.09, 0.11, np.nan, 0.15],
        "ball_status": [
            "alive",
            "dead",
            "alive",
            None,
            "alive",
        ],
        "team_possession": [
            "away",
            "away",
            "away",
            None,
            "home",
        ],
        "home_34_x": [
            -13.50,
            -13.50,
            -13.50,
            np.nan,
            -13.49,
        ],
        "home_34_y": [
            -4.75,
            -4.74,
            -4.73,
            np.nan,
            -4.72,
        ],
        "away_17_x": [
            13.22,
            13.21,
            13.21,
            np.nan,
            13.21,
        ],
        "away_17_y": [
            -13.16,
            -13.16,
            -13.17,
            np.nan,
            -13.18,
        ],
        "period_id": [1, 1, MISSING_INT, 2, 2],
        "datetime": pd.to_datetime(
            [
                "2023-01-14 16:46:39.720000",
                "2023-01-14 16:46:39.760000",
                "2023-01-14 16:46:39.800000",
                "2023-01-14 16:46:39.840000",
                "2023-01-14 16:46:39.880000",
            ]
        ).tz_localize("Europe/Amsterdam"),
        "gametime_td": [
            "00:00",
            "00:00",
            "Break",
            "45:00",
            "45:00",
        ],
    },
    frame_rate=25,
    provider="tracab",
)
_downcast_tracking_data(TD_TRACAB)


MD_TRACAB = Metadata(
    game_id=1908,
    pitch_dimensions=[100.0, 50.0],
    periods_frames=pd.DataFrame(
        {
            "period_id": [1, 2, 3, 4, 5],
            "start_frame": [1509993, 1509996, MISSING_INT, MISSING_INT, MISSING_INT],
            "end_frame": [1509994, 1509997, MISSING_INT, MISSING_INT, MISSING_INT],
            "start_datetime_td": [
                pd.to_datetime(
                    "2023-01-14",
                ).tz_localize("Europe/Amsterdam")
                + dt.timedelta(milliseconds=int((1509993 / 25) * 1000)),
                pd.to_datetime("2023-01-14").tz_localize("Europe/Amsterdam")
                + dt.timedelta(milliseconds=int((1509996 / 25) * 1000)),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
            "end_datetime_td": [
                pd.to_datetime("2023-01-14").tz_localize("Europe/Amsterdam")
                + dt.timedelta(milliseconds=int((1509994 / 25) * 1000)),
                pd.to_datetime("2023-01-14").tz_localize("Europe/Amsterdam")
                + dt.timedelta(milliseconds=int((1509997 / 25) * 1000)),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
        }
    ),
    frame_rate=25,
    home_team_id=3,
    home_team_name="TeamOne",
    home_formation="",
    home_score=MISSING_INT,
    home_players=pd.DataFrame(
        {
            "id": [19367, 45849],
            "full_name": ["Piet Schrijvers", "Jan Boskamp"],
            "shirt_num": [1, 2],
            "start_frame": [1509993, 1509993],
            "end_frame": [1509997, 1509995],
            "starter": [True, True],
            "position": ["unspecified", "unspecified"],
        }
    ),
    away_team_id=194,
    away_team_name="TeamTwo",
    away_formation="",
    away_score=MISSING_INT,
    away_players=pd.DataFrame(
        {
            "id": [184934, 450445],
            "full_name": ["Pepijn Blok", "TestSpeler"],
            "shirt_num": [1, 2],
            "start_frame": [1509993, 1509993],
            "end_frame": [1509997, 1509995],
            "starter": [True, True],
            "position": ["unspecified", "unspecified"],
        }
    ),
    country="",
    periods_changed_playing_direction=[],
)


def opta_raw_to_scaled(val, new_dim, is_home):
    new_val = (val - 50) / 100 * new_dim
    if is_home:
        return new_val * -1
    return new_val


ED_OPTA = EventData(
    {
        "event_id": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        "databallpy_event": [
            None,
            None,
            None,
            "pass",
            "pass",
            None,
            None,
            "dribble",
            "tackle",
            "own_goal",
            "shot",
            "shot",
        ],
        "action_type": [None] * 3
        + ["pass", "pass", None, None, "take_on", "tackle"]
        + ["bad_touch", "bad_touch", "shot"],
        "action_result": [None] * 3
        + ["success", "fail", None, None, "fail", "success"]
        + ["owngoal", "owngoal", "fail"],
        "action_bodypart": [None] * 3
        + ["foot", "foot", None, None, "foot", "foot"]
        + ["head", "head", "head"],
        "period_id": [-1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1],
        "minutes": [0, 0, 0, 0, 0, 0, 30, 30, 31, 9, 9, 9],
        "seconds": [0.0, 0.0, 0.0, 1.0, 4.0, 6.0, 9.0, 10.0, 10.0, 17.0, 17.0, 17.0],
        "player_id": [
            MISSING_INT,
            MISSING_INT,
            MISSING_INT,
            19367,
            184934,
            45849,
            184934,
            45849,
            184934,
            45849,
            184934,
            184934,
        ],
        "player_name": [
            None,
            None,
            None,
            "Piet Schrijvers",
            "Pepijn Blok",
            "Jan Boskamp",
            "Pepijn Blok",
            "Jan Boskamp",
            "Pepijn Blok",
            "Jan Boskamp",
            "Pepijn Blok",
            "Pepijn Blok",
        ],
        "team_id": [194, 3, 194, 3, 194, 3, 194, 3, 194, 3, 194, 194],
        "is_successful": [
            None,
            None,
            None,
            True,
            False,
            None,
            None,
            False,
            True,
            True,
            True,
            False,
        ],
        # field dimensions are [105, 50], for opta its standard [100, 100].
        # So all values should be divided by 10 (or 5) and minus 50 (or 25) to get the
        # standard databallpy values.
        "start_x": [
            opta_raw_to_scaled(0.0, 100, True),
            opta_raw_to_scaled(0.0, 100, False),
            opta_raw_to_scaled(0.0, 100, True),
            opta_raw_to_scaled(49.7, 100, False),
            opta_raw_to_scaled(31.6, 100, True),
            opta_raw_to_scaled(31.0, 100, False),
            opta_raw_to_scaled(0.0, 100, True),
            opta_raw_to_scaled(65.7, 100, False),
            opta_raw_to_scaled(34.3, 100, True),
            opta_raw_to_scaled(9.5, 100, False),
            opta_raw_to_scaled(9.5, 100, True),
            opta_raw_to_scaled(9.5, 100, True),
        ],
        "start_y": [
            opta_raw_to_scaled(0.0, 50, True),
            opta_raw_to_scaled(0.0, 50, False),
            opta_raw_to_scaled(0.0, 50, True),
            opta_raw_to_scaled(50.1, 50, False),
            opta_raw_to_scaled(40.7, 50, True),
            opta_raw_to_scaled(44.3, 50, False),
            opta_raw_to_scaled(0.0, 50, True),
            opta_raw_to_scaled(23.2, 50, False),
            opta_raw_to_scaled(76.8, 50, True),
            opta_raw_to_scaled(52.8, 50, False),
            opta_raw_to_scaled(52.8, 50, True),
            opta_raw_to_scaled(52.8, 50, True),
        ],
        # own goals end in the own goal, so their end location is mirrored
        "end_x": [
            np.nan,
            np.nan,
            np.nan,
            opta_raw_to_scaled(29.1, 100, False),
            opta_raw_to_scaled(70.6, 100, True),
            opta_raw_to_scaled(41.2, 100, False),
            opta_raw_to_scaled(71.3, 100, True),
            np.nan,
            np.nan,
            opta_raw_to_scaled(0.0, 100, False),
            opta_raw_to_scaled(0.0, 100, True),
            opta_raw_to_scaled(100.0, 100, True),
        ],
        "end_y": [
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            opta_raw_to_scaled(57.5, 50, True),
            opta_raw_to_scaled(65.0, 50, False),
            opta_raw_to_scaled(24.1, 50, True),
            np.nan,
            np.nan,
            opta_raw_to_scaled(45.7, 50, False),
            opta_raw_to_scaled(45.7, 50, True),
            opta_raw_to_scaled(54.3, 50, True),
        ],
        "datetime": np.array(
            [
                "2023-01-22T11:28:32.117",
                "2023-01-22T12:18:32.152",
                "2023-01-22T12:18:32.152",
                "2023-01-22T12:18:33.637",
                "2023-01-22T12:18:36.207",
                "2023-01-22T12:18:39.109",
                "2023-01-22T12:18:41.615",
                "2023-01-22T12:18:43.119",
                "2023-01-22T12:18:43.120",
                "2023-01-22T12:18:44.120",
                "2023-01-22T12:18:44.120",
                "2023-01-22T12:18:44.120",
            ],
            dtype="datetime64[ns]",
        ),
        "original_event_id": [1, 2, 2, 3, 22, 5, 6, 7, 8, 9, 10, 11],
        "original_annotation_id": [
            2499582269,
            2499594199,
            2499594195,
            2499594225,
            2499594243,
            2499594271,
            2499594279,
            2499594285,
            2499594291,
            2512690515,
            2512690516,
            2512690517,
        ],
        "original_event": [
            "team set up",
            "start",
            "start",
            "pass",
            "pass",
            "unknown event",
            "deleted event",
            "take on",
            "tackle",
            "own goal",
            "goal",
            "attempt saved",
        ],
        "event_type_id": [34, 32, 32, 1, 1, 100, 43, 3, 7, 16, 16, 15],
        # event 10 is an own goal in spadl since it has the opta own goal qualifier 28
    },
    provider="opta",
)

ED_OPTA["datetime"] = pd.to_datetime(ED_OPTA["datetime"]).dt.tz_localize(
    "Europe/Amsterdam"
)
ED_OPTA["is_successful"] = ED_OPTA["is_successful"].astype("boolean")
ED_OPTA["team_name"] = ED_OPTA["team_id"].map({3: "TeamOne", 194: "TeamTwo"})

SHOT_INSTANCES_OPTA = {
    9: ShotEvent(
        event_id=9,
        period_id=1,
        minutes=9,
        seconds=17,
        datetime=pd.to_datetime("2023-01-22T11:18:44.120", utc=True).tz_convert(
            "Europe/Amsterdam"
        ),
        start_x=9.5 / 100 * 106 - 53,  # standard opta pitch dimensions = [106, 68]
        start_y=52.8 / 100 * 68 - 34,
        team_id=3,
        team_side="home",
        pitch_size=[106.0, 68.0],
        player_id=45849,
        jersey=2,
        outcome=False,
        related_event_id=MISSING_INT,
        body_part="head",
        possession_type="corner_kick",
        set_piece="no_set_piece",
        _xt=-1,
        outcome_str="own_goal",
        z_target=18.4 / 100 * 2.44,
        y_target=54.3 / 100 * 7.32 - (7.32 / 2),
        first_touch=False,
    ),
    10: ShotEvent(
        event_id=10,
        period_id=1,
        minutes=9,
        seconds=17,
        datetime=pd.to_datetime("2023-01-22T11:18:44.120", utc=True).tz_convert(
            "Europe/Amsterdam"
        ),
        start_x=(9.5 / 100 * 106 - 53)
        * -1,  # standard opta pitch dimensions = [106, 68]
        start_y=(52.8 / 100 * 68 - 34) * -1,  # times -1 because its away team
        pitch_size=[106.0, 68.0],
        team_side="away",
        team_id=194,
        player_id=184934,
        jersey=1,
        outcome=True,
        related_event_id=22,
        body_part="head",
        possession_type="open_play",
        set_piece="no_set_piece",
        _xt=-1,
        outcome_str="goal",
        z_target=18.4 / 100 * 2.44,
        y_target=54.3 / 100 * 7.32 - (7.32 / 2),
        first_touch=False,
    ),
    11: ShotEvent(
        event_id=11,
        period_id=1,
        minutes=9,
        seconds=17,
        datetime=pd.to_datetime("2023-01-22T11:18:44.120", utc=True).tz_convert(
            "Europe/Amsterdam"
        ),
        start_x=(9.5 / 100 * 106 - 53)
        * -1,  # standard opta pitch dimensions = [106, 68]
        start_y=(52.8 / 100 * 68 - 34) * -1,  # times -1 because its away team
        pitch_size=[106.0, 68.0],
        team_side="away",
        team_id=194,
        player_id=184934,
        jersey=1,
        outcome=False,
        related_event_id=MISSING_INT,
        body_part="head",
        possession_type="open_play",
        set_piece="no_set_piece",
        _xt=-1,
        outcome_str="blocked",
        z_target=np.nan,
        y_target=np.nan,
        first_touch=False,
    ),
}
SHOT_EVENTS_OPTA = create_event_attributes_dataframe(SHOT_INSTANCES_OPTA)


SHOT_INSTANCES_OPTA_TRACAB = {}
for key, shot_event in SHOT_INSTANCES_OPTA.items():
    SHOT_INSTANCES_OPTA_TRACAB[key] = shot_event.copy()
    SHOT_INSTANCES_OPTA_TRACAB[key].start_x = (
        SHOT_INSTANCES_OPTA_TRACAB[key].start_x / 106 * 100
    )
    SHOT_INSTANCES_OPTA_TRACAB[key].start_y = (
        SHOT_INSTANCES_OPTA_TRACAB[key].start_y / 68 * 50
    )
SHOT_EVENTS_OPTA_TRACAB = create_event_attributes_dataframe(SHOT_INSTANCES_OPTA_TRACAB)

DRIBBLE_INSTANCES_OPTA = {
    7: DribbleEvent(
        event_id=7,
        period_id=2,
        minutes=30,
        seconds=10,
        datetime=pd.to_datetime("2023-01-22T12:18:43.119").tz_localize(
            "Europe/Amsterdam"
        ),
        start_x=65.7 / 100 * 106 - 53,  # standard opta pitch dimensions = [106, 68]
        start_y=23.2 / 100 * 68 - 34,
        pitch_size=[106.0, 68.0],
        team_side="home",
        team_id=3,
        player_id=45849,
        jersey=2,
        outcome=False,
        related_event_id=4,
        body_part="foot",
        possession_type="open_play",
        set_piece="no_set_piece",
        _xt=-1,
        duel_type="offensive",
        with_opponent=True,
    )
}
DRIBBLE_EVENTS_OPTA = create_event_attributes_dataframe(DRIBBLE_INSTANCES_OPTA)

DRIBBLE_INSTANCES_OPTA_TRACAB = {}
for key, dribble_event in DRIBBLE_INSTANCES_OPTA.items():
    DRIBBLE_INSTANCES_OPTA_TRACAB[key] = dribble_event.copy()
    DRIBBLE_INSTANCES_OPTA_TRACAB[key].start_x = (
        DRIBBLE_INSTANCES_OPTA_TRACAB[key].start_x / 106 * 100
    )
    DRIBBLE_INSTANCES_OPTA_TRACAB[key].start_y = (
        DRIBBLE_INSTANCES_OPTA_TRACAB[key].start_y / 68 * 50
    )
DRIBBLE_EVENTS_OPTA_TRACAB = create_event_attributes_dataframe(
    DRIBBLE_INSTANCES_OPTA_TRACAB
)

PASS_INSTANCES_OPTA = {
    3: PassEvent(
        event_id=3,
        period_id=1,
        minutes=0,
        seconds=1,
        datetime=pd.to_datetime("2023-01-22T12:18:33.637").tz_localize(
            "Europe/Amsterdam"
        ),
        start_x=(49.7 / 100 * 106 - 53),  # standard opta pitch dimensions = [106, 68]
        start_y=(50.1 / 100 * 68 - 34),
        pitch_size=[106.0, 68.0],
        team_side="home",
        team_id=3,
        player_id=19367,
        jersey=1,
        outcome=True,
        related_event_id=MISSING_INT,
        body_part="unspecified",
        possession_type="open_play",
        set_piece="kick_off",
        _xt=-1,
        outcome_str="successful",
        end_x=np.nan,
        end_y=np.nan,
        pass_type="unspecified",
    ),
    4: PassEvent(
        event_id=4,
        period_id=1,
        minutes=0,
        seconds=4,
        datetime=pd.to_datetime("2023-01-22T12:18:36.207").tz_localize(
            "Europe/Amsterdam"
        ),
        start_x=(31.6 / 100 * 106 - 53)
        * -1,  # standard opta pitch dimensions = [106, 68]
        start_y=(40.7 / 100 * 68 - 34) * -1,  # times -1 because its away team
        pitch_size=[106.0, 68.0],
        team_side="away",
        player_id=184934,
        jersey=1,
        team_id=194,
        outcome=False,
        related_event_id=MISSING_INT,
        body_part="unspecified",
        possession_type="open_play",
        set_piece="no_set_piece",
        _xt=-1,
        outcome_str="assist",
        end_x=(70.6 / 100 * 106 - 53) * -1,
        end_y=(57.5 / 100 * 68 - 34) * -1,
        pass_type="long_ball",
    ),
}
PASS_EVENTS_OPTA = create_event_attributes_dataframe(PASS_INSTANCES_OPTA)

PASS_INSTANCES_OPTA_TRACAB = {}
for key, pass_event in PASS_INSTANCES_OPTA.items():
    PASS_INSTANCES_OPTA_TRACAB[key] = pass_event.copy()
    PASS_INSTANCES_OPTA_TRACAB[key].start_x = (
        PASS_INSTANCES_OPTA_TRACAB[key].start_x / 106 * 100
    )
    PASS_INSTANCES_OPTA_TRACAB[key].start_y = (
        PASS_INSTANCES_OPTA_TRACAB[key].start_y / 68 * 50
    )
    PASS_INSTANCES_OPTA_TRACAB[key].end_x = (
        PASS_INSTANCES_OPTA_TRACAB[key].end_x / 106 * 100
    )
    PASS_INSTANCES_OPTA_TRACAB[key].end_y = (
        PASS_INSTANCES_OPTA_TRACAB[key].end_y / 68 * 50
    )

PASS_EVENTS_OPTA_TRACAB = create_event_attributes_dataframe(PASS_INSTANCES_OPTA_TRACAB)

MD_OPTA = Metadata(
    game_id=1908,
    pitch_dimensions=[100.0, 50.0],
    periods_frames=pd.DataFrame(
        {
            "period_id": [1, 2, 3, 4, 5],
            "start_datetime_ed": [
                pd.to_datetime("2023-01-22T12:18:32.000").tz_localize(
                    "Europe/Amsterdam"
                ),
                pd.to_datetime("2023-01-22T13:21:13.000").tz_localize(
                    "Europe/Amsterdam"
                ),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
            "end_datetime_ed": [
                pd.to_datetime("2023-01-22T13:04:32.000").tz_localize(
                    "Europe/Amsterdam"
                ),
                pd.to_datetime("2023-01-22T14:09:58.000").tz_localize(
                    "Europe/Amsterdam"
                ),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
        }
    ),
    frame_rate=MISSING_INT,
    home_team_id=3,
    home_team_name="TeamOne",
    home_formation="4231",
    home_score=3,
    home_players=pd.DataFrame(
        {
            "id": [19367, 45849],
            "full_name": ["Piet Schrijvers", "Jan Boskamp"],
            "formation_place": [4, 0],
            "position": ["goalkeeper", "midfielder"],
            "starter": [True, False],
            "shirt_num": [1, 2],
        }
    ),
    away_team_id=194,
    away_team_name="TeamTwo",
    away_formation="3412",
    away_score=1,
    away_players=pd.DataFrame(
        {
            "id": [184934, 450445],
            "full_name": ["Pepijn Blok", "TestSpeler"],
            "formation_place": [8, 0],
            "position": ["midfielder", "goalkeeper"],
            "starter": [True, False],
            "shirt_num": [1, 2],
        }
    ),
    country="Netherlands",
)

# MA2/MA13 versions of the above: same underlying game (same coordinates, times,
# qualifier values), but with the opaque alphanumeric ids/names used by the new Opta
# MA2 (metadata) and MA13 (event data) formats instead of the legacy F7/F24 ones.
MD_OPTA_MA2 = Metadata(
    game_id="gamemaid001",
    pitch_dimensions=[100.0, 50.0],
    periods_frames=MD_OPTA.periods_frames.copy(),
    frame_rate=MISSING_INT,
    home_team_id="hteammaid01",
    home_team_name="TeamAlpha",
    home_formation="4231",
    home_score=3,
    home_players=pd.DataFrame(
        {
            "id": ["hplayermaid01", "hplayermaid02"],
            "full_name": ["Sem Verhoeven", "Daan Willems"],
            "formation_place": [4, MISSING_INT],
            "position": ["goalkeeper", "midfielder"],
            "starter": [True, False],
            "shirt_num": [1, 2],
        }
    ),
    away_team_id="ateammaid02",
    away_team_name="TeamBeta",
    away_formation="3412",
    away_score=1,
    away_players=pd.DataFrame(
        {
            "id": ["aplayermaid01", "aplayermaid02"],
            "full_name": ["Tim de Groot", "Bram Hendriks"],
            "formation_place": [8, MISSING_INT],
            "position": ["midfielder", "goalkeeper"],
            "starter": [True, False],
            "shirt_num": [1, 2],
        }
    ),
    country="Netherlands",
)

ED_OPTA_MA13 = ED_OPTA.drop(columns=["team_name"]).copy()
ED_OPTA_MA13["player_id"] = [
    MISSING_INT,
    MISSING_INT,
    MISSING_INT,
    "hplayermaid01",
    "aplayermaid01",
    "hplayermaid02",
    "aplayermaid01",
    "hplayermaid02",
    "aplayermaid01",
    "hplayermaid02",
    "aplayermaid01",
    "aplayermaid01",
]
ED_OPTA_MA13["player_name"] = [
    None,
    None,
    None,
    "Sem Verhoeven",
    "Tim de Groot",
    "Daan Willems",
    "Tim de Groot",
    "Daan Willems",
    "Tim de Groot",
    "Daan Willems",
    "Tim de Groot",
    "Tim de Groot",
]
ED_OPTA_MA13["team_id"] = [
    "ateammaid02",
    "hteammaid01",
    "ateammaid02",
    "hteammaid01",
    "ateammaid02",
    "hteammaid01",
    "ateammaid02",
    "hteammaid01",
    "ateammaid02",
    "hteammaid01",
    "ateammaid02",
    "ateammaid02",
]
ED_OPTA_MA13["original_annotation_id"] = [
    9000000001,
    9000000002,
    9000000003,
    9000000004,
    9000000005,
    9000000006,
    9000000007,
    9000000008,
    9000000009,
    9000000010,
    9000000011,
    9000000012,
]
# in the ma13 file event 10 has no own goal qualifier and event 11 no goal mouth
ED_OPTA_MA13.loc[10, ["end_x", "end_y"]] = [
    opta_raw_to_scaled(100.0, 100, True),
    opta_raw_to_scaled(54.3, 50, True),
]
ED_OPTA_MA13.loc[11, ["end_x", "end_y"]] = np.nan
ED_OPTA_MA13.loc[10, ["action_type", "action_result"]] = ["shot", "success"]
ED_OPTA_MA13["team_name"] = ED_OPTA_MA13["team_id"].map(
    {"hteammaid01": "TeamAlpha", "ateammaid02": "TeamBeta"}
)

SHOT_INSTANCES_OPTA_MA13 = {
    key: shot_event.copy() for key, shot_event in SHOT_INSTANCES_OPTA.items()
}
SHOT_INSTANCES_OPTA_MA13[9].team_id = "hteammaid01"
SHOT_INSTANCES_OPTA_MA13[9].player_id = "hplayermaid02"
SHOT_INSTANCES_OPTA_MA13[10].team_id = "ateammaid02"
SHOT_INSTANCES_OPTA_MA13[10].player_id = "aplayermaid01"
SHOT_INSTANCES_OPTA_MA13[11].team_id = "ateammaid02"
SHOT_INSTANCES_OPTA_MA13[11].player_id = "aplayermaid01"

DRIBBLE_INSTANCES_OPTA_MA13 = {
    key: dribble_event.copy() for key, dribble_event in DRIBBLE_INSTANCES_OPTA.items()
}
DRIBBLE_INSTANCES_OPTA_MA13[7].team_id = "hteammaid01"
DRIBBLE_INSTANCES_OPTA_MA13[7].player_id = "hplayermaid02"

PASS_INSTANCES_OPTA_MA13 = {
    key: pass_event.copy() for key, pass_event in PASS_INSTANCES_OPTA.items()
}
PASS_INSTANCES_OPTA_MA13[3].team_id = "hteammaid01"
PASS_INSTANCES_OPTA_MA13[3].player_id = "hplayermaid01"
PASS_INSTANCES_OPTA_MA13[4].team_id = "ateammaid02"
PASS_INSTANCES_OPTA_MA13[4].player_id = "aplayermaid01"

TD_METRICA = pd.DataFrame(
    {
        "frame": [1, 2, 3, 4, 5, 6],
        "ball_x": [np.nan, 0, 40, np.nan, np.nan, -40],
        "ball_y": [np.nan, 0, 20, np.nan, np.nan, -20],
        "ball_z": [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        "ball_status": ["dead", "alive", "alive", None, "dead", "alive"],
        "team_possession": [None, None, None, None, None, None],
        "home_11_x": [0, 30, 20, np.nan, np.nan, np.nan],
        "home_11_y": [0, 0, 5, np.nan, np.nan, np.nan],
        "home_1_x": [-40, -30, -20, np.nan, -10, 0],
        "home_1_y": [-5, 0, 5, np.nan, 0, 20],
        "away_34_x": [20, -10, 0, np.nan, 0, 20],
        "away_34_y": [5, -20, -10, np.nan, -5, 0],
        "away_35_x": [np.nan, np.nan, np.nan, np.nan, 10, 20],
        "away_35_y": [np.nan, np.nan, np.nan, np.nan, -5, 0],
        "datetime": pd.to_datetime(
            [
                "2019-02-21T03:30:07.000",
                "2019-02-21T03:30:07.500",
                "2019-02-21T03:30:08.000",
                "2019-02-21T03:30:08.500",
                "2019-02-21T03:30:09.000",
                "2019-02-21T03:30:09.500",
            ],
            utc=True,
        ),
        "period_id": [1, 1, 1, 2, 2, 2],
        "gametime_td": ["00:00", "00:00", "00:01", "45:00", "45:00", "45:01"],
    }
)
_downcast_tracking_data(TD_METRICA)

ED_METRICA = EventData(
    {
        "event_id": [0, 1, 2, 3, 4, 5, 6, 7],
        "databallpy_event": [
            None,
            "pass",
            "dribble",
            "shot",
            "shot",
            "shot",
            "tackle",
            None,
        ],
        "action_type": [
            None,
            "pass",
            "dribble",
            "shot",
            "shot",
            "shot",
            "tackle",
            "foul",
        ],
        "action_result": [
            None,
            "success",
            "success",
            "fail",
            "success",
            "success",
            "fail",
            "fail",
        ],
        "action_bodypart": [None] + ["foot"] * 7,
        "period_id": [1, 1, 2, 2, 2, 2, 2, 2],
        "minutes": [0, 1, 1, 1, 1, 1, 1, 1],
        "seconds": [14.44, 4.22, 15.08, 16.08, 16.08, 16.08, 20.00, 20.00],
        "player_id": [3578, 3699, 3568, 3568, 3568, 3568, 3568, 3568],
        "player_name": [
            "Player 11",
            "Player 34",
            "Player 1",
            "Player 1",
            "Player 1",
            "Player 1",
            "Player 1",
            "Player 1",
        ],
        "team_id": [
            "FIFATMA",
            "FIFATMB",
            "FIFATMA",
            "FIFATMA",
            "FIFATMA",
            "FIFATMA",
            "FIFATMA",
            "FIFATMA",
        ],
        "is_successful": [None, False, True, False, True, True, False, None],
        "start_x": [np.nan, 0.0, 20.0, 20.0, 20.0, 20.0, -20.0, -20.0],
        "start_y": [np.nan, 5.0, -5, -5, -5, -5, 20.0, 20.0],
        "to_player_id": [
            MISSING_INT,
            3700,
            MISSING_INT,
            MISSING_INT,
            MISSING_INT,
            MISSING_INT,
            MISSING_INT,
            MISSING_INT,
        ],
        "to_player_name": [None, "Player 35", None, None, None, None, None, None],
        "end_x": [np.nan, -20.0, -40.0, -40.0, -40.0, -40.0, np.nan, np.nan],
        "end_y": [np.nan, 15.0, 0.0, 0.0, 0.0, 0.0, np.nan, np.nan],
        "original_event_id": [3, 4, 5, 6, 7, 8, 9, 9],
        "original_event": [
            "set piece",
            "pass",
            "carry",
            "shot",
            "shot",
            "shot",
            "tackle",
            "challenge",
        ],
        "event_type_id": [
            5,
            1,
            10,
            2,
            2,
            2,
            9,
            9,
        ],
        "td_frame": [1, 3, 5, 7, 7, 7, 10, 10],
        "datetime": [
            pd.to_datetime("2019-02-21T03:30:07.000", utc=True),
            pd.to_datetime("2019-02-21T03:30:08.000", utc=True),
            pd.to_datetime("2019-02-21T03:30:09.000", utc=True),
            pd.to_datetime("2019-02-21T03:30:10.000", utc=True),
            pd.to_datetime("2019-02-21T03:30:10.000", utc=True),
            pd.to_datetime("2019-02-21T03:30:10.000", utc=True),
            pd.to_datetime("2019-02-21T03:30:11.500", utc=True),
            pd.to_datetime("2019-02-21T03:30:11.500", utc=True),
        ],
    },
    provider="metrica",
)
ED_METRICA["is_successful"] = ED_METRICA["is_successful"].astype("boolean")

SHOT_INSTANCES_METRICA = {
    3: ShotEvent(
        event_id=3,
        period_id=2,
        minutes=1,
        seconds=16.08,
        datetime=pd.to_datetime("2019-02-21T03:30:10.000", utc=True),
        start_x=20.0,
        start_y=-5.0,
        team_id="FIFATMA",
        team_side="home",
        pitch_size=[100.0, 50.0],
        player_id=3568,
        jersey=1,
        outcome=False,
        related_event_id=MISSING_INT,
        _xt=-1.0,
        body_part="unspecified",
        possession_type="unspecified",
        set_piece="unspecified",
        outcome_str="miss",
        first_touch=False,
    ),
    4: ShotEvent(
        event_id=4,
        period_id=2,
        minutes=1,
        seconds=16.08,
        datetime=pd.to_datetime("2019-02-21T03:30:10.000", utc=True),
        start_x=20.0,
        start_y=-5.0,
        team_id="FIFATMA",
        team_side="home",
        pitch_size=[100.0, 50.0],
        player_id=3568,
        jersey=1,
        outcome=True,
        related_event_id=MISSING_INT,
        _xt=-1.0,
        body_part="unspecified",
        possession_type="unspecified",
        set_piece="unspecified",
        outcome_str="goal",
        first_touch=False,
    ),
    5: ShotEvent(
        event_id=5,
        period_id=2,
        minutes=1,
        seconds=16.08,
        datetime=pd.to_datetime("2019-02-21T03:30:10.000", utc=True),
        start_x=20.0,
        start_y=-5.0,
        team_id="FIFATMA",
        team_side="home",
        pitch_size=[100.0, 50.0],
        player_id=3568,
        jersey=1,
        outcome=True,
        related_event_id=MISSING_INT,
        _xt=-1.0,
        body_part="unspecified",
        possession_type="unspecified",
        set_piece="unspecified",
        outcome_str="goal",
        first_touch=False,
    ),
}
SHOT_EVENTS_METRICA = create_event_attributes_dataframe(SHOT_INSTANCES_METRICA)

DRIBBLE_INSTANCES_METRICA = {
    2: DribbleEvent(
        event_id=2,
        period_id=2,
        minutes=1,
        seconds=15.08,
        datetime=pd.to_datetime("2019-02-21T03:30:09.000", utc=True),
        start_x=20.0,
        start_y=-5.0,
        team_id="FIFATMA",
        team_side="home",
        pitch_size=[100.0, 50.0],
        player_id=3568,
        jersey=1,
        outcome=True,
        body_part="unspecified",
        possession_type="unspecified",
        set_piece="unspecified",
        related_event_id=MISSING_INT,
        _xt=-1.0,
        duel_type="unspecified",
        with_opponent=False,
    )
}
DRIBBLE_EVENTS_METRICA = create_event_attributes_dataframe(DRIBBLE_INSTANCES_METRICA)

PASS_INSTANCES_METRICA = {
    1: PassEvent(
        event_id=1,
        period_id=1,
        minutes=1,
        seconds=4.22,
        datetime=pd.to_datetime("2019-02-21T03:30:08.000", utc=True),
        start_x=0.0,
        start_y=5.0,
        team_id="FIFATMB",
        team_side="away",
        pitch_size=[100.0, 50.0],
        player_id=3699,
        jersey=34,
        outcome=False,
        related_event_id=MISSING_INT,
        body_part="unspecified",
        possession_type="unspecified",
        set_piece="unspecified",
        _xt=-1.0,
        outcome_str="unsuccessful",
        end_x=-20.0,
        end_y=15.0,
        pass_type="unspecified",
    )
}
PASS_EVENTS_METRICA = create_event_attributes_dataframe(PASS_INSTANCES_METRICA)

MD_METRICA_TD = Metadata(
    game_id=9999,
    pitch_dimensions=[100.0, 50.0],
    periods_frames=pd.DataFrame(
        {
            "period_id": [1, 2, 3, 4, 5],
            "start_frame": [1, 4, MISSING_INT, MISSING_INT, MISSING_INT],
            "end_frame": [3, 6, MISSING_INT, MISSING_INT, MISSING_INT],
            "start_datetime_td": [
                pd.to_datetime("2019-02-21T03:30:07.000", utc=True),
                pd.to_datetime("2019-02-21T03:30:08.500", utc=True),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
            "end_datetime_td": [
                pd.to_datetime("2019-02-21T03:30:08.000", utc=True),
                pd.to_datetime("2019-02-21T03:30:09.500", utc=True),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
        }
    ),
    frame_rate=2,
    home_team_id="FIFATMA",
    home_team_name="Team A",
    home_players=pd.DataFrame(
        {
            "id": [3578, 3568],
            "full_name": ["Player 11", "Player 1"],
            "formation_place": [0, 1],
            "position": ["goalkeeper", "defender"],
            "starter": [True, True],
            "shirt_num": [11, 1],
            "start_frame": [MISSING_INT, MISSING_INT],
            "end_frame": [MISSING_INT, MISSING_INT],
        }
    ),
    home_formation="1100",
    home_score=0,
    away_team_id="FIFATMB",
    away_team_name="Team B",
    away_players=pd.DataFrame(
        {
            "id": [3699, 3700],
            "full_name": ["Player 34", "Player 35"],
            "formation_place": [3, 1],
            "position": ["forward", "defender"],
            "starter": [True, False],
            "shirt_num": [34, 35],
            "start_frame": [MISSING_INT, MISSING_INT],
            "end_frame": [MISSING_INT, MISSING_INT],
        }
    ),
    away_formation="0001",
    away_score=2,
    country="",
    periods_changed_playing_direction=[],
)


MD_METRICA_ED = Metadata(
    game_id=9999,
    pitch_dimensions=[100.0, 50.0],
    periods_frames=pd.DataFrame(
        {
            "period_id": [1, 2, 3, 4, 5],
            "start_frame": [1, 4, MISSING_INT, MISSING_INT, MISSING_INT],
            "end_frame": [3, 6, MISSING_INT, MISSING_INT, MISSING_INT],
            "start_datetime_ed": [
                pd.to_datetime("2019-02-21T03:30:07.000", utc=True),
                pd.to_datetime("2019-02-21T03:30:08.500", utc=True),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
            "end_datetime_ed": [
                pd.to_datetime("2019-02-21T03:30:08.000", utc=True),
                pd.to_datetime("2019-02-21T03:30:09.500", utc=True),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
        }
    ),
    frame_rate=2,
    home_team_id="FIFATMA",
    home_team_name="Team A",
    home_players=pd.DataFrame(
        {
            "id": [3578, 3568],
            "full_name": ["Player 11", "Player 1"],
            "formation_place": [0, 1],
            "position": ["goalkeeper", "defender"],
            "starter": [True, True],
            "shirt_num": [11, 1],
            "start_frame": [MISSING_INT, MISSING_INT],
            "end_frame": [MISSING_INT, MISSING_INT],
        }
    ),
    home_formation="1100",
    home_score=0,
    away_team_id="FIFATMB",
    away_team_name="Team B",
    away_players=pd.DataFrame(
        {
            "id": [3699, 3700],
            "full_name": ["Player 34", "Player 35"],
            "formation_place": [3, 1],
            "position": ["forward", "defender"],
            "starter": [True, False],
            "shirt_num": [34, 35],
            "start_frame": [MISSING_INT, MISSING_INT],
            "end_frame": [MISSING_INT, MISSING_INT],
        }
    ),
    away_formation="0001",
    away_score=2,
    country="",
)

TD_CHANNELS_METRICA = pd.DataFrame(
    {
        "start": [1, 4],
        "end": [3, 6],
        "ids": [
            ["home_11", "home_1", "away_34"],
            ["home_1", "away_34", "away_35"],
        ],
    }
)

TD_INMOTIO = pd.DataFrame(
    {
        "frame": [1, 2, 3, 4, 5, 6],
        "ball_x": [0.0, 0.0, -1.0, np.nan, 0.0, 0.0],
        "ball_y": [0.0, 0.0, 1.0, np.nan, 0.0, 0.0],
        "ball_z": [0.0, 0.0, 0.0, np.nan, 0.0, 0.0],
        "ball_status": ["dead", "alive", "alive", None, "alive", "alive"],
        "team_possession": [None, None, None, None, None, None],
        "home_1_x": [-46.9, -45.9, -44.9, np.nan, 39.0, 39.0],
        "home_1_y": [0.8, -0.2, -1.2, np.nan, 1.5, 2.5],
        "home_2_x": [-19.0, -20.0, -21.0, np.nan, 23.3, 23.3],
        "home_2_y": [-6.0, -5.0, -6.0, np.nan, 6.9, 6.9],
        "away_1_x": [40.0, 39.0, 38.0, np.nan, -45.9, -44.9],
        "away_1_y": [0.5, 1.5, 2.5, np.nan, -0.2, -1.2],
        "away_2_x": [23.3, 23.3, 25.3, np.nan, -20.0, np.nan],
        "away_2_y": [5.9, 6.9, 5.9, np.nan, -5.0, np.nan],
        "datetime": pd.to_datetime(
            [
                "2023-01-01T20:00:00.000",
                "2023-01-01T20:00:00.000",
                "2023-01-01T20:00:00.040",
                "2023-01-01T20:00:00.080",
                "2023-01-01T20:00:00.120",
                "2023-01-01T20:00:00.160",
            ]
        ).tz_localize("Europe/Amsterdam"),
        "period_id": [MISSING_INT, 1, 1, MISSING_INT, 2, 2],
        "gametime_td": ["", "00:00", "00:00", "Break", "45:00", "45:00"],
    }
)
_downcast_tracking_data(TD_INMOTIO)

MD_INMOTIO = Metadata(
    game_id=9999,
    pitch_dimensions=[100.0, 50.0],
    periods_frames=pd.DataFrame(
        {
            "period_id": [1, 2, 3, 4, 5],
            "start_frame": [2, 5, MISSING_INT, MISSING_INT, MISSING_INT],
            "end_frame": [3, 6, MISSING_INT, MISSING_INT, MISSING_INT],
            "start_datetime_td": [
                pd.to_datetime("2023-01-01T20:00:00.000").tz_localize(
                    "Europe/Amsterdam"
                ),
                pd.to_datetime("2023-01-01T21:00:00.000").tz_localize(
                    "Europe/Amsterdam"
                ),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
            "end_datetime_td": [
                pd.to_datetime("2023-01-01T20:45:00.000").tz_localize(
                    "Europe/Amsterdam"
                ),
                pd.to_datetime("2023-01-01T21:45:00.0000").tz_localize(
                    "Europe/Amsterdam"
                ),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
        }
    ),
    frame_rate=25,
    home_team_id="T-0001",
    home_team_name="Team A",
    home_players=pd.DataFrame(
        {
            "id": [1, 2],
            "full_name": ["Player 1", "Player 2"],
            "shirt_num": [1, 2],
            "start_frame": [2, 2],
            "end_frame": [6, 6],
            "starter": [True, True],
            "position": ["goalkeeper", "unspecified"],
        }
    ),
    home_formation="",
    home_score=1,
    away_team_id="T-0002",
    away_team_name="Team B",
    away_players=pd.DataFrame(
        {
            "id": [3, 4],
            "full_name": ["Player 11", "Player 12"],
            "shirt_num": [1, 2],
            "start_frame": [2, 2],
            "end_frame": [6, 6],
            "starter": [True, True],
            "position": ["goalkeeper", "unspecified"],
        }
    ),
    away_formation="",
    away_score=1,
    country="",
    periods_changed_playing_direction=[2],
)

MD_INSTAT = Metadata(
    game_id=9999,
    pitch_dimensions=[np.nan, np.nan],
    periods_frames=pd.DataFrame(
        {
            "period_id": [1, 2, 3, 4, 5],
            "start_datetime_ed": [
                pd.to_datetime("2023-01-01 20:00:00").tz_localize("Europe/Amsterdam"),
                pd.to_datetime("2023-01-01 21:00:00").tz_localize("Europe/Amsterdam"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
            "end_datetime_ed": [
                pd.to_datetime("2023-01-01 20:45:00").tz_localize("Europe/Amsterdam"),
                pd.to_datetime("2023-01-01 21:45:00").tz_localize("Europe/Amsterdam"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
                pd.to_datetime("NaT"),
            ],
        }
    ),
    frame_rate=np.nan,
    home_team_id=1,
    home_team_name="Team A",
    home_players=pd.DataFrame(
        {
            "id": [1, 2],
            "full_name": ["Player 1", "Player 2"],
            "position": ["goalkeeper", "defender"],
            "starter": [True, True],
            "shirt_num": [1, 2],
        }
    ),
    home_formation="352",
    home_score=0,
    away_team_id=2,
    away_team_name="Team B",
    away_players=pd.DataFrame(
        {
            "id": [3, 4],
            "full_name": ["Player 11", "Player 12"],
            "position": ["goalkeeper", "unspecified"],
            "starter": [True, False],
            "shirt_num": [1, 2],
        }
    ),
    away_formation="442",
    away_score=2,
    country="Netherlands",
)

ED_INSTAT = EventData(
    {
        "event_id": [6, 7, 8, 9],
        "databallpy_event": ["pass", "pass", None, None],
        "action_type": [None] * 4,
        "action_result": [None] * 4,
        "action_bodypart": [None] * 4,
        "period_id": [1, 1, 1, 1],
        "minutes": [0, 0, 0, 0],
        "seconds": [5.37, 20.93, 23.64, 28.64],
        "player_id": [2, 1, 3, MISSING_INT],
        "team_id": [1, 1, 2, MISSING_INT],
        "is_successful": [False, True, pd.NA, pd.NA],
        "start_x": [0, 35.4, 35.5, np.nan],
        "start_y": [0, -18.0, -40.5, np.nan],
        "end_x": [-20.1, 40.5, np.nan, np.nan],
        "end_y": [43.0, -22.5, np.nan, np.nan],
        "datetime": [
            pd.to_datetime("2023-01-01 20:00:05.370").tz_localize("Europe/Amsterdam"),
            pd.to_datetime("2023-01-01 20:00:20.930").tz_localize("Europe/Amsterdam"),
            pd.to_datetime("2023-01-01 20:00:23.640").tz_localize("Europe/Amsterdam"),
            pd.to_datetime("2023-01-01 20:00:28.640").tz_localize("Europe/Amsterdam"),
        ],
        "original_event_id": [10107, 10110, 10111, 10112],
        "original_event": [
            "Attacking pass inaccurate",
            "Attacking pass accurate",
            "Challenge",
            "Challenge",
        ],
        "event_type_id": [1012, 1011, 2010, 2011],
        "player_name": ["Player 2", "Player 1", "Player 11", None],
    },
    provider="instat",
)
ED_INSTAT["is_successful"] = ED_INSTAT["is_successful"].astype("boolean")

RES_SIM_MAT = np.array(
    [
        [0.57920396, 0.57920396, 0.21739556, 0.56176306],
        [0.57984666, 0.57984666, 0.21688495, 0.56314942],
        [0.25, 0.25, 0.24775802, 0.39491859],
        [0.63486825, 0.63486825, 0.3621688, 0.60193588],
        [0.24986165, 0.24986165, 0.24792983, 0.39506437],
        [0.20523789, 0.20523789, 0.39300138, 0.45069861],
        [0.37932751, 0.37932751, 0.21891285, 0.4862895],
        [0.39330079, 0.39330079, 0.20493604, 0.49367201],
        [0.21890386, 0.21890386, 0.37932447, 0.48964095],
        [0.20638475, 0.20638475, 0.39183017, 0.37269406],
        [0.38252189, 0.38252189, 0.21561262, 0.33382869],
        [0.59188298, 0.59188298, 0.20478323, 0.51924347],
        [0.39716059, 0.39716059, 0.30070929, 0.35968392],
    ]
)

RES_SIM_MAT_MISSING_PLAYER = np.array(
    [
        [0.57920396, 0.57920396, 0.21739556, 0.74177792],
        [0.57984666, 0.57984666, 0.21688495, 0.7418784],
        [0.25, 0.25, 0.24775802, 0.49364823],
        [0.63486825, 0.63486825, 0.3621688, 0.65832152],
        [0.24986165, 0.24986165, 0.24792983, 0.49383046],
        [0.20523789, 0.20523789, 0.39300138, 0.49391635],
        [0.37932751, 0.37932751, 0.21891285, 0.49399892],
        [0.39330079, 0.39330079, 0.20493604, 0.49407831],
        [0.21890386, 0.21890386, 0.37932447, 0.49415463],
        [0.20638475, 0.20638475, 0.39183017, 0.494228],
        [0.38252189, 0.38252189, 0.21561262, 0.49429854],
        [0.59188298, 0.59188298, 0.20478323, 0.74269314],
        [0.39716059, 0.39716059, 0.30070929, 0.49429854],
    ]
)

RES_SIM_MAT_NO_PLAYER = np.array(
    [
        [0.57920396, 0.57920396, 0.21739556, 0.56176306],
        [0.57984666, 0.57984666, 0.21688495, 0.56314942],
        [0.25, 0.25, 0.24775802, 0.39491859],
        [0.63486825, 0.63486825, 0.3621688, 0.60193588],
        [0.24986165, 0.24986165, 0.24792983, 0.39506437],
        [0.20523789, 0.20523789, 0.39300138, 0.45069861],
        [0.37932751, 0.37932751, 0.21891285, 0.4862895],
        [0.39330079, 0.39330079, 0.20493604, 0.49367201],
        [0.21890386, 0.21890386, 0.37932447, 0.48964095],
        [0.20638475, 0.20638475, 0.39183017, 0.37269406],
        [0.38252189, 0.38252189, 0.21561262, 0.33382869],
        [0.59188298, 0.59188298, 0.20478323, 0.51924347],
        [0.39716059, 0.39716059, 0.30070929, 0.35968392],
    ]
)

MD_SCISPORTS = Metadata(
    game_id="some_id",
    pitch_dimensions=(106.0, 68.0),
    periods_frames=pd.DataFrame(
        {
            "period_id": [1, 2, 3, 4, 5],
            "start_datetime_ed": pd.to_datetime(
                [
                    "2023-01-01 00:00:00.7",
                    "2023-01-01 00:0:12.0",
                    "NaT",
                    "NaT",
                    "NaT",
                ]
            ).tz_localize("Europe/Amsterdam"),
            "end_datetime_ed": pd.to_datetime(
                [
                    "2023-01-01 00:0:09.3",
                    "2023-01-01 00:0:15.0",
                    "NaT",
                    "NaT",
                    "NaT",
                ]
            ).tz_localize("Europe/Amsterdam"),
        }
    ),
    frame_rate=MISSING_INT,
    home_team_id=100,
    home_team_name="Team 1",
    home_players=pd.DataFrame(
        {
            "id": [101, 102],
            "full_name": ["home player 1", "home player 2"],
            "formation_place": [3, 4],
            "position": ["defender", "defender"],
            "starter": [True, True],
            "shirt_num": [22, 4],
        }
    ),
    home_score=0,
    home_formation=None,
    away_team_id=200,
    away_team_name="Team 2",
    away_players=pd.DataFrame(
        {
            "id": [201, 203],
            "full_name": ["away player 1", "away player 2"],
            "formation_place": [7, 9],
            "position": ["defender", "forward"],
            "starter": [True, False],
            "shirt_num": [4, 17],
        }
    ),
    away_score=1,
    away_formation=None,
    country="Netherlands",
    periods_changed_playing_direction=None,
)

ED_SCISPORTS = EventData(
    {
        "event_id": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
        "databallpy_event": [
            None,
            None,
            None,
            None,
            None,
            "pass",
            "dribble",
            "pass",
            None,
            "pass",
            "shot",
            "shot",
            None,
            "tackle",
            "tackle",
        ],
        "action_type": [None] * 5
        + [
            "pass",
            "dribble",
            "cross",
            None,
            "pass",
            "shot",
            "shot_penalty",
            None,
            "tackle",
            "foul",
        ],
        "action_result": [None] * 5
        + [
            "success",
            "success",
            "fail",
            None,
            "success",
            "fail",
            "success",
            None,
            "success",
            "fail",
        ],
        "action_bodypart": [None] * 5
        + [
            "foot",
            "foot",
            "foot",
            None,
            "foot",
            "foot_right",
            "foot_left",
            None,
            "foot",
            "foot",
        ],
        "period_id": [1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
        "minutes": [0, 0, 0, 0, 0, 0, 0, 0, 0, 45, 45, 45, 45, 45, 45],
        "seconds": [0, 0, 0, 0, 0, 0.7, 3.4, 6.6, 9.3, 0.0, 0.1, 0.7, 1.5, 2.5, 3.0],
        "player_id": [
            MISSING_INT,
            MISSING_INT,
            101,
            102,
            201,
            101,
            102,
            102,
            MISSING_INT,
            203,
            201,
            201,
            MISSING_INT,
            101,
            101,
        ],
        "player_name": [
            "not_applicable",
            "not_applicable",
            "home player 1",
            "home player 2",
            "away player 1",
            "home player 1",
            "home player 2",
            "home player 2",
            "not_applicable",
            "away player 2",
            "away player 1",
            "away player 1",
            "not_applicable",
            "home player 1",
            "home player 1",
        ],
        "team_id": [
            100,
            200,
            100,
            100,
            200,
            100,
            100,
            100,
            200,
            200,
            200,
            200,
            200,
            100,
            100,
        ],
        "is_successful": [
            None,
            None,
            None,
            None,
            None,
            True,
            True,
            False,
            None,
            True,
            False,
            True,
            None,
            True,
            False,
        ],
        "start_x": [
            0.0,
            -0.0,
            0.0,
            0.0,
            -0.0,
            0.01,
            -17.68,
            24.01,
            0.0,
            4.03,
            -37.7,
            -42.5,
            -0.0,
            12.125,
            -6.3,
        ],
        "start_y": [
            0.0,
            -0.0,
            0.0,
            0.0,
            -0.0,
            -0.6,
            2.01,
            25.97,
            0.0,
            -1.9,
            32.5,
            -0.0,
            -0.0,
            28.83,
            14.28,
        ],
        "end_x": [0.0] * 5
        + [-17.68, 24.01, -35.1, 0.0, -37.7, -53.5, -53.5, 0.0, 12.125, -6.3],
        "end_y": [0.0] * 5
        + [2.01, 25.97, -20.8, 0.0, 32.5, -0.2, 3.5, 0.0, 28.83, 14.28],
        "datetime": pd.to_datetime(
            ["2023-01-01 00:00:00.0"] * 5
            + [
                "2023-01-01 00:00:00.7",
                "2023-01-01 00:00:03.4",
                "2023-01-01 00:00:06.6",
                "2023-01-01 00:00:09.3",
                "2023-01-01 00:00:12.0",
                "2023-01-01 00:00:12.1",
                "2023-01-01 00:00:12.7",
                "2023-01-01 00:00:13.5",
                "2023-01-01 00:00:14.5",
                "2023-01-01 00:00:15.0",
            ]
        ).tz_localize("Europe/Amsterdam"),
        "original_event_id": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
        "original_event": ["formation"] * 2
        + ["position"] * 3
        + [
            "pass",
            "dribble",
            "cross",
            "period",
            "pass",
            "shot",
            "shot",
            "period",
            "defensive_duel",
            "foul",
        ],
    },
    provider="scisports",
)
ED_SCISPORTS["is_successful"] = ED_SCISPORTS["is_successful"].astype("boolean")
ED_SCISPORTS["team_name"] = ED_SCISPORTS["team_id"].map({100: "Team 1", 200: "Team 2"})


SPORTEC_METADATA_TD = Metadata(
    game_id="Match-1",
    pitch_dimensions=[105.0, 68.0],
    periods_frames=pd.DataFrame(
        {
            "period_id": [1, 2, 3, 4, 5],
            "start_frame": [10000, 100000] + [MISSING_INT] * 3,
            "end_frame": [10002, 100002] + [MISSING_INT] * 3,
            "start_datetime_td": pd.to_datetime(
                ["2022-11-11 17:31:12.360000+0000", "2022-11-11 18:33:12.360000+0000"]
                + ["NaT"] * 3,
                utc=True,
            ),
            "end_datetime_td": pd.to_datetime(
                ["2022-11-11 17:31:14.360000+0000", "2022-11-11 18:33:14.360000+0000"]
                + ["NaT"] * 3,
                utc=True,
            ),
        }
    ),
    home_team_id="Team1",
    home_team_name="TeamA",
    home_players=pd.DataFrame(
        {
            "id": ["A-1", "A-3", "A-5"],
            "full_name": ["Adam Bodzek", "Rouwen Hennings", "Raphael Wolf"],
            "shirt_num": [13, 28, 1],
            "position": ["unspecified", "forward", "unspecified"],
            "start_frame": [MISSING_INT] * 3,
            "end_frame": [MISSING_INT] * 3,
            "starter": [False, True, False],
        }
    ),
    home_score=1,
    home_formation="442",
    away_team_id="Team2",
    away_team_name="TeamB",
    away_players=pd.DataFrame(
        {
            "id": ["B-1", "B-2", "B-3"],
            "full_name": ["Mike Wunderlich", "Andreas Luthe", "Kevin Kraus"],
            "shirt_num": [28, 1, 5],
            "position": ["midfielder", "goalkeeper", "defender"],
            "start_frame": [MISSING_INT] * 3,
            "end_frame": [MISSING_INT] * 3,
            "starter": [True, True, False],
        }
    ),
    away_score=2,
    away_formation="4231",
    country="Germany",
    frame_rate=1,
    periods_changed_playing_direction=[1],
)
SPORTEC_METADATA_TD.periods_frames["start_datetime_td"] = pd.to_datetime(
    SPORTEC_METADATA_TD.periods_frames["start_datetime_td"]
).dt.tz_convert("Europe/Berlin")
SPORTEC_METADATA_TD.periods_frames["end_datetime_td"] = pd.to_datetime(
    SPORTEC_METADATA_TD.periods_frames["end_datetime_td"]
).dt.tz_convert("Europe/Berlin")


SPORTEC_METADATA_ED = SPORTEC_METADATA_TD.copy()
SPORTEC_METADATA_ED.periods_frames = pd.DataFrame(
    {
        "period_id": [1, 2, 3, 4, 5],
        "start_datetime_ed": pd.to_datetime(
            ["2022-11-11T18:31:12.000+01:00", "2022-11-11T19:31:09.000+01:00"]
            + ["NaT"] * 3,
            utc=True,
        ),
        "end_datetime_ed": pd.to_datetime(
            ["2022-11-11T18:37:36.200+01:00", "2022-11-11T20:10:18.500+01:00"]
            + ["NaT"] * 3,
            utc=True,
        ),
    }
)
SPORTEC_METADATA_ED.periods_frames["start_datetime_ed"] = pd.to_datetime(
    SPORTEC_METADATA_ED.periods_frames["start_datetime_ed"]
).dt.tz_convert("Europe/Berlin")
SPORTEC_METADATA_ED.periods_frames["end_datetime_ed"] = pd.to_datetime(
    SPORTEC_METADATA_ED.periods_frames["end_datetime_ed"]
).dt.tz_convert("Europe/Berlin")
SPORTEC_METADATA_ED.frame_rate = MISSING_INT

SPORTEC_EVENT_DATA = EventData(
    {
        "event_id": [0, 1, 2, 3, 4, 5],
        "databallpy_event": ["pass", "shot", "pass", None, "dribble", None],
        "action_type": ["pass", "shot", "pass", None, "take_on", None],
        "action_result": ["success", "fail", "success", None, "success", None],
        "action_bodypart": ["foot", "head", "foot", None, "foot", None],
        "period_id": [1, 1, 2, 2, 2, 2],
        "minutes": [0, 6, 45, 72, 83, 84],
        "seconds": [0, 24.2, 0, 26.5, 19.6, 9.5],
        "player_id": ["B-1", "B-3", "A-1", "A-3", "A-5", "B-2"],
        "player_name": [
            "Mike Wunderlich",
            "Kevin Kraus",
            "Adam Bodzek",
            "Rouwen Hennings",
            "Raphael Wolf",
            "Andreas Luthe",
        ],
        "team_id": ["Team2", "Team2", "Team1", "Team1", "Team1", "Team2"],
        "is_successful": [True, False, True, None, True, None],
        "start_x": np.array([52.5, 98.41, 52.5, 63.44, 15.19, 44.28]) - 52.5,
        "start_y": np.array([34.00, 36.55, 34.00, 40.54, 4.39, 12.24]) - 34.0,
        # completed passes end at the (source) position of the next event
        "end_x": [-(98.29 - 52.5), np.nan, 63.44 - 52.5, np.nan, np.nan, np.nan],
        "end_y": [-(38.61 - 34.0), np.nan, 40.54 - 34.0, np.nan, np.nan, np.nan],
        "datetime": [
            "2022-11-11T18:31:12.000+01:00",
            "2022-11-11T18:37:36.200+01:00",
            "2022-11-11T19:31:09.000+01:00",
            "2022-11-11T19:58:35.500+01:00",
            "2022-11-11T20:09:28.600+01:00",
            "2022-11-11T20:10:18.500+01:00",
        ],
        "original_event_id": [12, 13, 14, 15, 17, 18],
        "original_event": [
            "Pass",
            "SavedShot",
            "Pass",
            "ballcontactSucceeded",
            "dribbledAround",
            "OtherBallAction",
        ],
    },
    provider="sportec",
)
SPORTEC_EVENT_DATA["is_successful"] = SPORTEC_EVENT_DATA["is_successful"].astype(
    "boolean"
)

SPORTEC_EVENT_DATA["datetime"] = pd.to_datetime(
    SPORTEC_EVENT_DATA["datetime"]
).dt.tz_convert("Europe/Berlin")
SPORTEC_EVENT_DATA.loc[
    SPORTEC_EVENT_DATA["period_id"] == 1, ["start_x", "start_y"]
] *= -1
SPORTEC_EVENT_DATA["team_name"] = SPORTEC_EVENT_DATA["team_id"].map(
    {"Team1": "TeamA", "Team2": "TeamB"}
)

SPORTEC_DATABALLPY_EVENTS = {
    "shot_events": {
        1: ShotEvent(
            event_id=1,
            period_id=1,
            minutes=6,
            seconds=24.2,
            datetime=pd.to_datetime("2022-11-11T18:37:36.200+01:00").tz_convert(
                "Europe/Berlin"
            ),
            start_x=-45.91,
            start_y=-2.55,
            team_id="Team2",
            pitch_size=[105.0, 68.0],
            player_id="B-3",
            jersey=5,
            outcome=False,
            related_event_id=None,
            body_part="head",
            possession_type="free_kick",
            set_piece="no_set_piece",
            _xt=-1,
            outcome_str="miss_on_target",
            team_side="away",
        )
    },
    "pass_events": {
        0: PassEvent(
            event_id=0,
            period_id=1,
            minutes=0,
            seconds=0,
            datetime=pd.to_datetime("2022-11-11T18:31:12.000+01:00").tz_convert(
                "Europe/Berlin"
            ),
            start_x=0.0,
            start_y=0.0,
            team_id="Team2",
            team_side="away",
            pitch_size=[
                105.0,
                68.0,
            ],
            player_id="B-1",
            jersey=28,
            related_event_id=None,
            body_part="unspecified",
            possession_type="unspecified",
            set_piece="kick_off",
            _xt=-1,
            outcome=True,
            outcome_str="unspecified",
            end_x=np.nan,
            end_y=np.nan,
            pass_type="unspecified",
            receiver_player_id="B-3",
        ),
        2: PassEvent(
            event_id=2,
            period_id=2,
            minutes=45,
            seconds=0.0,
            datetime=pd.to_datetime("2022-11-11T19:31:09.000+01:00").tz_convert(
                "Europe/Berlin"
            ),
            start_x=0.0,
            start_y=0.0,
            team_id="Team1",
            team_side="home",
            pitch_size=[
                105.0,
                68.0,
            ],
            player_id="A-1",
            jersey=13,
            related_event_id=None,
            body_part="unspecified",
            possession_type="unspecified",
            set_piece="kick_off",
            _xt=-1,
            outcome=True,
            outcome_str="unspecified",
            end_x=np.nan,
            end_y=np.nan,
            pass_type="unspecified",
            receiver_player_id="A-5",
        ),
    },
    "dribble_events": {
        4: DribbleEvent(
            event_id=4,
            period_id=2,
            minutes=83,
            seconds=19.6,
            datetime=pd.to_datetime("2022-11-11T20:09:28.600+01:00").tz_convert(
                "Europe/Berlin"
            ),
            start_x=15.19 - 52.5,
            start_y=4.39 - 34.0,
            team_id="Team1",
            team_side="home",
            pitch_size=[
                105.0,
                68.0,
            ],
            player_id="A-5",
            jersey=1,
            outcome=True,
            related_event_id=None,
            body_part="foot",
            possession_type="open_play",
            set_piece="no_set_piece",
            _xt=-1,
            duel_type="unspecified",
            with_opponent=True,
        )
    },
}
SPORTEC_SHOT_EVENTS = create_event_attributes_dataframe(
    SPORTEC_DATABALLPY_EVENTS["shot_events"]
)
SPORTEC_PASS_EVENTS = create_event_attributes_dataframe(
    SPORTEC_DATABALLPY_EVENTS["pass_events"]
)
SPORTEC_DRIBBLE_EVENTS = create_event_attributes_dataframe(
    SPORTEC_DATABALLPY_EVENTS["dribble_events"]
)


TRACAB_SPORTEC_XML_TD = pd.DataFrame(
    {
        "frame": [10000, 10001, 10002, 100000, 100001, 100002],
        "ball_x": [0.8, 1.8, 2.8, -0.8, 1.8, -13.82],
        "ball_y": [-0.1, -0.3, 2.1, 1.0, 1.3, 2.5],
        "ball_z": [0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
        "ball_status": ["alive", "alive", "dead", "alive", "dead", "dead"],
        "team_possession": ["home", "away", "home", "away", "away", "home"],
        "datetime": [
            "2022-11-11 17:31:12.360000+0000",
            "2022-11-11 17:31:13.360000+0000",
            "2022-11-11 17:31:14.360000+0000",
            "2022-11-11 18:33:12.360000+0000",
            "2022-11-11 18:33:13.360000+0000",
            "2022-11-11 18:33:14.360000+0000",
        ],
        "home_13_x": [-5.1, -5.2, -6.3, -5.4, -12.2, -8.3],
        "home_13_y": [8.2, -3.3, 8.1, -8.8, -22.2, -0.8],
        "away_5_x": [5.4, 15.2, 15.1, np.nan, np.nan, np.nan],
        "away_5_y": [-12.1, -18.1, -20.3, np.nan, np.nan, np.nan],
        "away_1_x": [np.nan, np.nan, np.nan, 52.0, 50.1, 33.2],
        "period_id": [1, 1, 1, 2, 2, 2],
        "away_1_y": [np.nan, np.nan, np.nan, -8.1, -4.8, -18.8],
        "gametime_td": ["00:00", "00:01", "00:02", "45:00", "45:01", "45:02"],
    }
)
TRACAB_SPORTEC_XML_TD["datetime"] = pd.to_datetime(
    TRACAB_SPORTEC_XML_TD["datetime"]
).dt.tz_convert("Europe/Berlin")
_downcast_tracking_data(TRACAB_SPORTEC_XML_TD)

MD_STATSBOMB = Metadata(
    game_id=1001,
    pitch_dimensions=(105.0, 68.0),
    periods_frames=pd.DataFrame(
        {
            "period_id": [1, 2, 3, 4, 5],
            "start_datetime_ed": [
                pd.to_datetime("2020-01-01 22:15:00+00:00"),
                pd.to_datetime("2020-01-01 23:15:00+00:00"),
                pd.NaT,
                pd.NaT,
                pd.NaT,
            ],
            "end_datetime_ed": [
                pd.to_datetime("2020-01-01 23:00:00+00:00"),
                pd.to_datetime("2020-01-02 00:00:00+00:00"),
                pd.NaT,
                pd.NaT,
                pd.NaT,
            ],
        }
    ),
    frame_rate=MISSING_INT,
    home_team_id=1,
    home_team_name="Home Team",
    home_players=pd.DataFrame(
        {
            "id": [118, 122, 113],
            "full_name": [
                "Home Player 18",
                "Home Player 22",
                "Home Player 13",
            ],
            "formation_place": [6, 10, MISSING_INT],
            "position": ["defender", "midfielder", "unspecified"],
            "starter": [True, False, False],
            "shirt_num": [18, 22, 13],
        }
    ),
    home_score=3,
    home_formation="442",
    away_team_id=2,
    away_team_name="Away Team",
    away_players=pd.DataFrame(
        {
            "id": [218, 223, 215],
            "full_name": [
                "Away Player 18",
                "Away Player 23",
                "Away Player 15",
            ],
            "formation_place": [16, 16, MISSING_INT],
            "position": ["midfielder", "midfielder", "unspecified"],
            "starter": [False, True, False],
            "shirt_num": [18, 23, 15],
        }
    ),
    away_score=0,
    away_formation="451",
    country="Test Country",
)

ED_STATSBOMB = EventData(
    {
        "event_id": [0, 1, 2, 3, 4],
        "databallpy_event": ["pass", None, "shot", "dribble", "pass"],
        "action_type": [
            "corner_crossed",
            "dribble",
            "shot",
            "take_on",
            "corner_crossed",
        ],
        "action_result": ["fail", "success", "fail", "fail", "fail"],
        "action_bodypart": ["foot_left", "foot", "foot_left", "foot", "foot_left"],
        "period_id": [1, 1, 1, 1, 1],
        "minutes": [0, 1, 5, 8, 0],
        "seconds": [5.5, 15.25, 20.5, 30.25, 5.5],
        "player_id": [118, 118, 118, 223, 118],
        "player_name": [
            "Home Player 18",
            "Home Player 18",
            "Home Player 18",
            "Away Player 23",
            "Home Player 18",
        ],
        "team_id": [1, 1, 1, 2, 2],
        "is_successful": [False, None, False, False, False],
        # computed like the parser to round the same in the game comparison
        "start_x": [
            (30.5 - 0.05) * 0.875 - 52.5,
            (55.0 - 0.05) * 0.875 - 52.5,
            (114.0 - 0.05) * 0.875 - 52.5,
            -((90.0 - 0.05) * 0.875 - 52.5),
            -((30.5 - 0.05) * 0.875 - 52.5),
        ],
        "start_y": [
            34.0 - (10.2 - 0.05) * 0.85,
            34.0 - (5.0 - 0.05) * 0.85,
            34.0 - (28.0 - 0.05) * 0.85,
            -(34.0 - (26.0 - 0.05) * 0.85),
            -(34.0 - (10.2 - 0.05) * 0.85),
        ],
        "end_x": [
            (85.0 - 0.05) * 0.875 - 52.5,
            (53.0 - 0.05) * 0.875 - 52.5,
            (120.0 - 0.05) * 0.875 - 52.5,
            np.nan,
            -((85.0 - 0.05) * 0.875 - 52.5),
        ],
        "end_y": [
            34.0 - (20.0 - 0.05) * 0.85,
            34.0 - (8.0 - 0.05) * 0.85,
            34.0 - (45.0 - 0.05) * 0.85,
            np.nan,
            -(34.0 - (20.0 - 0.05) * 0.85),
        ],
        "datetime": [
            pd.to_datetime("2020-01-01 22:15:05.500+00:00"),
            pd.to_datetime("2020-01-01 22:16:15.250+00:00"),
            pd.to_datetime("2020-01-01 22:20:20.500+00:00"),
            pd.to_datetime("2020-01-01 22:23:30.250+00:00"),
            pd.to_datetime("2020-01-01 22:15:05.500+00:00"),
        ],
        "original_event": ["pass", "carry", "shot", "dribble", "pass"],
        "original_event_id": [
            "9be4bcfc-49b6-4a08-b2e6-cc3ababced20",
            "6b4cb242-4a23-4596-a217-beaddbc496cb",
            "c6f87718-6d76-407e-881e-d162ae2eb154",
            "5790f82e-c1d3-4cff-aa3a-f4d46b0a18e8",
            "9be4bcfc-49b6-4a08-b2e6-cc3ababced20",
        ],
        "original_outcome": ["Incomplete", None, "Off T", "Incomplete", "Incomplete"],
        "team_name": [
            "Home Team",
            "Home Team",
            "Home Team",
            "Away Team",
            "Away Team",
        ],
    },
    provider="statsbomb",
)
ED_STATSBOMB["is_successful"] = ED_STATSBOMB["is_successful"].astype("boolean")

SHOT_INSTANCES_STATSBOMB = {
    2: ShotEvent(
        event_id=2,
        period_id=1,
        minutes=5,
        seconds=20.5,
        datetime=pd.to_datetime("2020-01-01 22:20:20.500+0000", utc=True),
        start_x=47.20625,
        start_y=10.2425,
        team_id=1,
        team_side="home",
        pitch_size=[105.0, 68.0],
        player_id=118,
        jersey=18,
        outcome=False,
        related_event_id=["7f150524-34b9-45df-9e77-69b10f4205b4"],
        body_part="left_foot",
        possession_type="open_play",
        set_piece="no_set_piece",
        _xt=-1,
        outcome_str="miss_off_target",
    )
}
SHOT_EVENTS_STATSBOMB = create_event_attributes_dataframe(SHOT_INSTANCES_STATSBOMB)


PASS_INSTANCES_STATSBOMB = {
    0: PassEvent(
        event_id=0,
        period_id=1,
        minutes=0,
        seconds=5.5,
        datetime=pd.to_datetime("2020-01-01 22:15:05.500+0000", utc=True),
        start_x=-25.85625,
        start_y=25.3725,
        team_id=1,
        team_side="home",
        pitch_size=[105.0, 68.0],
        player_id=118,
        jersey=18,
        outcome=False,
        related_event_id=["ec66a787-95e7-41d1-b731-af10506bf2ef"],
        body_part="left_foot",
        possession_type="corner_kick",
        set_piece="corner_kick",
        _xt=-1,
        outcome_str="unspecified",
        end_x=21.83125,
        end_y=17.0425,
        pass_type="through_ball",
        receiver_player_id=109,
    ),
    4: PassEvent(
        event_id=4,
        period_id=1,
        minutes=0,
        seconds=5.5,
        datetime=pd.to_datetime("2020-01-01 22:15:05.500+0000", utc=True),
        start_x=25.85625,
        start_y=-25.3725,
        team_id=2,
        team_side="away",
        pitch_size=[105.0, 68.0],
        player_id=118,
        jersey=18,
        outcome=False,
        related_event_id=["ec66a787-95e7-41d1-b731-af10506bf2ef"],
        body_part="left_foot",
        possession_type="corner_kick",
        set_piece="corner_kick",
        _xt=-1,
        outcome_str="unspecified",
        end_x=-21.83125,
        end_y=-17.0425,
        pass_type="through_ball",
        receiver_player_id=109,
    ),
}
PASS_EVENTS_STATSBOMB = create_event_attributes_dataframe(PASS_INSTANCES_STATSBOMB)

DRIBBLE_INSTANCES_STATSBOMB = {
    3: DribbleEvent(
        event_id=3,
        period_id=1,
        minutes=8,
        seconds=30.25,
        datetime=pd.to_datetime("2020-01-01 22:23:30.250+0000", utc=True),
        start_x=-((90.0 - 0.05) * 0.875 - 52.5),
        start_y=-11.9425,
        team_id=2,
        team_side="away",
        pitch_size=[105.0, 68.0],
        player_id=223,
        jersey=23,
        outcome=False,
        related_event_id=["8e81973e-0bec-47b0-b898-d190f9ebdacc"],
        body_part="unspecified",
        possession_type="unspecified",
        set_piece="unspecified",
        _xt=-1,
        duel_type="unspecified",
        with_opponent=None,
    )
}
DRIBBLE_EVENTS_STATSBOMB = create_event_attributes_dataframe(DRIBBLE_INSTANCES_STATSBOMB)
