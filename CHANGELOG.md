# Changelog

## Version 0.8
### V0.8.2
- Added native support for Wyscout event data, of version 2 (like the open data) and version 3 of the Wyscout API: `get_game(event_data_loc=..., event_match_loc=..., event_data_provider="wyscout")` and `load_wyscout_event_data()`. The events are mapped to SPADL like socceraction does. Players without a shirt number (the open data has none) get made-up shirt numbers, counting down from 59. Since the Wyscout grid is not proportional to a real pitch (the goal is 12% of the width, for instance), the locations are mapped to meters zone by zone between the pitch markings, as kloppy does
- Added the Wyscout open data (Pappalardo et al., 2019): `get_open_game(provider="wyscout", game_id=...)` loads one of the 1,941 matches and `get_wyscout_open_match_ids()` lists them
- The xT models are now made from the Wyscout open data instead of a private dataset, so anyone can reproduce them with the [xT notebook](https://databallpy.readthedocs.io/en/latest/features/xt_models.html). The notebook loads the games with `get_open_game()`, adds a failed carry after every successful ball move after which the opponent has the ball (the receiver lost it, mostly in a duel), uses the xG model of databallpy for the chance of a goal from a shot and solves the model until it converges. The throw in model is the measured chance of a goal within 5 actions, and the fixed xT of penalties, corners, goal kicks and kick offs (now in `databallpy/models/set_piece_xT.json`) are measured on the same data. The xT notebook shows the transition matrix in an interactive figure
- The xG models are now made from the Wyscout open data instead of a private dataset, so anyone can reproduce them with the rewritten [xG notebook](https://databallpy.readthedocs.io/en/latest/features/simple_xg_models.html). The models keep the same form (a logistic regression on the distance and the angle to the goal for shots with the foot, headers and direct free kicks), and the xG of a penalty is now the conversion rate in the same data, stored in `databallpy/models/xg_params.json` (`xg_penalty`) instead of a fixed 0.79
- Added `home_oriented`, `away_oriented`, and `out_of_possession_oriented` playing directions to `Game.get_frames()` and `Game.get_event_frame()`, alongside the existing `possession_oriented`; `team_oriented` is now deprecated in favour of `home_oriented`
- Deprecated InStat event data (`load_instat_event_data` and `get_game(event_data_provider="instat")`), since InStat Football has been merged into Hudl Wyscout. It will be removed in version 0.10.0 and has no SPADL support
- Fixed `Game.save_game()` crashing on id columns mixing string and integer/float values (e.g. Opta MA13/MA2 opaque alphanumeric player IDs alongside legacy numeric or missing-value IDs)
- Added a `turning_penalty` argument to `TTIConstraint` to choose the time to intercept estimate: `"shaw"` (Laurie Shaw's approximation) or `"pleuler"` (Devin Pleuler's modification, which adds a turning term).
- Added support for pandas 3 (pandas 2.1+ remains supported, pandas 3 requires python >= 3.11); datetime columns of `Game` objects are now always stored in nanoseconds, so dtypes are the same on pandas 2 and 3, and games saved with either version can be loaded with the other
- `TrackingData.add_dangerous_accessible_space()` warns on pandas 3, since accessible-space currently ignores offside players there
- Deprecated the `databallpy_event` column of the event and tracking data in favour of the SPADL columns `action_type`, `action_result` and `action_bodypart`; accessing it now warns and it will be removed in version 0.11.0. Internally (synchronisation, possession, visualisation, `game.shots_df`/`passes_df`/`dribbles_df`) the events are now derived from the SPADL columns, falling back on `databallpy_event` for event data without SPADL (InStat). As a result, carries (SPADL `dribble`) are now treated as dribbles next to take-ons, and own goals are recognised by the `owngoal` action result
- Synchronisation now syncs all SPADL action types (e.g. crosses, set pieces, interceptions, clearances and keeper actions) instead of only passes, shots, dribbles and tackles; fouls and non actions are not synced. The default cost function depends on the moment the action describes: release actions (passes incl. crosses, set pieces and goal kicks, clearances and bad touches) and shots are synced to the moment the ball leaves the player, arrival actions (dribbles, take ons, interceptions and keeper actions) to the moment the ball arrives at the player with the new `base_arrival_cost_function` (ball deceleration and decreasing player-ball distance), and tackles and own goals use the general cost function. `cost_functions` can now also be keyed by action type, which has priority over the databallpy event. Synchronisation also adds the `action_type` column to the tracking data
- Added an `action_types` argument to `EventData.to_video_analysis_xml()` and changed the default `code_column` to `"action_type"`; the `databallpy_events` argument is deprecated
- `get_saved_game()` derives a coarse `action_type` (pass, shot, take_on, tackle) from `databallpy_event` for games saved before the SPADL columns were introduced
- The `events` argument of `plot_events()`, `plot_tracking_data()` and `save_tracking_video()` now also accepts SPADL action types (e.g. `"clearance"`, `"cross"`) next to databallpy events
- `get_game()`, `get_open_game()` and `get_game_from_kloppy()` now add the carries (SPADL `dribble`) between consecutive actions of the same team as events to the event data (`original_event` `"carry"`), so they are also synchronised and visualised. All `event_id`s are renumbered in time order (also in `pass_events`, `shot_events` and `dribble_events`), and `to_spadl()` links the carries to their `event_id`. Saved and cached games are not changed
- Ball recoveries (Opta, SciSports, Metrica and kloppy) are now SPADL `non_action`s instead of dribbles to the next action, as in socceraction. The carry around a recovery runs from the end of the previous action to the start of the next action and is placed after the recovery in the event data
- `to_spadl()` sets the missing end location of actions that move the ball (passes, shots, bad touches and keeper punches, e.g. Sportec failed passes) to the start location of the next action, instead of to their own start location. This prevents carries from the passer to the receiver being added for providers without end locations. The event data itself is not changed
- Reduced the memory use of the Sportec/Tracab XML tracking data parser by freeing the parsed frames, a full game peaked at several GB and now fits in about 1 GB
- `Game.synchronise_tracking_and_event_data()` adds `tracking_start_x` and `tracking_start_y` to the event data: the ball location in the synced frame. `start_x`/`start_y` keep the location of the event data provider
- Deprecated the `ShotEvent`, `PassEvent` and `DribbleEvent` classes; the event data parsers no longer create them, and instantiating them now warns. They will be removed in version 0.11.0. The extra information of shots, passes and dribbles (e.g. `body_part`, `pass_type`, `y_target`) is stored in `Game.shot_extras`, `pass_extras` and `dribble_extras`, keyed by `event_id`. `game.shot_events`, `pass_events` and `dribble_events` are now computed by joining the event data with these extras, with the same columns as before
- Added an `xt` (expected threat) column to the event data, computed from the SPADL columns. xT and xG (`game.shot_events["xg"]`) are now computed vectorised from the SPADL columns (`databallpy.features.expected_values`). The shot distance, angle and xG are computed in the coordinates of the game instead of those of the event data provider, and shots with the `owngoal` action result get an xG of 0
- Passing `shot_events`, `pass_events` or `dribble_events` to `Game` is deprecated in favour of `shot_extras`, `pass_extras` and `dribble_extras`. `create_event_attributes_dataframe()` is deprecated. Selecting a synchronisation cost function by the databallpy event (e.g. `"pass"` for a `"cross"`) for event data with SPADL action types is deprecated, key `cost_functions` by the SPADL action type instead
- `Game.save_game()` saves the extras (`shot_extras.parquet` etc.) instead of the event dataframes; `get_saved_game()` still loads games saved with the event dataframes and adds the `xt` column when it is missing
- Added support for StatsBomb 360 data (by [jseiden12](https://github.com/jseiden12)): `get_game(..., event_360_loc=...)` and `load_statsbomb_360_data()` load the freeze frames in `game.freeze_frame_data`, with one row per event in the wide format of the tracking data. `Game.save_game()` saves them in `freeze_frame_data.parquet`
- Added the StatsBomb open data: `get_open_game(provider="statsbomb", game_id=...)` loads a game, including the 360 freeze frames if available, and `get_statsbomb_open_match_ids()` lists all available matches
- `get_game()` can load StatsBomb event data with the StatsBomb API, including the 360 freeze frames if available, with `event_game_id`, `event_competition_id` and `event_season_id` instead of file locations. It uses statsbombpy, an optional dependency: `pip install 'databallpy[statsbombpy]'`
- StatsBomb games with an unknown kick-off time or with players with the same shirt number can now be loaded, with a warning. Event data is now allowed from 1950 instead of 1975
- Fixed synchronisation of games where only a part of the tracking data is loaded (`frames`/`period_id`): the event datetimes are aligned on the period start in the metadata instead of on the first loaded tracking frame, and events after the last tracking frame are no longer forced onto the last frames
- Fixed the `datetime` of StatsBomb events in the second half, which was 45 minutes too late. Events in extra time and penalty shootouts still have no `datetime`, since the start of these periods is unknown
- The saved games in the docs are now open data (DFL and Metrica) with the SPADL columns, created with `docs/saved_games/create_saved_games.py`
- Fixed the colors of `save_tracking_video()` and `plot_tracking_data()` with a (partly) transparent `overlay_cmap`: the pitch behind the heatmap is now white instead of the first color of the colormap
- Replaced `inplace=True` in pandas methods, which is deprecated in pandas 4
- Fixed `TrackingData.add_dangerous_accessible_space()` raising a `KeyError` when called a second time, and assigning values to the wrong frames when the index of the tracking data is not 0..n-1
- Fixed `TrackingData.add_velocity()` and `add_acceleration()` on tracking data whose index does not start at 0 (e.g. `td[td["period_id"] == 2]`): the new columns were aligned by index label instead of by row, so values were shifted to the wrong frames or became NaN
- Fixed `TrackingData.filter_tracking_data()` silently skipping player columns: ids with an underscore (e.g. `home_1`) were never matched, so only the ball was filtered
- Fixed `TrackingData.add_individual_player_possession()` on tracking data whose index does not start at 0 (e.g. `td[td["period_id"] == 2]`): row positions were used as index labels, which raised a `KeyError` or used the ball positions of the wrong frames
- Added a test that runs every `TrackingData` method on a slice of a game and compares it with the same slice with a reset index

  
### V0.8.1 (11/08/2026)
- Fixed `sigmoid()` overflowing on float32 input by clipping the exponent relative to the dtype of the input

### V0.8.0 (10/08/2026)
- Added simulated annealing optimization algorithm for different objectives (by [amarshah1999](https://github.com/amarshah1999))
- Added support for opta/statsperform MA files
- Vectorised the Needleman-Wunsch dynamic program, speeding up the synchronisation of tracking and event data and removing float32 rounding drift that could misalign events in long batches
- Fixed `Game.get_column_ids()` skipping the frame filter when `idx=0`
- Fixed `Game.save_game()` mangling absolute Windows paths, which broke the open data cache
- Fixed `get_saved_game()` resolving its default `path` to the working directory at import time
- Fixed `Game.get_frames()` and `Game.get_event_frame()` raising a pandas `KeyError` instead of a `DataBallPyError` when no tracking data is loaded
- Sped up `TrackingData.add_team_possession()` by replacing the per-event scans of the event data with a single lookup table
- Added `period_id` and `frames` arguments to `get_game()` and the tracking data loaders to load only a part of the tracking data, and halved the memory usage of the tracking data by storing the coordinates as float32
- Load the xG parameters once at import instead of reading `xg_params.json` from disk for every `ShotEvent`
- Sped up pitch control by caching the constant grid, evaluating the player influence gaussian inline instead of constructing a scipy object per player per frame, and building the player ball distances as floats
- Added `player_columns` and `frame_columns` arguments to `TrackingData.to_long_format()` to limit the columns that are repeated per object, cutting the memory usage of `add_dangerous_accessible_space()`
- Removed the `TackleEvent` class; tackles remain available as `"tackle"` in the `databallpy_event` column of the event data
- Removed the deprecated `databallpy.features` free functions (`add_velocity`, `add_acceleration`, `filter_tracking_data`, `get_covered_distance`, `get_approximate_voronoi`, `get_pitch_control`, `get_pressure_on_player`, `add_team_possession`, `get_individual_player_possession`); use the equivalent `game.tracking_data.*` methods
- Removed the deprecated `Match` class and the `get_match()`, `get_open_match()` and `get_saved_match()` functions; use `Game`, `get_game()`, `get_open_game()` and `get_saved_game()`
- Removed the deprecated `game.tracking_data_provider` and `game.event_data_provider` properties; use `game.tracking_data.provider` and `game.event_data.provider`
- `game.frame_rate` is no longer deprecated and now delegates to `game.tracking_data.frame_rate` instead of caching the value at `Game` creation, so it stays correct when the tracking data is replaced

## Version 0.7
### V0.7.3 (14/04/2026)
- Added FIFA as an event data provider (by [Jiangyan Yang](https://github.com/ouyang1030))
- Fix in download open data from DFL
- Add support for Python 3.14
- Updated support for Pandera for new version of Python and Pandera
- Changed event unassinged error in sync to warning
- Changed default cache behaviour specific for system

### Version 0.7.2
- Small changes for better color selection in plot tracking data and save tracking video.
- Integration between `accessible-space` and `DataBallPy` thanks to [jonas-bischofberger](https://github.com/jonas-bischofberger)

### V0.7.1 (24/11/2025)
- Integration between Kloppy and Databallpy ([UnravelSports](https://github.com/UnravelSports) & [migvidal5](https://github.com/migvidal5))
- Allow for more null values in `Game`
- Loser rules regarding tz aware datetime columns in `TrackingData` and `EventData`
- Removed depricated functions `home_players_column_ids` and `away_players_column_ids`, please use `game.get_column_ids(team="home")` instead.

## Version 0.6

### V0.6.2 (15/10/2025)
- Fixed download links for loading in the open dataset from the DFL / Sportec

### V0.6.1 (4/7/2025)
- Made Country Nullabe in Game and Metadata.
- Added player alignment based on jersey numbers over name alignment.
- Added `allow_overwrite` kwarg for `Game.TrackingData.add_velocity` and `Game.TrackingData.add_acceleration` methods that default to `False`.
- Fixed typo in documentation
- Updated SciSports parser for v1.0 of the .json files (#301). 

### V0.6.0 (28/03/2025)

- Moved from function to an object oriented framework for all user-features and computations of game/match (special thanks to [DaanGro](https://github.com/DaanGro))
- Renamed the all classes and functions with `match` to `game` (to move away from the internal python `match` statement)
- Removed the function to save game/match objects to pickle, but created a more save way using parquet and json files
- Added functionality to export tracking data to long format.
- the `"ball_possession"` column in the tracking data (`game.tracking_data`) was renamed to `"team_posession"` to be more explicit that it is about a team possession and not an individual possession.

#### Breaking changes
We sincerely appologize for all the changes you have to make, but we feel this will make the package more robust and easier to use for future projects. Just to be clear, **all the functionality that was in 0.5.4, is still in 0.6.0**. However we made to changes that impacts users.
1) We renamed all functions with `match` in it to `game.` (e.g. `get_match` was changed to `get_game`). This was chosen since `match` is an internal python command, and we do not want to imply to overwrite that (by using something like `match = get_match()`). A deprecation warning is raised when you try to call it from the current version onwards, we strongly encourage to take this warning serious as we do plan to remove it shorlty.
2) If you used any of the features in databallpy (`get_velocity`, `get_approximate_voronoi`, `get_covered_distance`, etc.), you need to refactor your code. All functionality is still available in the package, but likely as a method on the `game.tracking_data` class, for instance: `game.tracking_data.add_velocity(...)`. Please view our documentation of version 0.6.0 to see how you can refactor your code (spoiler: you will need to use less arguments and less lines of code!)
3) Saved games/matches are only usable in the version in which you saved them up and untill version 0.5.4. For example, if you saved your match in version 0.5.2, you can only load it while using version 0.5.2. From version 0.6.0, you will be able to load your game using the `get_saved_game` as long as your version is greater or equal to 0.6.0.

## Version 0.5

### V0.5.4 (19/03/2025)

- Support for Python 3.13
- Added event id of StatsBomb in event data (by [jan-swiatek](https://github.com/jan-swiatek))
- Fixed bug in sportec tracking data parser.

### V0.5.3 (10/12/2024)

- Added StatsBomb event data as provider (by [DaanGro](https://github.com/DaanGro))
- Added json parser for tracab metadata (by [jan-swiatek](https://github.com/jan-swiatek))
- Made last batch from smart batches in synchronisation last longer to include all events
- Fixed bug in parsing tracab xml data
- Fixed bug in combining players info from tracking and event metadata

### V0.5.2 (15/11/2024)

- Added `match.get_column_ids` with filters for team, player positions and minimal minutes played filters.
- Added parser for DFL/Sportec Solutions event data
- Added parser for Tracab xml format, used by DFL and Sportec solutions
- Added integration for open data from DFL (open sourced by Bassek et al.)

#### Breaking changes
- From now on, `match.home_players_column_ids()` and `match.away_players_column_ids()` are depreciated and will be removed in V0.7.0. Please use `match.get_column_ids()` in future version.
- `get_open_match()` will now, by default, load in match `J03WMX` (1. FC Köln vs. FC Bayern München) instead of the anonimysed match from Metrica. To load in the metrica match, please parse `provider="metrica"` in the key word arguments.

### V0.5.1 (10/10/2024)

- Added support for numpy 2.x
- Fixed bug in calculating covered distances when no accelerations are present
- Fixed bug in rare cases where _filter_data does not work as expected and returns errors
- Fixed bug in match.add_tracking_data_features_to_shots, did not update properly after last release

### V0.5.0 (30/07/2024)

- Added event data parser for SciSports
- Added expected threat model from Karun Singh to on ball events
- Add function to add which team has ball possession based on the synchronised event data.
- Solved encoding bug for Windows
- Added function to obtain acceleration
- Improved standardization and performance of synchronisation
- Made save match clip more robust
- Added function to calculate covered distances in different velocity and acceleration zones
- Updated the documentation

## Version 0.4

### V0.4.3 (15/1/2024)

- Added simple expected goals (xG) model
- Added anonimisation function
- Added pitch control model
- Fixed minor bugs
- Added logging possibilities
- Refactor of file structure and folder naming

### V0.4.2 (27/10/2023)

- fixed bug in get_valid_gains (player possessions)
- Changed 'period' to 'period_id' in all tracking and event dataframes
- Solved bug with reading in timestamps for Opta
- Made get_opponents_in_passing_lane more robust.
- Made function to automatically check if the proposed start and end frames are reliable, adjusts it if this is not the case
- Fixed bug in normalize_playing_direction
- Added an offset to the alignment in datetimes between tracking and event data
- Added extra sanity checks for the ball status of the tracking data
- Set "smart" as default for synchronising the tracking and event data
- Added check if datetime of tracking and event data are not close enough
- Added extra tests for the code
- Added extra metadata to the Match object on which periods the player positions were normalized

### V0.4.1 (10/10/2023)

- Fixed bugs with reading in tracab data in special cases
- Fixed bus with reading in opta data in special cases
- Added tracking data passes features
- Added tracking data shot features
- optimized performance of processing data

### V0.4.0 (21/09/2023)

- Added databallpy_events to get a unified type of event data
- Added individual player possessions (Adrienko et al., 2016)
- Added pressure feature (Herrold et al., 2022)
- Added differentiate features with filters
- Optimized loading in tracab tracking data
- In quality checks, fixed some minor bugs.

# Version 0.3

### V0.3.0 (02/06/2023)
- Added way to save Match objects, and to load saved Match objects
- Fixed bug in opta event data, own goals are now parsed as seperate event type
- Added parser for Inmotio tracking data
- Added parser for Instat event data
- Added quality checks for the data, raises warning if quality is not good enough

## Version 0.2

### v0.2.0 (10/03/2023)

- Added parser for Metrica, including an open dataset
- Added functionality to synchronize tracking and event data
- Added functionality to plot events
- Fixed bug, now both tracking and event data are normalized in direction
- Fixed unexpected behaviour, all date related objects are now datetime objects

## Version 0.1

### v0.1.1 (10/02/2023)

- Hot fix to make documentation visible.

### v0.1.0 (10/02/2023)

- First version of `databallpy` with utilities! You can now read in data from tracab and opta and create short videos of the tracking data!

### v0.0.1 (24/01/2023)

- First release of `databallpy`!

- Added way to save Match objects, and to load saved Match objects
- Fixed bug in opta event data, own goals are now parsed as seperate event type
- Added parser for Inmotio tracking data
- Added parser for Instat event data
- Added quality checks for the data, raises warning if quality is not good enough

## Version 0.2

### v0.2.0 (10/03/2023)

- Added parser for Metrica, including an open dataset
- Added functionality to synchronize tracking and event data
- Added functionality to plot events
- Fixed bug, now both tracking and event data are normalized in direction
- Fixed unexpected behaviour, all date related objects are now datetime objects

## Version 0.1

### v0.1.1 (10/02/2023)

- Hot fix to make documentation visible.

### v0.1.0 (10/02/2023)

- First version of `databallpy` with utilities! You can now read in data from tracab and opta and create short videos of the tracking data!

### v0.0.1 (24/01/2023)

- First release of `databallpy`!
