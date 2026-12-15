import copy

import pandas as pd


class FreezeFrameData(pd.DataFrame):
    """This is the freeze frame data class. It contains the locations of the players
    that are visible at the moment of an event, like the StatsBomb 360 data. Every row
    is one event that has a freeze frame, indexed by the ``event_id`` of the event
    data, so it can be joined directly with the event data.

    The columns follow the wide format of the tracking data, in meters with the home
    team playing from left to right:

    - ``ball_x`` and ``ball_y``: the start location of the event, since freeze
      frames have no ball location.
    - the actor of the event and the goalkeepers get their own column id, for
      instance ``home_7_x`` and ``home_7_y``. The goalkeeper is the goalkeeper of the
      team at the moment of the event in the lineup. A keeper only gets a column id
      when exactly one player of that team is flagged as keeper and that player is
      not the actor; otherwise the flagged keepers are anonymous. The actor gets its
      column id first, so an actor that is also a keeper keeps the column id of the
      actor.
    - the identity of the other players is unknown. They are stored in the
      anonymous columns ``home_u1_x`` to ``home_u11_y`` and ``away_u1_x`` to
      ``away_u11_y``, ordered by their distance to the ball, so ``home_u1`` is the
      closest anonymous home player to the ball. For events without a location
      they keep the order of the provider. When more than 11 players of a team are
      anonymous, only the 11 closest to the ball are kept, with a warning.
    - missing coordinates, for instance of players that are not in the freeze
      frame, are NaN.
    - ``visible_area``: the polygon of the area that was visible on camera, as a
      list of [x, y] points.

    Freeze frames are single moments, so there are no velocities or accelerations and
    the time series features of the tracking data do not apply.

    Args:
        freeze_frame_data (pd.DataFrame): freeze frame data of the game
        provider (str): provider of the freeze frame data
    """

    def __init__(self, *args, provider: str = "unspecified", **kwargs):
        super().__init__(*args, **kwargs)
        self._provider = provider

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_provider"] = self._provider
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._provider = state.get("_provider", "unspecified")

    @property
    def _constructor(self):
        def wrapper(*args, provider=self.provider, **kwargs):
            return FreezeFrameData(*args, provider=provider, **kwargs)

        return wrapper

    def copy(self, deep: bool = True) -> "FreezeFrameData":
        """Make a copy of the freeze frame data.

        Args:
            deep (bool, optional): whether to copy the data, including the
                visible area polygons, or only the references. Defaults to True.

        Returns:
            FreezeFrameData: the copied freeze frame data
        """
        copied = super().copy(deep=deep)
        if deep and "visible_area" in copied.columns:
            # the polygons are lists, which a deep copy of pandas does not copy
            copied["visible_area"] = copied["visible_area"].map(copy.deepcopy)
        return copied

    @property
    def provider(self):
        return self._provider

    @provider.setter
    def provider(self, _):
        raise AttributeError("Cannot set provider attribute of freeze frame data")
