import copy

import pandas as pd


class FreezeFrameData(pd.DataFrame):
    """This is the freeze frame data class. It contains the locations of the players
    that are visible at the moment of an event, like the StatsBomb 360 data. Every row
    is one event that has a freeze frame, indexed by the ``event_id`` of the event
    data, so it can be joined directly with the event data.

    The columns follow the wide format of the tracking data: ``ball_x`` and
    ``ball_y`` (the start location of the event), and an ``_x`` and ``_y`` column per
    player. The actor of the event and the goalkeepers get their own column id (for
    instance ``home_7``). The identity of the other players is unknown, they are
    stored in anonymous columns (``home_u1`` to ``home_u11`` and ``away_u1`` to
    ``away_u11``), ordered by their distance to the ball. Players that are not in view
    are NaN. The ``visible_area`` column holds the polygon of the area that was
    visible on camera, as a list of [x, y] points.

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
