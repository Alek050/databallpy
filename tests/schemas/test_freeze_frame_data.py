import unittest

import pandas as pd

from databallpy.schemas.freeze_frame_data import FreezeFrameData


class TestFreezeFrameData(unittest.TestCase):
    def setUp(self):
        self.freeze_frame_data = FreezeFrameData(
            {"ball_x": [1.0, 2.0], "home_u1_x": [3.0, float("nan")]},
            index=pd.Index([4, 7], name="event_id"),
            provider="statsbomb",
        )

    def test_freeze_frame_data_provider_default(self):
        self.assertEqual(FreezeFrameData().provider, "unspecified")

    def test_freeze_frame_data_provider_setter(self):
        with self.assertRaises(AttributeError):
            self.freeze_frame_data.provider = "new_provider"

    def test_freeze_frame_data_constructor(self):
        res = self.freeze_frame_data.loc[[7]]
        self.assertIsInstance(res, FreezeFrameData)
        self.assertEqual(res.provider, "statsbomb")
        self.assertEqual(res.index.name, "event_id")

    def test_state(self):
        state = self.freeze_frame_data.__getstate__()
        self.assertEqual(state["_provider"], "statsbomb")
        new_ffd = FreezeFrameData()
        new_ffd.__setstate__(state)
        self.assertEqual(new_ffd.provider, "statsbomb")
