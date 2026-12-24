import unittest

import numpy as np

from databallpy.features.motion_models import time_to_intercept

MOTION_MODELS = ["shaw", "pleuler", "fujimura_sugihara"]


def get_circle(position, velocity, time, alpha, max_velocity):
    """The center and radius of the reachable locations of Fujimura & Sugihara"""
    factor = (1 - np.exp(-alpha * time)) / alpha
    return position + factor * velocity, max_velocity * (time - factor)


class TestTimeToIntercept(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(416)
        self.positions = rng.uniform([-52.5, -34], [52.5, 34], (22, 2))
        angles = rng.uniform(-np.pi, np.pi, 22)
        speeds = rng.uniform(0, 9, 22)
        self.velocities = np.stack(
            [speeds * np.cos(angles), speeds * np.sin(angles)], axis=1
        )
        self.velocities[0] = 0.0
        self.targets = np.concatenate(
            [
                rng.uniform([-52.5, -34], [52.5, 34], (30, 2)),
                self.positions + rng.uniform(-2, 2, (22, 2)),
            ]
        )

    def test_shapes(self):
        grid = np.stack(np.meshgrid(np.arange(5.0), np.arange(4.0)), axis=-1)
        for motion_model in MOTION_MODELS:
            with self.subTest(motion_model=motion_model):
                times = time_to_intercept(
                    self.positions, self.velocities, self.targets, motion_model
                )
                self.assertEqual(times.shape, (22, 52))
                on_grid = time_to_intercept(
                    self.positions, self.velocities, grid, motion_model
                )
                self.assertEqual(on_grid.shape, (22, 4, 5))
                single = time_to_intercept(
                    self.positions[3], self.velocities[3], self.targets[7], motion_model
                )
                self.assertIsInstance(single, float)
                self.assertAlmostEqual(single, times[3, 7])
                one_player = time_to_intercept(
                    self.positions[3], self.velocities[3], grid, motion_model
                )
                np.testing.assert_allclose(one_player, on_grid[3])

    def test_motion_model_accepts_any_capitalization(self):
        for motion_model in MOTION_MODELS:
            with self.subTest(motion_model=motion_model):
                args = (self.positions, self.velocities, self.targets)
                np.testing.assert_array_equal(
                    time_to_intercept(*args, motion_model.upper()),
                    time_to_intercept(*args, motion_model),
                )

    def test_shaw_and_pleuler(self):
        # The players start at (1, 1). With a reaction time of 0.1 s, the first player
        # is at (1.5, 1) when starting to run at 5 m/s, the second is still at (1, 1).
        positions = np.array([[1.0, 1.0], [1.0, 1.0]])
        velocities = np.array([[5.0, 0.0], [0.0, 0.0]])
        targets = np.array([[1.0, 2.2], [-1.0, 1.0], [11.0, 1.0], [1.0, 1.0]])
        params = {"reaction_time": 0.1, "max_velocity": 5.0}
        shaw = np.array([[0.36, 0.6, 2.0, 0.2], [0.34, 0.5, 2.1, 0.1]])
        # 5 * angle / pi extra for the first player, with angles of 90, 180 and 0 degrees
        turning = np.array([[2.5, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])

        times = time_to_intercept(positions, velocities, targets, "shaw", **params)
        np.testing.assert_allclose(times, shaw)
        times = time_to_intercept(positions, velocities, targets, "pleuler", **params)
        np.testing.assert_allclose(times, shaw + turning)

    def test_fujimura_sugihara_published_radii(self):
        # Narizuka et al. (2023) estimated alpha and max_velocity from circles with a
        # radius of 6.16 m after 1 s, and of 12.94 m after 2 s (the default parameters).
        origin = np.zeros(2)
        for radius, expected, params in [
            (6.16, 1.0, {"alpha": 1.23, "max_velocity": 14.53}),
            (12.94, 2.0, {}),
        ]:
            with self.subTest(radius=radius):
                time = time_to_intercept(
                    origin, origin, np.array([0, radius]), "fujimura_sugihara", **params
                )
                self.assertAlmostEqual(time, expected, places=2)

    def test_fujimura_sugihara_is_first_time_in_circle(self):
        time_grid = np.arange(0, 20, 0.001)
        for alpha, max_velocity in [(1.04, 11.19), (1.3, 7.8), (0.5, 4.0)]:
            with self.subTest(alpha=alpha, max_velocity=max_velocity):
                times = time_to_intercept(
                    self.positions,
                    self.velocities,
                    self.targets,
                    "fujimura_sugihara",
                    alpha=alpha,
                    max_velocity=max_velocity,
                )
                for player, (position, velocity) in enumerate(
                    zip(self.positions, self.velocities)
                ):
                    centers, radii = get_circle(
                        position, velocity, time_grid[:, None], alpha, max_velocity
                    )
                    distances = np.linalg.norm(
                        self.targets[:, None] - centers[None], axis=-1
                    )
                    is_reached = distances <= radii[:, 0]
                    any_reached = is_reached.any(axis=1)
                    expected = time_grid[is_reached.argmax(axis=1)]
                    difference = (expected - times[player])[any_reached]
                    self.assertTrue((difference > -1e-9).all())
                    self.assertTrue((difference < 0.001 + 1e-9).all())
                    self.assertTrue((times[player][~any_reached] > 19.99).all())

    def test_fujimura_sugihara_target_passed_and_reached_again(self):
        # A player that runs at 5 m/s passes just next to a target 0.5 m ahead. The
        # target is in the circle from 0.10 s to 0.12 s, and again from 0.67 s.
        position, velocity = np.zeros(2), np.array([5.0, 0.0])
        target = np.array([0.5, 0.02])
        params = {"alpha": 1.3, "max_velocity": 7.8}
        is_reached = []
        for time in [0.09, 0.11, 0.3, 0.7]:
            center, radius = get_circle(position, velocity, time, **params)
            is_reached.append(bool(np.linalg.norm(target - center) <= radius))
        self.assertEqual(is_reached, [False, True, False, True])

        time = time_to_intercept(
            position, velocity, target, "fujimura_sugihara", **params
        )
        self.assertAlmostEqual(time, 0.098, places=3)

    def test_fujimura_sugihara_target_in_circle_from_time_to_intercept(self):
        targets = np.array([[0.5, 0.0], [0.0, -10.0], [30.0, 40.0]])
        times = time_to_intercept(np.zeros(2), np.zeros(2), targets, "fujimura_sugihara")
        self.assertTrue((np.diff(times) > 0).all())
        for time, target in zip(times, targets):
            for offset, expected in [(-0.01, False), (0.01, True), (5.0, True)]:
                _, radius = get_circle(0, 0, time + offset, 1.04, 11.19)
                self.assertEqual(np.linalg.norm(target) <= radius, expected)

    def test_fujimura_sugihara_edge_cases(self):
        velocity = np.array([12.0, 0.0])
        cases = [
            (velocity, np.zeros(2), 0.0),
            (np.zeros(2), np.zeros(2), 0.0),
            # a player that is faster than max_velocity. At t = ln(2) = 0.6931,
            # A(t) = 2 * (1 - 1 / sqrt(2)) = 0.5858, and the front of the circle is at
            # 12 * 0.5858 + 5 * (0.6931 - 0.5858) = 7.5663
            (velocity, np.array([7.5663, 0.0]), np.log(2)),
        ]
        for velocity, target, expected in cases:
            with self.subTest(velocity=velocity, target=target):
                time = time_to_intercept(
                    np.zeros(2),
                    velocity,
                    target,
                    "fujimura_sugihara",
                    alpha=0.5,
                    max_velocity=5.0,
                )
                self.assertAlmostEqual(time, expected, places=4)

    def test_fujimura_sugihara_no_numerical_warnings(self):
        cases = [
            ([3.0, 0.0], [90.0, 0.0], {"max_velocity": 0.1}),
            ([5.0, 0.0], [20.0, 1.0], {"alpha": 1000.0}),
            ([5.0, 0.0], [20.0, 1.0], {"alpha": 0.001}),
        ]
        for velocity, target, params in cases:
            with self.subTest(velocity=velocity, target=target, **params):
                with np.errstate(all="raise", under="ignore"):
                    time = time_to_intercept(
                        np.zeros(2), velocity, target, "fujimura_sugihara", **params
                    )
                center, radius = get_circle(
                    np.zeros(2),
                    np.array(velocity),
                    time,
                    **{"alpha": 1.04, "max_velocity": 11.19, **params},
                )
                self.assertAlmostEqual(np.linalg.norm(target - center), radius)

    def test_shift_and_rotation_invariance(self):
        angle = 0.7
        rotation = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        shift = np.array([12.0, -7.0])
        for motion_model in MOTION_MODELS:
            with self.subTest(motion_model=motion_model):
                times = time_to_intercept(
                    self.positions, self.velocities, self.targets, motion_model
                )
                moved_times = time_to_intercept(
                    self.positions @ rotation + shift,
                    self.velocities @ rotation,
                    self.targets @ rotation + shift,
                    motion_model,
                )
                np.testing.assert_allclose(moved_times, times, atol=1e-6)

    def test_higher_max_velocity_is_never_slower(self):
        for motion_model in MOTION_MODELS:
            with self.subTest(motion_model=motion_model):
                slow, fast = [
                    time_to_intercept(
                        self.positions,
                        self.velocities,
                        self.targets,
                        motion_model,
                        max_velocity=max_velocity,
                    )
                    for max_velocity in [7.0, 9.0]
                ]
                self.assertTrue((fast <= slow + 1e-9).all())

    def test_missing_values(self):
        positions = np.array([[np.nan, np.nan], [0.0, 0.0], [0.0, 0.0]])
        velocities = np.array([[1.0, 0.0], [np.nan, np.nan], [1.0, 0.0]])
        targets = np.array([[3.0, 4.0], [np.nan, np.nan]])
        for motion_model in MOTION_MODELS:
            with self.subTest(motion_model=motion_model):
                times = time_to_intercept(positions, velocities, targets, motion_model)
                np.testing.assert_array_equal(
                    np.isnan(times), [[True, True], [True, True], [False, True]]
                )

    def test_invalid_input(self):
        two, three = np.zeros(2), np.zeros(3)
        for args, params, error in [
            ((two, two, two, "spearman"), {}, ValueError),
            ((two, two, two, None), {}, ValueError),
            ((two, np.zeros((1, 2)), two), {}, ValueError),
            ((three, three, two), {}, ValueError),
            ((np.zeros((1, 1, 2)), np.zeros((1, 1, 2)), two), {}, ValueError),
            ((two, two, three), {}, ValueError),
            ((two, two, np.array(1.0)), {}, ValueError),
            ((two, two, two, "fujimura_sugihara"), {"alpha": 0}, ValueError),
            ((two, two, two, "fujimura_sugihara"), {"max_velocity": -1}, ValueError),
            ((two, two, two, "fujimura_sugihara"), {"reaction_time": 1}, TypeError),
            ((two, two, two, "shaw"), {"alpha": 1}, TypeError),
        ]:
            with self.subTest(args=args, params=params):
                with self.assertRaises(error):
                    time_to_intercept(*args, **params)
