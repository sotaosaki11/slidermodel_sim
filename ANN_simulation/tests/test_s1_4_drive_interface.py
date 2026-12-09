"""
S1.4: drive-force interface tests.

Checks:
1) zero_drive returns the zero vector.
2) total_force with zero drive equals spring_force.
3) bare/wall relaxation with default drive matches spring-only trajectories.
4) A non-zero constant drive changes the equilibrium (regression that the hook works).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import EXP01_DEFAULTS, EXP01_RELAXATION_DEFAULTS
from core.bead import BeadParameters
from core.force import spring_force, total_force, zero_drive
from core.solver import RelaxationConfig, integrate_spring_relaxation


class TestS14DriveInterface(unittest.TestCase):
    """S1.4 drive hook gates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.params = BeadParameters.from_dict(EXP01_DEFAULTS)
        cls.relax = dict(EXP01_RELAXATION_DEFAULTS)
        cls.r_init = cls.params.root_position + np.array(
            [cls.relax["dx"], cls.relax["dy"], cls.relax["dz"]],
            dtype=np.float64,
        )
        cls.config_bare = RelaxationConfig(
            t_end=float(cls.relax["t_end"]),
            n_eval=int(cls.relax["n_eval"]),
            mobility="bare",
        )
        cls.config_wall = RelaxationConfig(
            t_end=float(cls.relax["t_end"]),
            n_eval=int(cls.relax["n_eval"]),
            mobility="wall",
        )

    def test_zero_drive_is_zero(self) -> None:
        f = zero_drive(0.0, self.r_init, self.params)
        np.testing.assert_array_equal(f, np.zeros(3))

    def test_total_force_with_zero_drive_equals_spring(self) -> None:
        f_total = total_force(0.0, self.r_init, self.params, drive=zero_drive)
        f_spring = spring_force(self.r_init, self.params)
        np.testing.assert_allclose(f_total, f_spring, rtol=0.0, atol=1e-15)

    def test_default_drive_matches_bare_spring_only(self) -> None:
        with_default = integrate_spring_relaxation(
            self.r_init, self.params, self.config_bare
        )
        with_explicit_zero = integrate_spring_relaxation(
            self.r_init, self.params, self.config_bare, drive=zero_drive
        )
        np.testing.assert_allclose(
            with_default.r, with_explicit_zero.r, rtol=0.0, atol=1e-14
        )

    def test_default_drive_matches_wall_spring_only(self) -> None:
        with_default = integrate_spring_relaxation(
            self.r_init, self.params, self.config_wall
        )
        with_explicit_zero = integrate_spring_relaxation(
            self.r_init, self.params, self.config_wall, drive=zero_drive
        )
        np.testing.assert_allclose(
            with_default.r, with_explicit_zero.r, rtol=0.0, atol=1e-14
        )

    def test_constant_drive_shifts_equilibrium(self) -> None:
        f_drive = np.array([0.05, 0.0, 0.0], dtype=np.float64)

        def constant_drive(
            t: float,
            position: object,
            params: BeadParameters,
        ) -> np.ndarray:
            del t, position, params
            return f_drive

        # 過減衰の静止点: -k (r - r0) + F_drive = 0 → r = r0 + F_drive / k
        r_eq = self.params.root_position + f_drive / self.params.k
        result = integrate_spring_relaxation(
            self.r_init,
            self.params,
            RelaxationConfig(t_end=12.0, n_eval=401, mobility="bare"),
            drive=constant_drive,
        )
        self.assertLess(float(np.linalg.norm(result.r[-1] - r_eq)), 1e-3)


if __name__ == "__main__":
    unittest.main()
