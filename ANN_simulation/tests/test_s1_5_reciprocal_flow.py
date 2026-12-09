"""
S1.5: reciprocal drive and flow-rate tests.

Checks:
1) instantaneous_q_x matches z Fx /(π μ).
2) Reciprocal x-drive keeps z≈h and |Q| below the reciprocal tolerance.
3) Trajectory stays above the wall.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import EXP01_DEFAULTS, EXP01_DRIVE_DEFAULTS
from core.bead import BeadParameters
from core.flow_rate import average_Q, instantaneous_q_x, reference_flow_scale
from core.force import make_reciprocal_x_drive
from core.solver import RelaxationConfig, integrate_spring_relaxation


class TestS15ReciprocalFlow(unittest.TestCase):
    """S1.5 reciprocal pumping gates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.params = BeadParameters.from_dict(EXP01_DEFAULTS)
        cls.drive_cfg = dict(EXP01_DRIVE_DEFAULTS)
        cls.F_0 = float(cls.drive_cfg["F_0"])
        cls.omega = float(cls.drive_cfg["omega"])
        cls.period = 2.0 * math.pi / cls.omega
        n_periods = int(cls.drive_cfg["n_periods"])
        n_eval = int(cls.drive_cfg["n_eval_per_period"]) * n_periods + 1
        cls.result = integrate_spring_relaxation(
            cls.params.root_position,
            cls.params,
            RelaxationConfig(
                t_end=n_periods * cls.period,
                n_eval=n_eval,
                mobility="wall",
            ),
            drive=make_reciprocal_x_drive(cls.F_0, cls.omega),
        )
        cls.q_x = instantaneous_q_x(
            cls.result.r[:, 2], cls.result.F[:, 0], cls.params.mu
        )
        n_avg = float(cls.drive_cfg["n_avg_periods"])
        cls.t_avg_start = cls.result.t[-1] - n_avg * cls.period
        cls.Q = average_Q(cls.result.t, cls.q_x, t_start=cls.t_avg_start)

    def test_instantaneous_formula(self) -> None:
        z = np.array([1.0, 0.5])
        fx = np.array([2.0, -1.0])
        q = instantaneous_q_x(z, fx, mu=1.0)
        expected = z * fx / math.pi
        np.testing.assert_allclose(q, expected, rtol=0.0, atol=1e-15)

    def test_stays_above_wall(self) -> None:
        self.assertTrue(np.all(self.result.r[:, 2] > self.params.a))

    def test_height_nearly_constant(self) -> None:
        z = self.result.r[:, 2]
        self.assertLess(float(np.std(z)), 1.0e-3)

    def test_reciprocal_Q_near_zero(self) -> None:
        scale = reference_flow_scale(self.F_0, self.params.h, self.params.mu)
        tol = float(self.drive_cfg["Q_tol_factor"]) * scale
        self.assertLess(abs(self.Q), tol)


if __name__ == "__main__":
    unittest.main()
