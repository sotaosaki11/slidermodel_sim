"""
S1.6: nonreciprocal xz drive and |Q| ≫ reciprocal.

物理的期待:
1) F = (F0 cos ωt, 0, Fz sin ωt) で z が有意に変動する。
2) 壁自己移動度のもとで |Q| がスケールの一定割合を超える。
3) 同条件の相反駆動より |Q| が十分大きい。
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

from config.default_params import (
    EXP01_DEFAULTS,
    EXP01_DRIVE_DEFAULTS,
    EXP01_NONRECIPROCAL_DEFAULTS,
)
from core.bead import BeadParameters
from core.flow_rate import average_Q, instantaneous_q_x, reference_flow_scale
from core.force import make_circular_xz_drive, make_reciprocal_x_drive
from core.solver import RelaxationConfig, integrate_spring_relaxation


def _run_driven(
    params: BeadParameters,
    drive,
    drive_cfg: dict[str, float],
):
    omega = float(drive_cfg["omega"])
    period = 2.0 * math.pi / omega
    n_periods = int(drive_cfg["n_periods"])
    n_eval = int(drive_cfg["n_eval_per_period"]) * n_periods + 1
    result = integrate_spring_relaxation(
        params.root_position,
        params,
        RelaxationConfig(
            t_end=n_periods * period,
            n_eval=n_eval,
            mobility="wall",
        ),
        drive=drive,
    )
    q_x = instantaneous_q_x(result.r[:, 2], result.F[:, 0], params.mu)
    n_avg = float(drive_cfg["n_avg_periods"])
    Q = average_Q(result.t, q_x, t_start=result.t[-1] - n_avg * period)
    return result, Q


class TestS16NonreciprocalFlow(unittest.TestCase):
    """S1.6 nonreciprocal pumping gates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.params = BeadParameters.from_dict(EXP01_DEFAULTS)
        cls.drive_cfg = dict(EXP01_DRIVE_DEFAULTS)
        cls.nonrec_cfg = dict(EXP01_NONRECIPROCAL_DEFAULTS)
        cls.F_0 = float(cls.drive_cfg["F_0"])
        cls.omega = float(cls.drive_cfg["omega"])
        cls.F_z = cls.F_0 * float(cls.nonrec_cfg["F_z_ratio"])
        cls.scale = reference_flow_scale(cls.F_0, cls.params.h, cls.params.mu)

        cls.rec_result, cls.Q_rec = _run_driven(
            cls.params,
            make_reciprocal_x_drive(cls.F_0, cls.omega),
            cls.drive_cfg,
        )
        cls.non_result, cls.Q_non = _run_driven(
            cls.params,
            make_circular_xz_drive(cls.F_0, cls.omega, F_z=cls.F_z),
            cls.drive_cfg,
        )

    def test_stays_above_wall(self) -> None:
        self.assertTrue(np.all(self.non_result.r[:, 2] > self.params.a))

    def test_height_varies(self) -> None:
        z_std = float(np.std(self.non_result.r[:, 2]))
        self.assertGreater(z_std, float(self.nonrec_cfg["z_std_min"]))

    def test_nonreciprocal_Q_large_vs_scale(self) -> None:
        min_abs = float(self.nonrec_cfg["Q_min_factor"]) * self.scale
        self.assertGreater(abs(self.Q_non), min_abs)

    def test_nonreciprocal_Q_much_larger_than_reciprocal(self) -> None:
        ratio_min = float(self.nonrec_cfg["Q_vs_rec_ratio_min"])
        denom = max(abs(self.Q_rec), 1.0e-16)
        self.assertGreater(abs(self.Q_non) / denom, ratio_min)


if __name__ == "__main__":
    unittest.main()
