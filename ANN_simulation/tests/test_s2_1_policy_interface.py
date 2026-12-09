"""
S2.1 (revised in S2.2a): local policy interface.

物理・設計上の期待:
1) Observation は自ビーズの変位と速度のみ（時刻・隣フィールドなし）。
2) build_observation は d = r - r0 を作り、速度をそのまま保持する。
3) policy_to_drive 経由の積分が、同じ力を直接与えた DriveForce と一致する。
4) 速度を使う方策を連続版に渡すと NaN になり、誤用に気付ける。
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import fields
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import EXP01_DEFAULTS
from core.bead import BeadParameters
from core.policy import (
    Observation,
    build_observation,
    policy_to_drive,
)
from core.solver import RelaxationConfig, integrate_spring_relaxation


def _soft_restoring(obs: Observation) -> np.ndarray:
    """テスト用: 変位に比例する弱い復元駆動（速度は使わない）。"""
    return -0.2 * obs.displacement


class TestS21PolicyInterface(unittest.TestCase):
    """S2.1 policy interface gates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.params = BeadParameters.from_dict(EXP01_DEFAULTS)
        cls.r_sample = cls.params.root_position + np.array(
            [0.05, -0.02, 0.03], dtype=np.float64
        )
        cls.v_sample = np.array([0.1, 0.0, -0.2], dtype=np.float64)

    def test_observation_has_no_clock_or_neighbors(self) -> None:
        names = {f.name for f in fields(Observation)}
        self.assertEqual(names, {"displacement", "velocity"})

    def test_build_observation(self) -> None:
        obs = build_observation(self.r_sample, self.v_sample, self.params)
        np.testing.assert_allclose(
            obs.displacement, self.r_sample - self.params.root_position
        )
        np.testing.assert_allclose(obs.velocity, self.v_sample)

    def test_policy_to_drive_matches_direct_drive(self) -> None:
        def direct_drive(t: float, position: object, params: BeadParameters) -> np.ndarray:
            del t
            d = np.asarray(position, dtype=np.float64) - params.root_position
            return _soft_restoring(Observation(displacement=d, velocity=np.zeros(3)))

        t0 = self.params.T_0
        config = RelaxationConfig(t_end=3.0 * t0, n_eval=301, mobility="wall")
        r_init = self.params.root_position + np.array([0.05, 0.0, 0.0])
        via_policy = integrate_spring_relaxation(
            r_init, self.params, config, drive=policy_to_drive(_soft_restoring)
        )
        direct = integrate_spring_relaxation(
            r_init, self.params, config, drive=direct_drive
        )
        np.testing.assert_allclose(via_policy.r, direct.r, rtol=0.0, atol=1e-12)

    def test_velocity_policy_is_flagged_in_continuous_wrapper(self) -> None:
        def velocity_policy(obs: Observation) -> np.ndarray:
            return obs.velocity

        drive = policy_to_drive(velocity_policy)
        f = drive(0.0, self.r_sample, self.params)
        self.assertTrue(np.all(np.isnan(f)))


if __name__ == "__main__":
    unittest.main()
