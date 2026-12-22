"""
S2.2a: closed-loop integrator (ZOH + fixed-step RK4).

物理的期待:
1) T_0 = 1/(γ₀ k)。
2) ゼロ方策・bare 移動度で、指数緩和 d(t) = d0 exp(-t/T_0) と一致
   （積分器の精度確認なので、検証用の細かい制御刻み FINE_DT_T0 で行う）。
3) 観測速度は v_0 = 0、その後は制御刻みの後退差分 v_1 = (r(Δt_c) - r(0)) / Δt_c
   （軌道から厳密に一致）。解析式 d0 (exp(-Δt_c/T_0) - 1) / Δt_c とは RK4 誤差内で一致。
4) 速度を使わない方策では、Δt_c → 0 で連続版（solve_ivp）に O(Δt_c) で収束
   （検証用の細かい刻み FINE_DT_T0 を基準に粗くしていく）。
5) 壁へ押し込む方策は penetrated=True で打ち切られ、例外にならない
   （F_max/k > h - a となるよう、ばねを弱くした条件で確認）。
6) 方策の生出力は各成分が [-F_max, F_max] にクリップされる。
7) 既定の F_max/k < h - a では、下向き上限力を出し続けても z ≥ h - F_max/k で壁に届かない。

FINE_DT_T0 は検証専用の値で、既定の制御刻み（config の dt_control_T0）とは別。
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

from config.default_params import CLOSED_LOOP_DEFAULTS, EXP01_DEFAULTS
from core.bead import BeadParameters
from core.closed_loop import ClosedLoopConfig, integrate_closed_loop
from core.policy import Observation, policy_to_drive
from core.solver import RelaxationConfig, integrate_spring_relaxation


# 検証専用: 積分器の精度・収束を見るための細かい制御刻み / Fine step for accuracy checks only.
FINE_DT_T0: float = 1.0e-2


def _zero_policy(obs: Observation) -> np.ndarray:
    return np.zeros(3, dtype=np.float64)


def _soft_restoring(obs: Observation) -> np.ndarray:
    """テスト用: 変位に比例する弱い復元駆動（速度は使わない）。"""
    return -0.2 * obs.displacement


class TestS22aClosedLoop(unittest.TestCase):
    """S2.2a closed-loop gates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.params = BeadParameters.from_dict(EXP01_DEFAULTS)
        cls.T0 = cls.params.T_0
        cls.dt_c = float(CLOSED_LOOP_DEFAULTS["dt_control_T0"]) * cls.T0
        cls.n_sub = int(CLOSED_LOOP_DEFAULTS["n_substeps"])
        cls.F_max = float(CLOSED_LOOP_DEFAULTS["F_max"])

    def _config(
        self,
        t_end_T0: float,
        mobility: str = "wall",
        dt_c: float | None = None,
        F_max: float | None = None,
    ):
        return ClosedLoopConfig(
            t_end=t_end_T0 * self.T0,
            dt_control=self.dt_c if dt_c is None else dt_c,
            n_substeps=self.n_sub,
            F_max=self.F_max if F_max is None else F_max,
            mobility=mobility,
        )

    def test_T0(self) -> None:
        expected = 6.0 * math.pi * self.params.mu * self.params.a / self.params.k
        self.assertAlmostEqual(self.params.T_0, expected, places=14)

    def test_zero_policy_matches_exponential_relaxation(self) -> None:
        d0 = np.array([0.1, -0.05, 0.02])
        result = integrate_closed_loop(
            _zero_policy,
            self.params,
            self._config(5.0, mobility="bare", dt_c=FINE_DT_T0 * self.T0),
            r_init=self.params.root_position + d0,
        )
        expected = self.params.root_position + d0 * np.exp(-result.t / self.T0)[:, None]
        self.assertFalse(result.penetrated)
        np.testing.assert_allclose(result.r, expected, rtol=0.0, atol=1e-9)

    def test_observed_velocity(self) -> None:
        seen: list[np.ndarray] = []

        def recorder(obs: Observation) -> np.ndarray:
            seen.append(obs.velocity.copy())
            return np.zeros(3)

        d0 = np.array([0.1, 0.0, 0.0])
        result = integrate_closed_loop(
            recorder,
            self.params,
            self._config(1.0, mobility="bare"),
            r_init=self.params.root_position + d0,
        )
        np.testing.assert_array_equal(seen[0], np.zeros(3))
        # 定義どおりの後退差分: v_1 = (r(Δt_c) - r(0)) / Δt_c（軌道から厳密に一致）
        v1_def = (result.r[self.n_sub] - result.r[0]) / self.dt_c
        np.testing.assert_allclose(seen[1], v1_def, rtol=1e-12, atol=0.0)
        # 解析解（bare・ゼロ方策: r(Δt_c) = r0 + d0 exp(-Δt_c/T_0)）との一致は RK4 の打ち切り誤差内
        expected_v1 = d0 * (np.exp(-self.dt_c / self.T0) - 1.0) / self.dt_c
        np.testing.assert_allclose(seen[1], expected_v1, rtol=1e-4, atol=0.0)

    def test_converges_to_continuous_policy(self) -> None:
        r_init = self.params.root_position + np.array([0.07, 0.0, 0.0])
        t_end_T0 = 1.0
        reference = integrate_spring_relaxation(
            r_init,
            self.params,
            RelaxationConfig(
                t_end=t_end_T0 * self.T0, n_eval=2, mobility="wall", rtol=1e-11, atol=1e-13
            ),
            drive=policy_to_drive(_soft_restoring),
        )
        errors = []
        fine = FINE_DT_T0 * self.T0
        for factor in (4.0, 2.0, 1.0):
            result = integrate_closed_loop(
                _soft_restoring,
                self.params,
                self._config(t_end_T0, dt_c=factor * fine),
                r_init=r_init,
            )
            errors.append(float(np.linalg.norm(result.r[-1] - reference.r[-1])))
        self.assertLess(errors[1], 0.65 * errors[0])
        self.assertLess(errors[2], 0.65 * errors[1])
        self.assertLess(errors[2], 5e-3)

    def test_wall_penetration_is_flagged(self) -> None:
        # F_max/k > h - a となるようにばねを弱くして、下向き上限力が壁に届く条件にする
        soft = BeadParameters.from_dict({**EXP01_DEFAULTS, "k": 0.5 * self.F_max / self.params.h})
        T0 = soft.T_0

        def push_down(obs: Observation) -> np.ndarray:
            return np.array([0.0, 0.0, -2.0 * self.F_max])

        config = ClosedLoopConfig(
            t_end=10.0 * T0,
            dt_control=self.dt_c * T0 / self.T0,
            n_substeps=self.n_sub,
            F_max=self.F_max,
        )
        result = integrate_closed_loop(push_down, soft, config)
        self.assertTrue(result.penetrated)
        self.assertLess(result.t[-1], 10.0 * T0)
        self.assertTrue(np.all(result.r[:, 2] > soft.a))
        self.assertLessEqual(float(np.max(np.abs(result.F_drive))), self.F_max + 1e-12)

    def test_default_Fmax_never_reaches_wall(self) -> None:
        """
        既定の F_max / k < h - a なら、どんな方策でも z ≥ h - F_max/k > a（壁に当たらない）。

        z 方向は他成分と独立に過減衰で動くため、下向き上限力を出し続けた場合が最悪。
        """
        self.assertLess(self.F_max / self.params.k, self.params.h - self.params.a)

        def push_down(obs: Observation) -> np.ndarray:
            return np.array([0.0, 0.0, -2.0 * self.F_max])

        result = integrate_closed_loop(push_down, self.params, self._config(30.0))
        self.assertFalse(result.penetrated)
        z_floor = self.params.h - self.F_max / self.params.k
        self.assertGreaterEqual(float(result.r[:, 2].min()), z_floor - 1e-9)
        self.assertGreater(float(result.r[:, 2].min()), self.params.a)

    def test_drive_is_clipped_to_F_max(self) -> None:
        def too_strong(obs: Observation) -> np.ndarray:
            return np.array([2.0 * self.F_max, -3.0 * self.F_max, 0.5 * self.F_max])

        result = integrate_closed_loop(
            too_strong, self.params, self._config(0.5, mobility="bare")
        )
        self.assertFalse(result.penetrated)
        np.testing.assert_allclose(
            result.F_drive[0],
            np.array([self.F_max, -self.F_max, 0.5 * self.F_max]),
            atol=0.0,
            rtol=0.0,
        )
        self.assertLessEqual(float(np.max(np.abs(result.F_drive))), self.F_max + 1e-12)


if __name__ == "__main__":
    unittest.main()
