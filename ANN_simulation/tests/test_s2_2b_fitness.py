"""
S2.2b: fitness = signed flow over a fixed physical-time window.

物理的期待:
1) windowed_flow は窓端がサンプル点に一致しなくても解析値と一致する。
2) 振動しない一定駆動は、助走後の適応度 ≈ 0（定常で合力 0 → q_x = 0）。
3) 周期の整数倍でない窓でも、誤差は |ΔF| ≤ (Ṽ の振れ幅) / T_eval に収まる。
   窓を 2 倍にすると誤差はおよそ半分。
4) 回転向きを反転すると符号が反転する（x 鏡映対称）。
5) 壁侵入はペナルティ値になる。過大な方策出力はクリップされ、予算違反ペナルティにはしない。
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
    EVAL_DEFAULTS,
    EXP01_DEFAULTS,
    EXP01_DRIVE_DEFAULTS,
)
from core.bead import BeadParameters
from core.fitness import (
    FitnessConfig,
    cumulative_volume,
    evaluate_policy,
    evaluate_trajectory,
    windowed_flow,
)
from core.flow_rate import average_Q, instantaneous_q_x
from core.force import make_circular_xz_drive
from core.policy import Observation
from core.solver import RelaxationConfig, integrate_spring_relaxation


# 検証専用: 人駆動軌道の出力密度 [点 / T_0]（従来の 20001 点 / 60 T_0 に相当）
HUMAN_SAMPLES_PER_T0: float = 20000.0 / 60.0


def _oscillation_span(t: np.ndarray, q_x: np.ndarray, Q: float, t_from: float) -> float:
    """Ṽ = V - Q t の振れ幅 / Peak-to-peak of the periodic part of V."""
    volume = cumulative_volume(t, q_x)
    mask = t >= t_from
    residual = volume[mask] - Q * t[mask]
    return float(residual.max() - residual.min())


class TestS22bWindowedFlow(unittest.TestCase):
    """windowed_flow の単体ゲート."""

    def test_constant_flow(self) -> None:
        t = np.linspace(0.0, 10.0, 1001)
        q = np.full_like(t, 0.3)
        self.assertAlmostEqual(windowed_flow(t, q, 1.234, 7.891), 0.3, places=12)

    def test_sine_offgrid_window(self) -> None:
        period, Q0, amp = 1.0, 0.05, 1.0
        t = np.linspace(0.0, 20.0, 200001)
        q = Q0 + amp * np.sin(2.0 * math.pi * t / period)
        a, b = 2.37, 9.81
        expected = Q0 + amp * period / (2.0 * math.pi * (b - a)) * (
            math.cos(2.0 * math.pi * a / period) - math.cos(2.0 * math.pi * b / period)
        )
        self.assertAlmostEqual(windowed_flow(t, q, a, b), expected, places=7)

    def test_rejects_window_outside_samples(self) -> None:
        t = np.linspace(0.0, 1.0, 11)
        with self.assertRaises(ValueError):
            windowed_flow(t, np.zeros_like(t), 0.5, 1.5)


class TestS22bFitness(unittest.TestCase):
    """S2.2b fitness gates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.params = BeadParameters.from_dict(EXP01_DEFAULTS)
        cls.T0 = cls.params.T_0
        cls.config = FitnessConfig.from_T0_units(cls.params, EVAL_DEFAULTS)

        # 人の円形駆動（開ループ）: 長時間積分と、周期の整数倍で取った参照 Q
        F_0 = float(EXP01_DRIVE_DEFAULTS["F_0"])
        omega = float(EXP01_DRIVE_DEFAULTS["omega"])
        cls.period = 2.0 * math.pi / omega
        # 軌道は既定の評価窓（T_w + T_eval）を覆う長さ。出力密度は従来（60 T_0 に 20001 点）と同じ。
        t_long = cls.config.t_total
        n_eval = int(round(t_long / cls.T0 * HUMAN_SAMPLES_PER_T0)) + 1
        relax = RelaxationConfig(t_end=t_long, n_eval=n_eval, mobility="wall")
        cls.human = integrate_spring_relaxation(
            cls.params.root_position,
            cls.params,
            relax,
            drive=make_circular_xz_drive(F_0, omega),
        )
        cls.human_rev = integrate_spring_relaxation(
            cls.params.root_position,
            cls.params,
            relax,
            drive=make_circular_xz_drive(F_0, omega, F_z=-F_0),
        )
        q = instantaneous_q_x(cls.human.r[:, 2], cls.human.F[:, 0], cls.params.mu)
        cls.Q_human_ref = average_Q(
            cls.human.t, q, t_start=cls.human.t[-1] - 10.0 * cls.period
        )
        cls.human_span = _oscillation_span(
            cls.human.t, q, cls.Q_human_ref, t_from=cls.config.T_warm
        )

    def _window_config(self, T_eval_T0: float) -> FitnessConfig:
        c = self.config
        return FitnessConfig(
            T_warm=c.T_warm,
            T_eval=T_eval_T0 * self.T0,
            dt_control=c.dt_control,
            n_substeps=c.n_substeps,
            F_max=c.F_max,
            wall_penalty=c.wall_penalty,
        )

    def test_config_from_T0_units(self) -> None:
        self.assertAlmostEqual(
            self.config.T_warm, float(EVAL_DEFAULTS["T_warm_T0"]) * self.T0
        )
        self.assertAlmostEqual(
            self.config.T_eval, float(EVAL_DEFAULTS["T_eval_T0"]) * self.T0
        )

    def test_constant_drive_has_zero_fitness(self) -> None:
        def constant(obs: Observation) -> np.ndarray:
            return np.array([0.05, 0.0, 0.02])

        result = evaluate_policy(constant, self.params, self.config)
        self.assertFalse(result.penetrated)
        self.assertLess(abs(result.fitness), 1e-6)

    def test_human_offgrid_windows_within_truncation_bound(self) -> None:
        errors = {}
        for T_eval_T0 in (7.3, 14.6, 29.2, float(EVAL_DEFAULTS["T_eval_T0"])):
            cfg = self._window_config(T_eval_T0)
            result = evaluate_trajectory(
                self.human.t, self.human.r, self.human.F, self.params, cfg
            )
            error = abs(result.Q - self.Q_human_ref)
            bound = self.human_span / cfg.T_eval
            self.assertLessEqual(error, bound)
            errors[T_eval_T0] = error
        self.assertLess(errors[14.6], 0.65 * errors[7.3])
        default = float(EVAL_DEFAULTS["T_eval_T0"])
        self.assertLess(errors[default], 0.1 * abs(self.Q_human_ref))

    def test_reversed_rotation_flips_sign(self) -> None:
        forward = evaluate_trajectory(
            self.human.t, self.human.r, self.human.F, self.params, self.config
        )
        reverse = evaluate_trajectory(
            self.human_rev.t, self.human_rev.r, self.human_rev.F, self.params, self.config
        )
        self.assertLess(forward.fitness, 0.0)
        self.assertGreater(reverse.fitness, 0.0)
        # 反転駆動は鏡映を半周期ずらしたもの: 差は両窓の打ち切り誤差以内
        bound = 2.0 * self.human_span / self.config.T_eval
        self.assertLess(abs(forward.fitness + reverse.fitness), bound)

    def test_wall_penetration_gives_penalty(self) -> None:
        def push_down(obs: Observation) -> np.ndarray:
            return np.array([0.0, 0.0, -0.99 * float(EVAL_DEFAULTS["F_max"])])

        params = BeadParameters.from_dict({**EXP01_DEFAULTS, "k": 0.1})
        result = evaluate_policy(push_down, params, self.config)
        self.assertTrue(result.penetrated)
        self.assertTrue(math.isnan(result.Q))
        self.assertEqual(result.fitness, self.config.wall_penalty)

    def test_oversized_drive_is_clipped_not_penalized(self) -> None:
        def too_strong(obs: Observation) -> np.ndarray:
            return np.array([2.0 * float(EVAL_DEFAULTS["F_max"]), 0.0, 0.0])

        result = evaluate_policy(too_strong, self.params, self.config)
        self.assertFalse(result.penetrated)
        self.assertLessEqual(result.max_abs_drive, float(EVAL_DEFAULTS["F_max"]) + 1e-12)
        self.assertNotEqual(result.fitness, self.config.wall_penalty)


if __name__ == "__main__":
    unittest.main()
