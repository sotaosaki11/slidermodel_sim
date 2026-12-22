"""
S2.3a: network -> Policy adapter (core/network_policy.py).

物理・設計上の期待:
1) 入力は (d_x, d_z, v_x, v_z) の順で、位置は Γ = F_max/k、速さは Γ/T_0 で割られる。
   位置 Γ・速さ Γ/T_0 がちょうど 1 になる（無次元化の値の確認）。
2) 出力は F_max × ネットワーク出力で、x と z 成分だけ。y 成分は 0。
3) 出力ノードが tanh なら |F| < F_max。閉ループに入れても上限を超えない。
4) 速度に NaN を渡すと出力も NaN になる（policy_to_drive の誤用検知が働く）。
5) 出力数が 2 でないネットワークは拒否される。
6) x 鏡映対称: 鏡映したネットワークは、流量の符号だけが反転した軌道を作る。
   （入力・出力の符号の取り方が正しいことの確認。壁移動度は x 鏡映に対称。）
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

from config.default_params import EVAL_DEFAULTS, EXP01_DEFAULTS
from core.bead import BeadParameters
from core.fitness import FitnessConfig, evaluate_policy
from core.network_policy import N_INPUTS, N_OUTPUTS, NetworkPolicy
from core.policy import Observation, build_observation, policy_to_drive

F_MAX = EVAL_DEFAULTS["F_max"]


def _echo_network(inputs):
    """テスト用: 入力をそのまま返す（先頭 2 成分）。無次元化の値を読み取る。"""
    return [inputs[0], inputs[1]]


def _make_tanh_network(weights: np.ndarray, bias: np.ndarray):
    """テスト用: out = tanh(W in + b)。W は (2, 4)、b は (2,)。手で決めた固定の重み。"""

    def activate(inputs):
        return np.tanh(weights @ np.asarray(inputs) + bias).tolist()

    return activate


def _mirror_network(activate):
    """x → -x の鏡映をかけたネットワーク。"""

    def mirrored(inputs):
        dx, dz, vx, vz = inputs
        out_x, out_z = activate([-dx, dz, -vx, vz])
        return [-out_x, out_z]

    return mirrored


class TestS23aNetworkPolicy(unittest.TestCase):
    """NetworkPolicy のゲート."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.params = BeadParameters.from_dict(EXP01_DEFAULTS)
        cls.gamma = F_MAX / cls.params.k
        cls.fit_config = FitnessConfig.from_T0_units(cls.params, EVAL_DEFAULTS)
        # 手で決めた固定の重み（学習結果ではない）。
        cls.weights = np.array(
            [[0.8, -1.5, 0.3, 0.0], [1.2, 0.7, 0.0, -0.4]], dtype=np.float64
        )
        cls.bias = np.array([0.3, -0.2], dtype=np.float64)

    def test_sizes(self) -> None:
        self.assertEqual((N_INPUTS, N_OUTPUTS), (4, 2))

    def test_scales_follow_gamma(self) -> None:
        policy = NetworkPolicy(_echo_network, self.params, F_MAX)
        self.assertAlmostEqual(policy.displacement_scale, self.gamma, places=14)
        self.assertAlmostEqual(
            policy.velocity_scale, self.gamma / self.params.T_0, places=14
        )

    def test_input_order_and_normalization(self) -> None:
        policy = NetworkPolicy(_echo_network, self.params, F_MAX)
        d = np.array([0.5 * self.gamma, 7.0, -self.gamma])  # (x, y, z)
        v = np.array([self.gamma / self.params.T_0, 9.0, -2.0 * self.gamma / self.params.T_0])
        obs = Observation(displacement=d, velocity=v)
        np.testing.assert_allclose(policy.inputs_from(obs), [0.5, -1.0, 1.0, -2.0], rtol=1e-12)

    def test_y_component_is_ignored_and_output_has_zero_y(self) -> None:
        seen: list[list[float]] = []

        def spy(inputs):
            seen.append(list(inputs))
            return [0.25, -0.5]

        policy = NetworkPolicy(spy, self.params, F_MAX)
        obs = Observation(
            displacement=np.array([0.0, 100.0, 0.0]),
            velocity=np.array([0.0, -100.0, 0.0]),
        )
        force = policy(obs)
        self.assertEqual(len(seen[0]), 4)
        self.assertEqual(seen[0], [0.0, 0.0, 0.0, 0.0])  # y は入力に現れない
        np.testing.assert_allclose(force, [0.25 * F_MAX, 0.0, -0.5 * F_MAX], rtol=1e-12)

    def test_tanh_output_never_exceeds_F_max(self) -> None:
        activate = _make_tanh_network(10.0 * self.weights, self.bias)
        policy = NetworkPolicy(activate, self.params, F_MAX)
        rng = np.random.default_rng(0)
        for _ in range(200):
            obs = Observation(
                displacement=rng.normal(scale=2.0 * self.gamma, size=3),
                velocity=rng.normal(scale=2.0 * self.gamma, size=3),
            )
            self.assertLessEqual(float(np.max(np.abs(policy(obs)))), F_MAX)

    def test_nan_velocity_gives_nan_force(self) -> None:
        activate = _make_tanh_network(self.weights, self.bias)
        policy = NetworkPolicy(activate, self.params, F_MAX)
        drive = policy_to_drive(policy)
        force = drive(0.0, self.params.root_position, self.params)
        self.assertTrue(np.all(np.isnan(force[[0, 2]])))

    def test_wrong_output_count_is_rejected(self) -> None:
        policy = NetworkPolicy(lambda x: [0.0, 0.0, 0.0], self.params, F_MAX)
        obs = build_observation(self.params.root_position, np.zeros(3), self.params)
        with self.assertRaises(ValueError):
            policy(obs)

    def test_rejects_nonpositive_F_max(self) -> None:
        with self.assertRaises(ValueError):
            NetworkPolicy(_echo_network, self.params, 0.0)

    def test_closed_loop_runs_and_respects_F_max(self) -> None:
        activate = _make_tanh_network(self.weights, self.bias)
        result = evaluate_policy(
            NetworkPolicy(activate, self.params, F_MAX), self.params, self.fit_config
        )
        self.assertTrue(math.isfinite(result.fitness))
        self.assertFalse(result.penetrated)
        self.assertLessEqual(result.max_abs_drive, F_MAX + 1e-12)

    def test_mirror_symmetry_flips_flow_sign(self) -> None:
        activate = _make_tanh_network(self.weights, self.bias)
        original = evaluate_policy(
            NetworkPolicy(activate, self.params, F_MAX), self.params, self.fit_config
        )
        mirrored = evaluate_policy(
            NetworkPolicy(_mirror_network(activate), self.params, F_MAX),
            self.params,
            self.fit_config,
        )
        self.assertGreater(abs(original.fitness), 1e-6)  # 自明な 0 同士の比較を避ける
        self.assertAlmostEqual(mirrored.fitness, -original.fitness, delta=1e-9 * abs(original.fitness))


if __name__ == "__main__":
    unittest.main()
