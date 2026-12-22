"""
S2.3b: NEAT 学習ループ（core/neat_training.py, core/neat_plots.py）。

物理・設計上の期待:
1) 設定ファイルは NEAT_DEFAULTS から作られ、個体数・入出力数・重みの範囲・乱数種が反映される。
   初期個体は入力 4 → 出力 2 の全結合（8 結合、隠れニューロンなし）。
2) 活性化は tanh(x)（neat-python 標準の tanh(2.5x) ではない）。
   手で重みを決めたゲノムの出力が F_max tanh(W·in + b) と一致する。
3) 評価は決定的で、有限の流量を返す。
4) 学習: 世代数ぶんの記録ができ、最大 ≥ 平均 ≥ 最小。最良個体の適応度は記録の最大値。
   同じ乱数種なら同じ経過になり、直列と並列でも一致する。
5) 出力: 学習曲線と最良個体のネットワーク図の PNG が作られる。構造の要約が結合数と一致する。
6) 出力に効く構造: 無効な結合・出力へ届かない隠れニューロンは数えず、図にも描かない。
7) 軌道の再現: simulate_genome の軌道から窓平均流量を計算すると、評価器の適応度と一致する。
   軌道図の PNG が作られる。
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import neat

from config.default_params import (
    EVAL_DEFAULTS,
    EXP01_DEFAULTS,
    NEAT_DEFAULTS,
    NEAT_OUTPUT_DEFAULTS,
)
from core.bead import BeadParameters
from core.fitness import FitnessConfig
from core.flow_rate import instantaneous_q_x
from core.fitness import windowed_flow
from core.neat_plots import plot_fitness_history, plot_network, plot_trajectory
from core.neat_training import (
    GenomeEvaluator,
    build_config_text,
    count_structure,
    effective_structure,
    genome_summary,
    load_neat_config,
    plain_tanh,
    run_neat,
    simulate_genome,
)
from core.network_policy import NetworkPolicy
from core.policy import Observation

# テスト専用: 小さな学習の規模（実際の学習の規模は NEAT_DEFAULTS）
TEST_POP_SIZE = 12
TEST_GENERATIONS = 3
TEST_SEED = 7


def _load(tmp: Path, pop_size: int = TEST_POP_SIZE, seed: int = TEST_SEED) -> neat.Config:
    path = tmp / "neat_config.cfg"
    path.write_text(build_config_text(NEAT_DEFAULTS, pop_size, seed), encoding="utf-8")
    return load_neat_config(path)


class TestS23bNeatTraining(unittest.TestCase):
    """NEAT 学習ループのゲート."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmp_dir.name)
        cls.params = BeadParameters.from_dict(EXP01_DEFAULTS)
        cls.fit_config = FitnessConfig.from_T0_units(cls.params, EVAL_DEFAULTS)
        cls.evaluator = GenomeEvaluator(cls.params, cls.fit_config)
        cls.config = _load(cls.tmp)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_dir.cleanup()

    # ---- 設定 ----

    def test_config_reflects_defaults(self) -> None:
        gc = self.config.genome_config
        self.assertEqual(self.config.pop_size, TEST_POP_SIZE)
        self.assertEqual(self.config.seed, TEST_SEED)
        self.assertEqual((gc.num_inputs, gc.num_outputs, gc.num_hidden), (4, 2, 0))
        self.assertEqual(gc.weight_max_value, NEAT_DEFAULTS["weight_max"])
        self.assertEqual(gc.weight_min_value, NEAT_DEFAULTS["weight_min"])
        self.assertEqual(gc.conn_add_prob, NEAT_DEFAULTS["conn_add_prob"])
        self.assertEqual(gc.node_add_prob, NEAT_DEFAULTS["node_add_prob"])
        self.assertEqual(self.config.species_set_config.compatibility_threshold, NEAT_DEFAULTS["compat_threshold"])
        self.assertEqual(self.config.stagnation_config.max_stagnation, NEAT_DEFAULTS["max_stagnation"])

    def test_initial_genomes_are_fully_connected_without_hidden(self) -> None:
        population = neat.Population(self.config)
        for genome in population.population.values():
            self.assertEqual(count_structure(genome, self.config), (8, 0))

    # ---- 活性化 ----

    def test_plain_tanh_is_not_neat_standard_tanh(self) -> None:
        self.assertEqual(plain_tanh(0.3), math.tanh(0.3))
        self.assertNotAlmostEqual(plain_tanh(0.3), math.tanh(2.5 * 0.3), places=3)

    def test_genome_output_matches_formula(self) -> None:
        genome = next(iter(neat.Population(self.config).population.values()))
        weights = np.array([[0.8, -1.5, 0.3, 0.0], [1.2, 0.7, 0.0, -0.4]])
        bias = np.array([0.3, -0.2])
        for (src, dst), conn in genome.connections.items():
            conn.weight = weights[dst, -src - 1]
            conn.enabled = True
        for dst in (0, 1):
            genome.nodes[dst].bias = bias[dst]
        net = neat.nn.FeedForwardNetwork.create(genome, self.config)
        policy = NetworkPolicy(net.activate, self.params, self.fit_config.F_max)
        gamma = self.fit_config.F_max / self.params.k
        d = np.array([0.4 * gamma, 0.0, -0.7 * gamma])
        v = np.array([0.2 * gamma / self.params.T_0, 0.0, 0.5 * gamma / self.params.T_0])
        force = policy(Observation(displacement=d, velocity=v))
        inputs = np.array([0.4, -0.7, 0.2, 0.5])
        expected = self.fit_config.F_max * np.tanh(weights @ inputs + bias)
        np.testing.assert_allclose(force[[0, 2]], expected, rtol=1e-12)

    # ---- 評価 ----

    def test_evaluator_is_finite_and_deterministic(self) -> None:
        genome = next(iter(neat.Population(self.config).population.values()))
        first = self.evaluator(genome, self.config)
        second = self.evaluator(genome, self.config)
        self.assertTrue(math.isfinite(first))
        self.assertEqual(first, second)

    # ---- 学習 ----

    def test_short_run_records_and_best(self) -> None:
        result = run_neat(_load(self.tmp), self.evaluator, TEST_GENERATIONS, workers=1)
        self.assertEqual([r.generation for r in result.records], list(range(TEST_GENERATIONS)))
        for r in result.records:
            self.assertGreaterEqual(r.max, r.mean)
            self.assertGreaterEqual(r.mean, r.min)
            self.assertGreaterEqual(r.std, 0.0)
        self.assertAlmostEqual(result.best_genome.fitness, max(r.max for r in result.records), places=15)
        self.assertEqual(result.records[result.best_generation].max, result.best_genome.fitness)

    def test_same_seed_same_history_serial_and_parallel(self) -> None:
        serial_a = run_neat(_load(self.tmp), self.evaluator, TEST_GENERATIONS, workers=1)
        serial_b = run_neat(_load(self.tmp), self.evaluator, TEST_GENERATIONS, workers=1)
        parallel = run_neat(_load(self.tmp), self.evaluator, TEST_GENERATIONS, workers=2)
        for other in (serial_b, parallel):
            for ra, rb in zip(serial_a.records, other.records):
                self.assertEqual((ra.mean, ra.std, ra.max, ra.min), (rb.mean, rb.std, rb.max, rb.min))
            self.assertEqual(serial_a.best_genome.fitness, other.best_genome.fitness)

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(ValueError):
            run_neat(self.config, self.evaluator, 0)
        with self.assertRaises(ValueError):
            run_neat(self.config, self.evaluator, 1, workers=0)

    # ---- 出力 ----

    def test_plots_and_summary(self) -> None:
        result = run_neat(_load(self.tmp), self.evaluator, TEST_GENERATIONS, workers=1)
        history_png = self.tmp / "history.png"
        network_png = self.tmp / "network.png"
        plot_fitness_history(result.records, result.best_generation, result.best_genome.fitness, history_png)
        plot_network(result.best_genome, result.config, network_png)
        self.assertGreater(history_png.stat().st_size, 1000)
        self.assertGreater(network_png.stat().st_size, 1000)

        summary = genome_summary(result.best_genome, result.config)
        n_conn, n_hidden = count_structure(result.best_genome, result.config)
        # 効く構造は、遺伝子に残る有効な結合・非出力ノードの部分集合
        self.assertLessEqual(n_conn, sum(1 for c in summary["connections"] if c["enabled"]))
        self.assertLessEqual(n_hidden, len(summary["nodes"]) - len(summary["output_keys"]))
        self.assertEqual(summary["fitness"], result.best_genome.fitness)

    # ---- 出力に効く構造 ----

    def _genome_with_hidden(self):
        """入力 -1..-4、出力 0,1 に隠れ 2 と 3 を足した、結合なしのゲノム（テスト用）."""
        gc = self.config.genome_config
        genome = neat.DefaultGenome(999)
        for key in list(gc.output_keys) + [2, 3]:
            genome.nodes[key] = genome.create_node(gc, key)
        return genome

    def _connect(self, genome, src: int, dst: int, enabled: bool = True) -> None:
        genome.add_connection(self.config.genome_config, src, dst, 1.0, enabled, innovation=len(genome.connections))

    def test_effective_structure_counts_only_working_parts(self) -> None:
        genome = self._genome_with_hidden()
        self._connect(genome, -1, 0)  # 直結（効く）
        self._connect(genome, -2, 2)  # 入力 → h2（効く経路）
        self._connect(genome, 2, 1)  # h2 → 出力（効く経路）
        self._connect(genome, -3, 3)  # 入力 → h3 は有効だが、h3 は出力へ届かない
        self._connect(genome, -4, 1, enabled=False)  # 無効な結合
        hidden, connections = effective_structure(genome, self.config)
        self.assertEqual(hidden, [2])
        self.assertEqual(connections, [(-2, 2), (-1, 0), (2, 1)])
        self.assertEqual(count_structure(genome, self.config), (3, 1))

    def test_hidden_with_only_disabled_connections_is_not_counted_or_drawn(self) -> None:
        genome = self._genome_with_hidden()  # run_01 の最良個体と同じ状況
        self._connect(genome, -1, 0)
        self._connect(genome, -1, 2, enabled=False)
        self._connect(genome, 2, 1, enabled=False)
        self.assertEqual(count_structure(genome, self.config), (1, 0))
        genome.fitness = 0.0
        png = self.tmp / "dead_hidden.png"
        plot_network(genome, self.config, png)
        self.assertGreater(png.stat().st_size, 1000)

    def test_hidden_chain_is_counted(self) -> None:
        genome = self._genome_with_hidden()
        self._connect(genome, -1, 2)
        self._connect(genome, 2, 3)
        self._connect(genome, 3, 0)
        self.assertEqual(count_structure(genome, self.config), (3, 2))

    # ---- 軌道 ----

    def test_simulated_trajectory_reproduces_fitness_and_plots(self) -> None:
        genome = next(iter(neat.Population(self.config).population.values()))
        fitness = self.evaluator(genome, self.config)
        trajectory = simulate_genome(genome, self.config, self.params, self.fit_config)
        q_x = instantaneous_q_x(trajectory.r[:, 2], trajectory.F[:, 0], self.params.mu)
        q_window = windowed_flow(
            trajectory.t, q_x, self.fit_config.T_warm, self.fit_config.t_total
        )
        self.assertAlmostEqual(q_window, fitness, places=14)
        self.assertLessEqual(float(np.max(np.abs(trajectory.F_drive))), self.fit_config.F_max + 1e-12)

        png = self.tmp / "trajectory.png"
        plot_trajectory(
            trajectory,
            self.params,
            self.fit_config,
            png,
            float(NEAT_OUTPUT_DEFAULTS["trajectory_span_T0"]),
        )
        self.assertGreater(png.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
