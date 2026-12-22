"""
NEAT による方策の学習 / Policy learning with NEAT (neat-python).

【目的 / Purpose】
    S2.3b: 1 本のビーズの閉ループ適応度（窓付き流量）を NEAT で最大化する。
    ゲノム → ネットワーク → NetworkPolicy → evaluate_policy → 適応度、の流れをつなぎ、
    世代ごとの統計（平均・標準偏差・最大・最小）と最良個体を記録する。

【構成 / Contents】
    1. plain_tanh / register_activations — tanh(x) を neat-python に登録
    2. build_config_text / load_neat_config — NEAT_DEFAULTS から neat-python の設定を作る
    3. GenomeEvaluator — ゲノム 1 個の適応度（並列ワーカーでも使える）
    4. HistoryRecorder — 世代ごとの統計を集める reporter
    5. run_neat — 1 回の学習（直列／並列評価）
    6. genome_summary / simulate_genome — 最良個体の構造の要約と、軌道の再現

【設計（ユーザー確認済み）/ Confirmed design】
    - ライブラリ: neat-python。活性化は tanh(x) のみ（標準の tanh(2.5x) は使わない）、集約は和のみ。
    - ネットワークは記憶なしのフィードフォワード。入力 4・出力 2（core/network_policy.py）。
    - 個体の評価は互いに独立。`workers` 個のプロセスで並列評価する（cilia_simulation と同じ考え方）。
    - 評価は決定的（初期位置は根元から固定）。同じ乱数種なら同じ学習経過になる。
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import neat
import numpy as np
from neat.reporting import BaseReporter

from core.bead import BeadParameters
from core.closed_loop import ClosedLoopResult, integrate_closed_loop
from core.fitness import FitnessConfig, evaluate_policy
from core.network_policy import N_INPUTS, N_OUTPUTS, NetworkPolicy

logger = logging.getLogger(__name__)

ACTIVATION_NAME = "tanh_plain"  # NEAT_DEFAULTS["activation"] と同じ名前で登録する

# ==========================================
# 1. 活性化関数
# ==========================================


def plain_tanh(z: float) -> float:
    """
    tanh(z)。neat-python 標準の tanh(2.5 z) と区別する。

    Hartl et al. の式 F = F_0 tanh(W·X + b) と同じ形にして、重みの値を比べられるようにする。
    """
    return math.tanh(z)


def register_activations(config: neat.Config) -> None:
    """neat-python の設定に plain_tanh を登録する / Register tanh(x)."""
    config.genome_config.add_activation(ACTIVATION_NAME, plain_tanh)


# ==========================================
# 2. 設定
# ==========================================


def build_config_text(
    settings: Mapping[str, Any],
    pop_size: int,
    seed: int,
) -> str:
    """
    NEAT_DEFAULTS から neat-python の設定ファイルの中身を作る / Build the config text.

    Parameters
    ----------
    settings : mapping
        config.default_params.NEAT_DEFAULTS（個体数などは引数で上書きできる）。
    pop_size : int
        個体数（settings の値を CLI で上書きする場合に使う）。
    seed : int
        乱数種。再現性のために設定ファイルへ書き込む。

    Returns
    -------
    str
        neat-python の設定ファイル形式の文字列。
    """
    s = settings
    # 応答（response）は 1 に固定して変異させない（ノードの出力を重みだけで決める）。
    # Node response is fixed to 1.0 and never mutated (weights and bias only).
    return f"""[NEAT]
fitness_criterion     = max
fitness_threshold     = 0.0
pop_size              = {pop_size}
reset_on_extinction   = False
no_fitness_termination = True
seed                  = {seed}

[DefaultGenome]
num_inputs            = {N_INPUTS}
num_hidden            = 0
num_outputs           = {N_OUTPUTS}
feed_forward          = True
initial_connection    = {s["initial_connection"]}

compatibility_disjoint_coefficient = {s["compat_disjoint_coeff"]}
compatibility_weight_coefficient   = {s["compat_weight_coeff"]}

conn_add_prob         = {s["conn_add_prob"]}
conn_delete_prob      = {s["conn_delete_prob"]}
node_add_prob         = {s["node_add_prob"]}
node_delete_prob      = {s["node_delete_prob"]}
single_structural_mutation = False

activation_default    = {s["activation"]}
activation_options    = {s["activation"]}
activation_mutate_rate = 0.0
aggregation_default   = {s["aggregation"]}
aggregation_options   = {s["aggregation"]}
aggregation_mutate_rate = 0.0

bias_init_mean        = {s["bias_init_mean"]}
bias_init_stdev       = {s["bias_init_stdev"]}
bias_max_value        = {s["bias_max"]}
bias_min_value        = {s["bias_min"]}
bias_mutate_power     = {s["bias_mutate_power"]}
bias_mutate_rate      = {s["bias_mutate_rate"]}
bias_replace_rate     = {s["bias_replace_rate"]}

response_init_mean    = 1.0
response_init_stdev   = 0.0
response_max_value    = 1.0
response_min_value    = 1.0
response_mutate_power = 0.0
response_mutate_rate  = 0.0
response_replace_rate = 0.0

weight_init_mean      = {s["weight_init_mean"]}
weight_init_stdev     = {s["weight_init_stdev"]}
weight_max_value      = {s["weight_max"]}
weight_min_value      = {s["weight_min"]}
weight_mutate_power   = {s["weight_mutate_power"]}
weight_mutate_rate    = {s["weight_mutate_rate"]}
weight_replace_rate   = {s["weight_replace_rate"]}

enabled_default       = True
enabled_mutate_rate   = {s["enabled_mutate_rate"]}

[DefaultSpeciesSet]
compatibility_threshold = {s["compat_threshold"]}

[DefaultStagnation]
species_fitness_func  = max
max_stagnation        = {s["max_stagnation"]}
species_elitism       = {s["species_elitism"]}

[DefaultReproduction]
elitism               = {s["elitism"]}
survival_threshold    = {s["survival_threshold"]}
min_species_size      = {s["min_species_size"]}
"""


def load_neat_config(config_path: Path | str) -> neat.Config:
    """設定ファイルを読み、plain_tanh を登録して返す / Load config and register tanh."""
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )
    register_activations(config)
    return config


# ==========================================
# 3. 適応度の評価
# ==========================================


@dataclass(frozen=True)
class GenomeEvaluator:
    """
    ゲノム 1 個の適応度（窓付き流量）を返す / Fitness of one genome.

    Attributes
    ----------
    params : BeadParameters
        ビーズの物理パラメータ。
    fit_config : FitnessConfig
        評価窓・力の上限・壁侵入ペナルティ。
    """

    params: BeadParameters
    fit_config: FitnessConfig

    def __call__(self, genome: neat.DefaultGenome, config: neat.Config) -> float:
        """ゲノム → ネットワーク → 方策 → 閉ループ適応度 / genome -> fitness."""
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        policy = NetworkPolicy(net.activate, self.params, self.fit_config.F_max)
        fitness = evaluate_policy(policy, self.params, self.fit_config).fitness
        if not math.isfinite(fitness):
            raise ValueError(f"non-finite fitness for genome {genome.key}: {fitness}")
        return float(fitness)


# 並列ワーカーが持つ共有物（fork で引き継ぐ。タスクごとにゲノムだけを送る）。
_WORKER_STATE: dict[str, Any] = {}


def _init_worker(evaluator: GenomeEvaluator, config: neat.Config) -> None:
    _WORKER_STATE["evaluator"] = evaluator
    _WORKER_STATE["config"] = config


def _evaluate_in_worker(genome: neat.DefaultGenome) -> float:
    return _WORKER_STATE["evaluator"](genome, _WORKER_STATE["config"])


# ==========================================
# 4. 世代ごとの記録
# ==========================================


@dataclass
class GenerationRecord:
    """
    1 世代の統計 / Statistics of one generation.

    Attributes
    ----------
    generation : int
        世代番号（0 始まり）。
    mean, std, max, min : float
        その世代の全個体の適応度の平均・標準偏差（ddof=0）・最大・最小。
        壁侵入の個体は wall_penalty を値として含む。
    n_wall : int
        壁侵入（wall_penalty）になった個体数。
    best_n_connections, best_n_hidden : int
        その世代の最良個体の、出力に効く結合数・隠れニューロン数（effective_structure）。
    n_species : int
        種の数。
    elapsed_s : float
        その世代にかかった時間 [s]。
    """

    generation: int
    mean: float
    std: float
    max: float
    min: float
    n_wall: int
    best_n_connections: int
    best_n_hidden: int
    n_species: int
    elapsed_s: float


def effective_structure(
    genome: neat.DefaultGenome, config: neat.Config
) -> tuple[list[int], list[tuple[int, int]]]:
    """
    出力に実際に効く隠れニューロンと結合 / Hidden nodes and connections that matter.

    遺伝子には、無効な結合や、出力へ届かない経路の隠れニューロンも残る
    （NEAT は交叉で結合を無効のまま引き継ぐため）。ここでは、有効な結合だけをたどって
    入力から到達でき、かつ出力へ到達できるものだけを「効く」とみなす。

    Returns
    -------
    hidden : list of int
        効く隠れニューロンのキー（昇順）。
    connections : list of (int, int)
        効く結合 (入力側のキー, 出力側のキー)。有効で、始点が入力から到達でき、
        終点が出力へ到達できるもの（昇順）。
    """
    genome_config = config.genome_config
    enabled = [key for key, conn in genome.connections.items() if conn.enabled]

    def reachable(starts, edges) -> set[int]:
        seen = set(starts)
        frontier = list(starts)
        while frontier:
            node = frontier.pop()
            for a, b in edges:
                if a == node and b not in seen:
                    seen.add(b)
                    frontier.append(b)
        return seen

    from_inputs = reachable(genome_config.input_keys, enabled)
    to_outputs = reachable(genome_config.output_keys, [(b, a) for a, b in enabled])
    connections = sorted(
        (a, b) for a, b in enabled if a in from_inputs and b in to_outputs
    )
    special = set(genome_config.input_keys) | set(genome_config.output_keys)
    hidden = sorted(
        key for key in genome.nodes if key not in special and key in from_inputs and key in to_outputs
    )
    return hidden, connections


def count_structure(genome: neat.DefaultGenome, config: neat.Config) -> tuple[int, int]:
    """出力に効く結合数と隠れニューロン数 / (effective connections, effective hidden neurons)."""
    hidden, connections = effective_structure(genome, config)
    return len(connections), len(hidden)


@dataclass
class HistoryRecorder(BaseReporter):
    """世代ごとの統計を集める neat-python の reporter / Collect per-generation stats."""

    wall_penalty: float
    records: list[GenerationRecord] = field(default_factory=list)
    _generation: int = 0
    _t_start: float = 0.0

    def start_generation(self, generation: int) -> None:
        self._generation = generation
        self._t_start = time.perf_counter()

    def post_evaluate(self, config, population, species, best_genome) -> None:
        fits = np.array([g.fitness for g in population.values()], dtype=np.float64)
        n_conn, n_hidden = count_structure(best_genome, config)
        record = GenerationRecord(
            generation=self._generation,
            mean=float(fits.mean()),
            std=float(fits.std()),
            max=float(fits.max()),
            min=float(fits.min()),
            n_wall=int(np.sum(fits == self.wall_penalty)),
            best_n_connections=n_conn,
            best_n_hidden=n_hidden,
            n_species=len(species.species),
            elapsed_s=time.perf_counter() - self._t_start,
        )
        self.records.append(record)
        logger.info(
            "gen %4d  mean %+.4e  std %.2e  max %+.4e  wall %3d  conn %2d  hidden %d  species %2d  %.2fs",
            record.generation,
            record.mean,
            record.std,
            record.max,
            record.n_wall,
            record.best_n_connections,
            record.best_n_hidden,
            record.n_species,
            record.elapsed_s,
        )


# ==========================================
# 5. 学習の実行
# ==========================================


@dataclass
class NeatRunResult:
    """
    1 回の学習の結果 / Result of one NEAT run.

    Attributes
    ----------
    records : list of GenerationRecord
        世代ごとの統計。
    best_genome : neat.DefaultGenome
        全世代を通じて最も適応度が高かった個体。
    best_generation : int
        その個体が最初に現れた世代。
    config : neat.Config
        学習に使った設定。
    """

    records: list[GenerationRecord]
    best_genome: neat.DefaultGenome
    best_generation: int
    config: neat.Config


def run_neat(
    config: neat.Config,
    evaluator: GenomeEvaluator,
    n_generations: int,
    workers: int = 1,
) -> NeatRunResult:
    """
    NEAT を n_generations 世代回す / Run NEAT for n generations.

    Parameters
    ----------
    config : neat.Config
        load_neat_config の戻り値（乱数種は設定ファイル内の seed）。
    evaluator : GenomeEvaluator
        個体の評価器。
    n_generations : int
        世代数。
    workers : int
        並列評価のプロセス数。1 なら直列。

    Returns
    -------
    NeatRunResult
        世代ごとの統計と最良個体。
    """
    if n_generations < 1:
        raise ValueError("n_generations must be at least 1.")
    if workers < 1:
        raise ValueError("workers must be at least 1.")

    population = neat.Population(config)
    recorder = HistoryRecorder(wall_penalty=evaluator.fit_config.wall_penalty)
    population.add_reporter(recorder)

    pool = None
    if workers > 1:
        context = multiprocessing.get_context("fork")
        pool = context.Pool(workers, initializer=_init_worker, initargs=(evaluator, config))

    def evaluate_population(genomes, cfg) -> None:
        if pool is None:
            for _, genome in genomes:
                genome.fitness = evaluator(genome, cfg)
            return
        fitnesses = pool.map(_evaluate_in_worker, [genome for _, genome in genomes], chunksize=1)
        for (_, genome), fitness in zip(genomes, fitnesses):
            genome.fitness = fitness

    try:
        population.run(evaluate_population, n_generations)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    best = population.best_genome
    best_generation = next(
        r.generation for r in recorder.records if r.max >= best.fitness
    )
    return NeatRunResult(
        records=recorder.records,
        best_genome=best,
        best_generation=best_generation,
        config=config,
    )


# ==========================================
# 6. 個体の構造の要約
# ==========================================


def genome_summary(genome: neat.DefaultGenome, config: neat.Config) -> dict[str, Any]:
    """
    ネットワーク構造を JSON 化できる辞書にする / Structure of a genome as a dict.

    Returns
    -------
    dict
        fitness、入力キー（負の整数）、出力キー（0, 1）、各ノードのバイアスと活性化、
        各結合の重みと有効/無効。
    """
    genome_config = config.genome_config
    return {
        "fitness": genome.fitness,
        "input_keys": list(genome_config.input_keys),
        "output_keys": list(genome_config.output_keys),
        "nodes": {
            str(key): {"bias": node.bias, "activation": node.activation}
            for key, node in sorted(genome.nodes.items())
        },
        "connections": [
            {"from": key[0], "to": key[1], "weight": conn.weight, "enabled": conn.enabled}
            for key, conn in sorted(genome.connections.items())
        ],
    }


def simulate_genome(
    genome: neat.DefaultGenome,
    config: neat.Config,
    params: BeadParameters,
    fit_config: FitnessConfig,
) -> ClosedLoopResult:
    """
    個体の軌道を、適応度の評価と同じ閉ループ積分で再現する / Re-run a genome for plotting.

    Returns
    -------
    ClosedLoopResult
        時刻・位置・合力・駆動力（評価と同じ設定・同じ初期位置 = 根元）。
    """
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    policy = NetworkPolicy(net.activate, params, fit_config.F_max)
    return integrate_closed_loop(policy, params, fit_config.closed_loop_config())
