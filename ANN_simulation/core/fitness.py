"""
適応度（窓付き符号付き流量）/ Fitness as windowed signed flow rate.

【目的 / Purpose】
    S2.2b: 方策の良さを、運動の周期と切り離した固定の物理時間窓で測る。
    Hartl et al. (PNAS 2021) の v̄ = x_c(T_I)/T_I に対応する量を、流量で定義する。

【構成 / Contents】
    1. cumulative_volume / windowed_flow — 累積体積と窓平均
    2. FitnessConfig / FitnessResult
    3. evaluate_policy — 閉ループ方策の評価
    4. evaluate_trajectory — 開ループ（人駆動）軌道に同じ定義を適用

【理論対応 / Theory mapping】
    - 累積体積: V(t) = ∫_0^t q_x dt'、q_x = z F_x / (π μ)
    - 適応度: F = [V(T_w + T_eval) - V(T_w)] / T_eval（+x 向き固定・符号付き）
    - T_w, T_eval は T_0 の倍数。周期 T は使わない。
    - 窓が周期の整数倍でないことによる誤差は |ΔF| ≤ (max Ṽ - min Ṽ) / T_eval
      （Ṽ = V - F t の周期成分）。T_eval を周期より十分長く取って抑える。
    - 前半・後半窓の値を併記し、差が大きければ「非定常 or 周期が長すぎる」と判断する。

【ペナルティ / Penalties】
    - 壁侵入（z ≤ a）: fitness = wall_penalty
    - 駆動力の上限は閉ループ側でクリップする（はみ出しを適応度ペナルティにはしない）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from core.bead import BeadParameters
from core.closed_loop import ClosedLoopConfig, integrate_closed_loop
from core.flow_rate import instantaneous_q_x
from core.policy import Policy

# ==========================================
# 1. 累積体積と窓平均
# ==========================================


def cumulative_volume(t: ArrayLike, q_x: ArrayLike) -> NDArray[np.float64]:
    """
    累積体積 V(t) = ∫_0^t q_x dt'（台形則）/ Cumulative pumped volume.

    Parameters
    ----------
    t : array_like, shape (n,)
        単調増加の時刻。
    q_x : array_like, shape (n,)
        瞬時流量。

    Returns
    -------
    ndarray, shape (n,)
        V(t_i)（V(t_0) = 0）。
    """
    t_arr = np.asarray(t, dtype=np.float64)
    q_arr = np.asarray(q_x, dtype=np.float64)
    if t_arr.ndim != 1 or q_arr.shape != t_arr.shape:
        raise ValueError("t and q_x must be 1D arrays of the same shape.")
    volume = np.zeros_like(t_arr)
    if t_arr.size > 1:
        volume[1:] = np.cumsum(0.5 * (q_arr[1:] + q_arr[:-1]) * np.diff(t_arr))
    return volume


def windowed_flow(
    t: ArrayLike,
    q_x: ArrayLike,
    t_start: float,
    t_stop: float,
) -> float:
    """
    窓 [t_start, t_stop] の平均流量 / Mean flow rate over a window.

    窓端はサンプル点に一致しなくてよい（V を線形補間）。周期は使わない。

    Returns
    -------
    float
        [V(t_stop) - V(t_start)] / (t_stop - t_start)。
    """
    t_arr = np.asarray(t, dtype=np.float64)
    if t_stop <= t_start:
        raise ValueError("t_stop must be greater than t_start.")
    if t_start < t_arr[0] - 1e-12 or t_stop > t_arr[-1] + 1e-12:
        raise ValueError("window lies outside the sampled time range.")
    volume = cumulative_volume(t_arr, q_x)
    v_start, v_stop = np.interp([t_start, t_stop], t_arr, volume)
    return float((v_stop - v_start) / (t_stop - t_start))


# ==========================================
# 2. 設定と結果
# ==========================================


@dataclass(frozen=True)
class FitnessConfig:
    """
    適応度の評価設定（物理時間）/ Fitness evaluation settings.

    Attributes
    ----------
    T_warm : float
        捨てる助走時間 T_w。
    T_eval : float
        評価窓 T_eval。
    dt_control : float
        閉ループの制御刻み。
    n_substeps : int
        RK4 サブステップ数。
    F_max : float
        駆動力の各成分の上限（閉ループでクリップ）。
    wall_penalty : float
        壁侵入時の適応度。
    mobility : {"bare", "wall"}
        移動度。
    """

    T_warm: float
    T_eval: float
    dt_control: float
    n_substeps: int
    F_max: float
    wall_penalty: float
    mobility: Literal["bare", "wall"] = "wall"

    def __post_init__(self) -> None:
        if self.T_warm < 0.0:
            raise ValueError("T_warm must be non-negative.")
        if self.T_eval <= 0.0:
            raise ValueError("T_eval must be positive.")
        if self.F_max <= 0.0:
            raise ValueError("F_max must be positive.")

    @classmethod
    def from_T0_units(
        cls,
        params: BeadParameters,
        values: Mapping[str, float],
        mobility: Literal["bare", "wall"] = "wall",
    ) -> FitnessConfig:
        """
        T_0 単位の辞書（EVAL_DEFAULTS）から作る / Build from T_0-scaled values.
        """
        t0 = params.T_0
        return cls(
            T_warm=float(values["T_warm_T0"]) * t0,
            T_eval=float(values["T_eval_T0"]) * t0,
            dt_control=float(values["dt_control_T0"]) * t0,
            n_substeps=int(values["n_substeps"]),
            F_max=float(values["F_max"]),
            wall_penalty=float(values["wall_penalty"]),
            mobility=mobility,
        )

    @property
    def t_total(self) -> float:
        """必要な積分時間 T_w + T_eval / Total integration time."""
        return self.T_warm + self.T_eval

    def closed_loop_config(self) -> ClosedLoopConfig:
        """
        この評価と同じ閉ループ積分設定 / The closed-loop settings used by this evaluation.

        適応度の評価と軌道の再現（作図用）で同じ積分を使うために 1 か所にまとめる。
        """
        return ClosedLoopConfig(
            t_end=self.t_total,
            dt_control=self.dt_control,
            n_substeps=self.n_substeps,
            F_max=self.F_max,
            mobility=self.mobility,
        )


@dataclass(frozen=True)
class FitnessResult:
    """
    評価結果 / Fitness evaluation result.

    Attributes
    ----------
    fitness : float
        学習で使う値。正常時は Q、壁侵入時は wall_penalty。
    Q : float
        窓全体の平均流量（侵入で窓まで届かなければ NaN）。
    Q_first_half, Q_second_half : float
        窓の前半・後半の平均流量（定常性の診断）。
    penetrated : bool
        壁侵入したか。
    max_abs_drive : float
        駆動力成分の最大絶対値（閉ループでは ≤ F_max）。
    """

    fitness: float
    Q: float
    Q_first_half: float
    Q_second_half: float
    penetrated: bool
    max_abs_drive: float


def _summarize(
    t: NDArray[np.float64],
    r: NDArray[np.float64],
    F: NDArray[np.float64],
    F_drive: NDArray[np.float64],
    penetrated: bool,
    params: BeadParameters,
    config: FitnessConfig,
) -> FitnessResult:
    max_abs_drive = float(np.max(np.abs(F_drive))) if F_drive.size else 0.0
    reached = (not penetrated) and t[-1] >= config.t_total - 1e-9

    if reached:
        q_x = instantaneous_q_x(r[:, 2], F[:, 0], params.mu)
        t_w = config.T_warm
        t_mid = t_w + 0.5 * config.T_eval
        t_end = config.t_total
        Q = windowed_flow(t, q_x, t_w, t_end)
        Q_first = windowed_flow(t, q_x, t_w, t_mid)
        Q_second = windowed_flow(t, q_x, t_mid, t_end)
    else:
        Q = Q_first = Q_second = math.nan

    return FitnessResult(
        fitness=Q if reached else config.wall_penalty,
        Q=Q,
        Q_first_half=Q_first,
        Q_second_half=Q_second,
        penetrated=penetrated,
        max_abs_drive=max_abs_drive,
    )


# ==========================================
# 3. 閉ループ方策の評価
# ==========================================


def evaluate_policy(
    policy: Policy,
    params: BeadParameters,
    config: FitnessConfig,
    r_init: ArrayLike | None = None,
) -> FitnessResult:
    """
    方策を閉ループで積分し、適応度を返す / Evaluate a policy's fitness.

    Parameters
    ----------
    policy : Policy
        観測（変位・速度）→ 駆動力。
    params : BeadParameters
        ビーズパラメータ。
    config : FitnessConfig
        評価設定。
    r_init : array_like, optional
        初期位置。None なら根元。

    Returns
    -------
    FitnessResult
        適応度と診断量。
    """
    result = integrate_closed_loop(
        policy,
        params,
        config.closed_loop_config(),
        r_init=r_init,
    )
    return _summarize(
        result.t, result.r, result.F, result.F_drive, result.penetrated, params, config
    )


# ==========================================
# 4. 開ループ軌道の評価
# ==========================================


def evaluate_trajectory(
    t: ArrayLike,
    r: ArrayLike,
    F: ArrayLike,
    params: BeadParameters,
    config: FitnessConfig,
) -> FitnessResult:
    """
    既存の軌道（人駆動など）に同じ窓定義を適用する / Score a given trajectory.

    駆動力は F - F_spring から復元する。積分時間は T_w + T_eval 以上が必要。
    """
    t_arr = np.asarray(t, dtype=np.float64)
    r_arr = np.asarray(r, dtype=np.float64)
    f_arr = np.asarray(F, dtype=np.float64)
    if t_arr[-1] < config.t_total - 1e-9:
        raise ValueError("trajectory is shorter than T_warm + T_eval.")
    f_drive = f_arr + params.k * (r_arr - params.root_position)
    penetrated = bool(np.any(r_arr[:, 2] <= params.a))
    return _summarize(t_arr, r_arr, f_arr, f_drive, penetrated, params, config)
