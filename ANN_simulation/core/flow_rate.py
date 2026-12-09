"""
瞬時流量と時間平均流量 / Instantaneous and averaged flow rate.

【目的 / Purpose】
    ビーズの高さ z と x 方向力 F_x から、壁際ポンプの流量指標を評価する。
    S1.5 で相反駆動の Q≈0、S1.6 で非相反の Q≠0 を見る。

【構成 / Contents】
    1. instantaneous_q_x — q_x = z F_x / (π μ)
    2. average_Q — 指定時間窓の平均
    3. reference_flow_scale — |Q| 判定のスケール

【理論対応 / Theory mapping】
    - 生体工学研究I §2.3 / 論文式(2.61)系:
      単一粒子では q_x = z F_x / (π μ)（2体は Σ z_i F_x,i / (π μ)）。
    - cilia_simulation の単一スライダーは基準高さ h を使うが、
      自由ビーズでは瞬時の z(t) を使う。
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

# ==========================================
# 1. 瞬時流量
# ==========================================


def instantaneous_q_x(
    z: ArrayLike,
    F_x: ArrayLike,
    mu: float,
) -> NDArray[np.float64]:
    """
    瞬時流量 q_x = z F_x / (π μ) / Instantaneous flow rate.

    Parameters
    ----------
    z : array_like
        ビーズ高さ。
    F_x : array_like
        x 方向合力。
    mu : float
        粘性率。

    Returns
    -------
    ndarray
        q_x(t)。
    """
    if mu <= 0.0:
        raise ValueError("mu must be positive.")
    z_arr = np.asarray(z, dtype=np.float64)
    fx_arr = np.asarray(F_x, dtype=np.float64)
    return (z_arr * fx_arr) / (math.pi * mu)


# ==========================================
# 2. 平均流量
# ==========================================


def average_Q(
    t: ArrayLike,
    q_x: ArrayLike,
    *,
    t_start: float | None = None,
) -> float:
    """
    時間平均流量 / Time-averaged flow rate over [t_start, t_end].

    Parameters
    ----------
    t : array_like
        時刻（単調増加）。
    q_x : array_like
        瞬時流量。
    t_start : float, optional
        平均開始時刻。None なら全区間。

    Returns
    -------
    float
        (1/Δt) ∫ q_x dt（台形則）。
    """
    t_arr = np.asarray(t, dtype=np.float64)
    q_arr = np.asarray(q_x, dtype=np.float64)
    if t_arr.ndim != 1 or q_arr.shape != t_arr.shape:
        raise ValueError("t and q_x must be 1D arrays of the same shape.")
    if t_arr.size < 2:
        raise ValueError("need at least two samples to average.")

    if t_start is None:
        mask = np.ones(t_arr.shape, dtype=bool)
    else:
        mask = t_arr >= float(t_start)
        if np.count_nonzero(mask) < 2:
            raise ValueError("averaging window has fewer than two samples.")

    t_win = t_arr[mask]
    q_win = q_arr[mask]
    dt = float(t_win[-1] - t_win[0])
    if dt <= 0.0:
        raise ValueError("averaging window has non-positive duration.")
    trapz = getattr(np, "trapezoid", np.trapz)
    return float(trapz(q_win, t_win) / dt)


def reference_flow_scale(F_0: float, h: float, mu: float) -> float:
    """
    |Q| 判定用スケール F_0 h / (π μ) / Reference scale for Q≈0 checks.

    cilia_simulation の QZeroCheck と同じオーダー比較用。
    """
    if mu <= 0.0:
        raise ValueError("mu must be positive.")
    return abs(F_0) * abs(h) / (math.pi * mu)
