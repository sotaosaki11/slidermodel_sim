"""
閉ループ積分（方策 → 力 → 運動 → 観測）/ Closed-loop integration.

【目的 / Purpose】
    S2.2a: 速度を観測に含む方策を積分する。速度は力で決まるため、連続時間では
    「力 → 速度 → 力」の代数ループになる。Hartl et al. 2021 と同様に、方策を
    制御刻み Δt_c ごとに呼び、その間は駆動力を一定に保つ（ゼロ次ホールド）。

【構成 / Contents】
    1. ClosedLoopConfig / ClosedLoopResult
    2. integrate_closed_loop — ZOH + 固定刻み RK4

【理論対応 / Theory mapping】
    - 運動方程式: dr/dt = M(r) (F_spring(r) + F_drive,i)、t ∈ [t_i, t_i + Δt_c)
    - 観測: d_i = r_i - r0、v_i = (r_i - r_{i-1}) / Δt_c（v_0 = 0）
    - 固定刻みにするのは、NEAT で多数回呼ぶため（solve_ivp の適応刻みは遅い）。

【近似の限界 / Limitations】
    - ZOH により、連続時間の方策とは O(Δt_c) の差が出る。既定は Hartl に合わせた
      Δt_c = T_0。刻みを粗くするほど誤差が増える（最小プローブ: 速度を使う単純な方策で
      T_0 のとき ~1e-5、2 T_0 のとき ~1e-3）。
    - 壁への侵入（z ≤ a）は例外にせず penetrated=True で打ち切る（学習で個体を
      落とすだけにするため）。
    - 方策の生出力は各成分を [-F_max, F_max] にクリップしてから積分に使う。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from core.bead import BeadParameters
from core.force import spring_force
from core.hydrodynamics import BareStokesMobility, WallSelfMobility
from core.policy import Observation, Policy

# ==========================================
# 1. 設定と結果
# ==========================================


@dataclass(frozen=True)
class ClosedLoopConfig:
    """
    閉ループ積分の設定 / Closed-loop integration settings.

    Attributes
    ----------
    t_end : float
        積分終了時刻（周期ではなく物理時間で与える）。
    dt_control : float
        方策を呼ぶ刻み Δt_c。
    n_substeps : int
        1 制御刻みあたりの RK4 ステップ数。
    F_max : float
        駆動力の各成分の上限。Policy 出力をこの値でクリップする。
    mobility : {"bare", "wall"}
        移動度。
    """

    t_end: float
    dt_control: float
    n_substeps: int
    F_max: float
    mobility: Literal["bare", "wall"] = "wall"

    def __post_init__(self) -> None:
        if self.t_end <= 0.0:
            raise ValueError("t_end must be positive.")
        if self.dt_control <= 0.0:
            raise ValueError("dt_control must be positive.")
        if self.n_substeps < 1:
            raise ValueError("n_substeps must be >= 1.")
        if self.F_max <= 0.0:
            raise ValueError("F_max must be positive.")


@dataclass(frozen=True)
class ClosedLoopResult:
    """
    閉ループ積分の結果 / Closed-loop trajectory.

    サンプルは RK4 の各サブステップ端。区間 [t_i, t_{i+1}) の点は駆動 F_drive,i を
    使い、制御境界の点は新しく選んだ駆動で記録する。

    Attributes
    ----------
    t : ndarray, shape (n,)
        時刻。
    r : ndarray, shape (n, 3)
        位置。
    F : ndarray, shape (n, 3)
        合力 F_spring + F_drive。
    F_drive : ndarray, shape (n, 3)
        その時刻に保持していた駆動力。
    penetrated : bool
        z ≤ a に達して打ち切ったか。
    """

    t: NDArray[np.float64]
    r: NDArray[np.float64]
    F: NDArray[np.float64]
    F_drive: NDArray[np.float64]
    penetrated: bool


# ==========================================
# 2. 積分
# ==========================================


def _build_mobility(
    params: BeadParameters,
    kind: Literal["bare", "wall"],
) -> BareStokesMobility | WallSelfMobility:
    if kind == "bare":
        return BareStokesMobility.from_params(params)
    if kind == "wall":
        return WallSelfMobility.from_params(params)
    raise ValueError(f"Unknown mobility kind: {kind}")


def integrate_closed_loop(
    policy: Policy,
    params: BeadParameters,
    config: ClosedLoopConfig,
    r_init: ArrayLike | None = None,
) -> ClosedLoopResult:
    """
    方策を閉ループで積分する / Integrate a policy in closed loop.

    Parameters
    ----------
    policy : Policy
        観測（変位・速度）→ 駆動力。
    params : BeadParameters
        ビーズパラメータ。
    config : ClosedLoopConfig
        積分設定。
    r_init : array_like, shape (3,), optional
        初期位置。None なら根元。

    Returns
    -------
    ClosedLoopResult
        軌道・合力・駆動・壁侵入フラグ。

    Raises
    ------
    ValueError
        初期位置が壁内、または方策出力が有限でない場合。
    """
    r = (
        params.root_position.copy()
        if r_init is None
        else np.asarray(r_init, dtype=np.float64).reshape(3).copy()
    )
    if float(r[2]) <= params.a:
        raise ValueError("initial z must be > a (bead above the wall).")

    mobility = _build_mobility(params, config.mobility)
    n_control = int(np.ceil(config.t_end / config.dt_control - 1e-12))
    h = config.dt_control / config.n_substeps

    def rhs(pos: NDArray[np.float64], f_drive: NDArray[np.float64]) -> NDArray[np.float64]:
        return mobility.velocity(spring_force(pos, params) + f_drive, position=pos)

    def call_policy(pos: NDArray[np.float64], vel: NDArray[np.float64]) -> NDArray[np.float64]:
        obs = Observation(displacement=pos - params.root_position, velocity=vel.copy())
        f = np.asarray(policy(obs), dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(f)):
            raise ValueError("policy returned a non-finite drive force.")
        # Hartl と同様: 物理に入る駆動は各成分 |F_i| ≤ F_max
        return np.clip(f, -config.F_max, config.F_max)

    n_max = n_control * config.n_substeps + 1
    t_hist = np.empty(n_max, dtype=np.float64)
    r_hist = np.empty((n_max, 3), dtype=np.float64)
    fd_hist = np.empty((n_max, 3), dtype=np.float64)

    velocity = np.zeros(3, dtype=np.float64)
    f_drive = call_policy(r, velocity)
    t_hist[0] = 0.0
    r_hist[0] = r
    fd_hist[0] = f_drive
    n_rec = 1
    penetrated = False

    for _ in range(n_control):
        r_start = r.copy()
        for _ in range(config.n_substeps):
            k1 = rhs(r, f_drive)
            r2 = r + 0.5 * h * k1
            if r2[2] <= params.a:
                penetrated = True
                break
            k2 = rhs(r2, f_drive)
            r3 = r + 0.5 * h * k2
            if r3[2] <= params.a:
                penetrated = True
                break
            k3 = rhs(r3, f_drive)
            r4 = r + h * k3
            if r4[2] <= params.a:
                penetrated = True
                break
            k4 = rhs(r4, f_drive)
            r = r + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if r[2] <= params.a:
                penetrated = True
                break
            t_hist[n_rec] = n_rec * h
            r_hist[n_rec] = r
            fd_hist[n_rec] = f_drive
            n_rec += 1
        if penetrated:
            break
        velocity = (r - r_start) / config.dt_control
        f_drive = call_policy(r, velocity)
        fd_hist[n_rec - 1] = f_drive

    t_out = t_hist[:n_rec].copy()
    r_out = r_hist[:n_rec].copy()
    fd_out = fd_hist[:n_rec].copy()
    springs = -params.k * (r_out - params.root_position)
    return ClosedLoopResult(
        t=t_out,
        r=r_out,
        F=springs + fd_out,
        F_drive=fd_out,
        penetrated=penetrated,
    )
