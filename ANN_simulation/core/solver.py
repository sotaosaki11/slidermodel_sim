"""
時間積分（単一ビーズ） / Time integration for one bead.

【目的 / Purpose】
    S1.2–S1.3: ばね緩和。
    S1.4: 駆動入口（既定ゼロ）。
    S1.5: 駆動あり軌道と合力履歴を保存し、流量評価に渡す。

【構成 / Contents】
    1. RelaxationConfig / RelaxationResult
    2. integrate_spring_relaxation — dr/dt = M(r) F_total
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from core.bead import BeadParameters
from core.force import DriveForce, total_force, zero_drive
from core.hydrodynamics import BareStokesMobility, WallSelfMobility

# ==========================================
# 1. 設定と結果
# ==========================================


@dataclass(frozen=True)
class RelaxationConfig:
    """
    積分設定 / Integration settings.

    Attributes
    ----------
    t_end : float
        積分終了時刻。
    rtol, atol : float
        solve_ivp の許容誤差。
    n_eval : int
        出力点数。
    mobility : {"bare", "wall"}
        壁なし / 壁あり自己移動度。
    """

    t_end: float
    rtol: float = 1e-8
    atol: float = 1e-10
    n_eval: int = 200
    mobility: Literal["bare", "wall"] = "bare"


@dataclass(frozen=True)
class RelaxationResult:
    """
    軌道と合力の結果 / Trajectory and total-force history.

    Attributes
    ----------
    t : ndarray, shape (n,)
        時刻。
    r : ndarray, shape (n, 3)
        位置。
    F : ndarray, shape (n, 3)
        各出力時刻の合力 F_spring + F_drive。
    """

    t: NDArray[np.float64]
    r: NDArray[np.float64]
    F: NDArray[np.float64]


class _MobilityLike(Protocol):
    def velocity(
        self,
        force: ArrayLike,
        position: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        ...


# ==========================================
# 2. 積分
# ==========================================


def _build_mobility(
    params: BeadParameters,
    kind: Literal["bare", "wall"],
) -> _MobilityLike:
    if kind == "bare":
        return BareStokesMobility.from_params(params)
    if kind == "wall":
        return WallSelfMobility.from_params(params)
    raise ValueError(f"Unknown mobility kind: {kind}")


def integrate_spring_relaxation(
    r_init: ArrayLike,
    params: BeadParameters,
    config: RelaxationConfig,
    drive: DriveForce = zero_drive,
) -> RelaxationResult:
    """
    ばね + 任意駆動で積分する / Integrate spring + optional drive.

    運動方程式:
        dr/dt = M(r) (F_spring + F_drive)

    Parameters
    ----------
    r_init : array_like, shape (3,)
        初期位置。
    params : BeadParameters
        ビーズパラメータ。
    config : RelaxationConfig
        積分設定。
    drive : DriveForce
        駆動。既定はゼロ。

    Returns
    -------
    RelaxationResult
        時刻・位置・合力。
    """
    r_start = np.asarray(r_init, dtype=np.float64).reshape(3)
    if float(r_start[2]) <= params.a:
        raise ValueError("initial z must be > a (bead above the wall).")

    mobility = _build_mobility(params, config.mobility)
    t_eval = np.linspace(0.0, config.t_end, config.n_eval)

    def rhs(t: float, r: NDArray[np.float64]) -> NDArray[np.float64]:
        if float(r[2]) <= params.a:
            raise ValueError("bead crossed into the wall region during integration.")
        force = total_force(t, r, params, drive=drive)
        return mobility.velocity(force, position=r)

    sol = solve_ivp(
        rhs,
        (0.0, config.t_end),
        r_start,
        method="RK45",
        t_eval=t_eval,
        rtol=config.rtol,
        atol=config.atol,
    )
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")

    t = np.asarray(sol.t, dtype=np.float64)
    r_traj = np.asarray(sol.y.T, dtype=np.float64)
    if np.any(r_traj[:, 2] <= params.a):
        raise RuntimeError("trajectory has z <= a (wall penetration).")

    forces = np.vstack(
        [total_force(float(ti), ri, params, drive=drive) for ti, ri in zip(t, r_traj)]
    )
    return RelaxationResult(t=t, r=r_traj, F=forces)
