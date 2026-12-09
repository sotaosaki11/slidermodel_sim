"""
ビーズに働く力 / Forces on a bead.

【目的 / Purpose】
    根元ばね力と、差し替え可能な駆動力の入口を提供する。
    S1.4: 駆動ゼロ。S1.5: 人による相反駆動（x 方向の周期力）。
    S1.6: 人による非相反駆動（xz 面の円形力軌道）。

【構成 / Contents】
    1. spring_force — F = -k (r - r0)
    2. DriveForce / zero_drive — 駆動の入口
    3. make_reciprocal_x_drive — F = (F0 cos(ωt), 0, 0)
    4. make_circular_xz_drive — F = (F0 cos(ωt), 0, Fz sin(ωt))
    5. total_force — F = F_spring + F_drive

【理論対応 / Theory mapping】
    - 等方復元力: F_spring = -k (r - r0)
    - 相反駆動: 時間反転で打ち消せる x 方向力 → 時間平均 Q ≈ 0 を期待
    - 非相反駆動: xz 円形力で高さ依存移動度により有効／回復が非対称 → |Q| 大
"""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from core.bead import BeadParameters

# ==========================================
# 1. ばね力
# ==========================================


def spring_force(position: ArrayLike, params: BeadParameters) -> NDArray[np.float64]:
    """
    根元への等方ばね力 / Isotropic spring force toward the root.

    Parameters
    ----------
    position : array_like, shape (3,)
        ビーズ位置 r。
    params : BeadParameters
        ばね定数と根元位置を含むパラメータ。

    Returns
    -------
    ndarray, shape (3,)
        F = -k (r - r0)。
    """
    r = np.asarray(position, dtype=np.float64).reshape(3)
    return -params.k * (r - params.root_position)


# ==========================================
# 2. 駆動の入口
# ==========================================


class DriveForce(Protocol):
    """
    駆動力の呼び出し規約 / Callable protocol for the active drive.

    後で人駆動や ANN 方策を同じシグネチャで差し替える。
    入力に隣ビーズの状態を入れない（アイデア1の前提）。
    """

    def __call__(
        self,
        t: float,
        position: ArrayLike,
        params: BeadParameters,
    ) -> NDArray[np.float64]:
        ...


def zero_drive(
    t: float,
    position: ArrayLike,
    params: BeadParameters,
) -> NDArray[np.float64]:
    """駆動ゼロ / Null drive."""
    del t, position, params
    return np.zeros(3, dtype=np.float64)


def make_reciprocal_x_drive(F_0: float, omega: float) -> DriveForce:
    """
    x 方向の相反周期駆動を返す / Reciprocal drive along x only.

    F_drive(t) = (F_0 cos(ω t), 0, 0)。
    z 方向成分がないので、高さ非対称な有効／回復にはならない。

    Parameters
    ----------
    F_0 : float
        力の振幅。
    omega : float
        角振動数。

    Returns
    -------
    DriveForce
        駆動コールバック。
    """
    if omega == 0.0:
        raise ValueError("omega must be non-zero for reciprocal drive.")

    def drive(
        t: float,
        position: ArrayLike,
        params: BeadParameters,
    ) -> NDArray[np.float64]:
        del position, params
        return np.array([F_0 * math.cos(omega * t), 0.0, 0.0], dtype=np.float64)

    return drive


def make_circular_xz_drive(
    F_0: float,
    omega: float,
    *,
    F_z: float | None = None,
) -> DriveForce:
    """
    xz 面の円形周期駆動を返す / Circular drive in the x–z force plane.

    F_drive(t) = (F_0 cos(ω t), 0, F_z sin(ω t))。
    準静的には平衡点が xz 円軌道を描き、壁付近では高さ依存移動度のため
    時間平均流量 |Q| が相反駆動より大きくなる。

    Parameters
    ----------
    F_0 : float
        x 方向振幅。
    omega : float
        角振動数。
    F_z : float, optional
        z 方向振幅。None なら F_0 と同じ。

    Returns
    -------
    DriveForce
        駆動コールバック。
    """
    if omega == 0.0:
        raise ValueError("omega must be non-zero for circular xz drive.")
    amp_z = float(F_0 if F_z is None else F_z)

    def drive(
        t: float,
        position: ArrayLike,
        params: BeadParameters,
    ) -> NDArray[np.float64]:
        del position, params
        return np.array(
            [F_0 * math.cos(omega * t), 0.0, amp_z * math.sin(omega * t)],
            dtype=np.float64,
        )

    return drive


# ==========================================
# 3. 合力
# ==========================================



def total_force(
    t: float,
    position: ArrayLike,
    params: BeadParameters,
    drive: DriveForce = zero_drive,
) -> NDArray[np.float64]:
    """
    ばね + 駆動の合力 / Spring plus drive force.

    Parameters
    ----------
    t : float
        時刻。
    position : array_like, shape (3,)
        ビーズ位置。
    params : BeadParameters
        パラメータ。
    drive : DriveForce
        駆動。既定は zero_drive。

    Returns
    -------
    ndarray, shape (3,)
        F_spring + F_drive。
    """
    return spring_force(position, params) + np.asarray(
        drive(t, position, params), dtype=np.float64
    ).reshape(3)
