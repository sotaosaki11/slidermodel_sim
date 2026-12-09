"""
局所方策のインターフェース / Local policy interface.

【目的 / Purpose】
    S2.1: 「観測 → 駆動力」の規約を定める。観測に隣ビーズは入れない（アイデア1）。
    S2.2a: 観測から時刻を除き、変位と速度だけにする（Hartl et al. 2021 と同型）。
        時計を入力しないので、周期運動は状態フィードバックの結果として現れる。
        人駆動（時刻依存の開ループ）は Policy ではなく core/force.py の基準駆動として扱う。

【構成 / Contents】
    1. Observation / build_observation — 自ビーズの変位と速度
    2. Policy — 観測 → F_drive の呼び出し規約
    3. policy_to_drive — 速度を使わない方策の連続時間版（検証用）

【理論対応 / Theory mapping】
    - 入力: d = r - r0、v = dr/dt（制御刻みの差分）。時刻 t・隣の状態は見ない。
    - 出力: 駆動力 F_drive。ばね力は total_force 側で加算する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from core.bead import BeadParameters
from core.force import DriveForce

# ==========================================
# 1. 観測
# ==========================================


@dataclass(frozen=True)
class Observation:
    """
    自ビーズだけの観測 / Local observation (no clock, no neighbors).

    Attributes
    ----------
    displacement : ndarray, shape (3,)
        r - r0（根元からの変位）。
    velocity : ndarray, shape (3,)
        dr/dt の推定（閉ループ積分では制御刻みの後退差分）。
    """

    displacement: NDArray[np.float64]
    velocity: NDArray[np.float64]


def build_observation(
    position: ArrayLike,
    velocity: ArrayLike,
    params: BeadParameters,
) -> Observation:
    """
    位置と速度から局所観測を作る / Build local observation.

    Parameters
    ----------
    position : array_like, shape (3,)
        ビーズ位置 r。
    velocity : array_like, shape (3,)
        速度の推定値。
    params : BeadParameters
        根元位置の参照元。

    Returns
    -------
    Observation
        時刻と隣情報を含まない観測。
    """
    r = np.asarray(position, dtype=np.float64).reshape(3)
    v = np.asarray(velocity, dtype=np.float64).reshape(3).copy()
    return Observation(displacement=r - params.root_position, velocity=v)


# ==========================================
# 2. 方策規約
# ==========================================


class Policy(Protocol):
    """
    方策: 観測 → 駆動力 / Policy mapping observation to drive force.

    戻り値は shape (3,) の F_drive。ばねは含めない。
    """

    def __call__(self, obs: Observation) -> NDArray[np.float64]:
        ...


# ==========================================
# 3. 連続時間版（検証用）
# ==========================================


def policy_to_drive(policy: Policy) -> DriveForce:
    """
    速度を使わない方策を DriveForce に変換する / Continuous-time wrapper.

    速度は力に依存するため、連続時間では代数ループになる。そこで本関数は
    velocity を NaN で渡す。速度を使う方策を誤って渡すと出力が NaN になり、
    積分が失敗して気付ける。速度を使う方策は core/closed_loop.py で積分する。

    Parameters
    ----------
    policy : Policy
        変位だけを使う方策。

    Returns
    -------
    DriveForce
        solver / total_force に渡せるコールバック。
    """
    nan_velocity = np.full(3, np.nan, dtype=np.float64)

    def drive(
        t: float,
        position: ArrayLike,
        params: BeadParameters,
    ) -> NDArray[np.float64]:
        del t
        obs = build_observation(position, nan_velocity, params)
        return np.asarray(policy(obs), dtype=np.float64).reshape(3)

    return drive
