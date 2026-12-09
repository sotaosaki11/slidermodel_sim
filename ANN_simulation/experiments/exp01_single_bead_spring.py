"""
exp01: 1本ビーズ（根元ばね）の人駆動比較 / Single-bead human-drive baseline.

【目的 / Purpose】
    M1 完了実験。相反駆動（Q≈0）と非相反 xz 円形駆動（|Q| 大）を同じ幾何で積分し、
    軌道・流量・パラメータを output に保存する。ANN はまだ入れない。

【構成 / Contents】
    1. 設定読込と積分ヘルパ
    2. run_experiment — 相反／非相反を実行して保存
    3. CLI 入口

使い方:
    cd ANN_simulation
    python -m experiments.exp01_single_bead_spring
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import (
    EXP01_DEFAULTS,
    EXP01_DRIVE_DEFAULTS,
    EXP01_NONRECIPROCAL_DEFAULTS,
    PACKAGE_PHASE,
)
from core.bead import BeadParameters
from core.flow_rate import average_Q, instantaneous_q_x, reference_flow_scale
from core.force import make_circular_xz_drive, make_reciprocal_x_drive
from core.io_utils import make_run_directory, save_json
from core.solver import RelaxationConfig, RelaxationResult, integrate_spring_relaxation

logger = logging.getLogger(__name__)

EXP_NAME = "exp01_single_bead_spring"
OUTPUT_BASE = PROJECT_ROOT / "output"

# ==========================================
# 1. 積分ヘルパ
# ==========================================


def _period(omega: float) -> float:
    return 2.0 * math.pi / omega


def _integrate_case(
    params: BeadParameters,
    drive,
    drive_cfg: dict[str, float],
) -> tuple[RelaxationResult, np.ndarray, float]:
    omega = float(drive_cfg["omega"])
    period = _period(omega)
    n_periods = int(drive_cfg["n_periods"])
    n_eval = int(drive_cfg["n_eval_per_period"]) * n_periods + 1
    result = integrate_spring_relaxation(
        params.root_position,
        params,
        RelaxationConfig(
            t_end=n_periods * period,
            n_eval=n_eval,
            mobility="wall",
        ),
        drive=drive,
    )
    q_x = instantaneous_q_x(result.r[:, 2], result.F[:, 0], params.mu)
    n_avg = float(drive_cfg["n_avg_periods"])
    Q = average_Q(result.t, q_x, t_start=result.t[-1] - n_avg * period)
    return result, q_x, Q


def _save_case(
    case_dir: Path,
    *,
    label: str,
    params: BeadParameters,
    drive_cfg: dict[str, float],
    extra_cfg: dict[str, float],
    result: RelaxationResult,
    q_x: np.ndarray,
    Q: float,
    scale: float,
) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        case_dir / "trajectory.npz",
        t=result.t,
        r=result.r,
        F=result.F,
        q_x=q_x,
    )
    save_json(
        case_dir / "summary.json",
        {
            "label": label,
            "Q": Q,
            "abs_Q_over_scale": abs(Q) / scale if scale != 0.0 else None,
            "z_mean": float(np.mean(result.r[:, 2])),
            "z_std": float(np.std(result.r[:, 2])),
            "z_min": float(np.min(result.r[:, 2])),
            "z_max": float(np.max(result.r[:, 2])),
            "drive": drive_cfg,
            "extra": extra_cfg,
            "bead": params,
        },
    )


# ==========================================
# 2. 実験本体
# ==========================================


def run_experiment() -> Path:
    """
    相反／非相反を実行し output に保存する / Run reciprocal vs nonreciprocal.

    Returns
    -------
    Path
        実行ディレクトリ。
    """
    params = BeadParameters.from_dict(EXP01_DEFAULTS)
    drive_cfg = dict(EXP01_DRIVE_DEFAULTS)
    nonrec_cfg = dict(EXP01_NONRECIPROCAL_DEFAULTS)
    F_0 = float(drive_cfg["F_0"])
    omega = float(drive_cfg["omega"])
    F_z = F_0 * float(nonrec_cfg["F_z_ratio"])
    scale = reference_flow_scale(F_0, params.h, params.mu)

    rec_result, rec_q, Q_rec = _integrate_case(
        params,
        make_reciprocal_x_drive(F_0, omega),
        drive_cfg,
    )
    non_result, non_q, Q_non = _integrate_case(
        params,
        make_circular_xz_drive(F_0, omega, F_z=F_z),
        drive_cfg,
    )

    run_dir = make_run_directory(EXP_NAME, base=OUTPUT_BASE)
    save_json(
        run_dir / "parameters.json",
        {
            "experiment": EXP_NAME,
            "package_phase": PACKAGE_PHASE,
            "bead": EXP01_DEFAULTS,
            "drive": drive_cfg,
            "nonreciprocal": nonrec_cfg,
            "reference_flow_scale": scale,
            "Q_reciprocal": Q_rec,
            "Q_nonreciprocal": Q_non,
        },
    )
    _save_case(
        run_dir / "reciprocal",
        label="reciprocal_x",
        params=params,
        drive_cfg=drive_cfg,
        extra_cfg={},
        result=rec_result,
        q_x=rec_q,
        Q=Q_rec,
        scale=scale,
    )
    _save_case(
        run_dir / "nonreciprocal",
        label="circular_xz",
        params=params,
        drive_cfg=drive_cfg,
        extra_cfg=nonrec_cfg,
        result=non_result,
        q_x=non_q,
        Q=Q_non,
        scale=scale,
    )

    summary_lines = [
        f"experiment: {EXP_NAME}",
        f"phase: {PACKAGE_PHASE}",
        f"Q_reciprocal: {Q_rec:.6e}",
        f"Q_nonreciprocal: {Q_non:.6e}",
        f"reference_flow_scale: {scale:.6e}",
        f"|Q_non| / scale: {abs(Q_non) / scale:.6e}",
        f"|Q_non| / |Q_rec|: {abs(Q_non) / max(abs(Q_rec), 1e-16):.3e}",
    ]
    (run_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    logger.info("\n".join(summary_lines))
    return run_dir


# ==========================================
# 3. CLI
# ==========================================


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_dir = run_experiment()
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
