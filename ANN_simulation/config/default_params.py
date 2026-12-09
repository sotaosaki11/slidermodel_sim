"""
ANN_simulation のデフォルト実数パラメータ / Default numeric parameters.

【目的 / Purpose】
    マジックナンバーをここに集約する。物理の実数デフォルトは本ファイルのみに書く。

【現状 / Status】
    S1.1–S1.4: 幾何・緩和・駆動入口。
    S1.5: 相反駆動と流量評価の既定値。
    S1.6: 非相反 xz 円形駆動と |Q| 判定閾値。
    S2.1: 方策インターフェース。新実数なし。
    S2.2a: 閉ループ積分の刻み。時間はすべて T_0 = 1/(γ₀ k) 単位。
    S2.2b: 適応度の窓・力の上限・ペナルティ。

【構成 / Contents】
    1. パッケージ共通のメタ情報
    2. EXP01_DEFAULTS
    3. EXP01_RELAXATION_DEFAULTS
    4. EXP01_DRIVE_DEFAULTS — 相反駆動・流量窓
    5. EXP01_NONRECIPROCAL_DEFAULTS — 非相反駆動・|Q| ゲート
    6. CLOSED_LOOP_DEFAULTS — 制御刻み・力の上限（T_0 単位）
    7. EVAL_DEFAULTS — 適応度の窓・力の上限・ペナルティ（S2.2b）
"""

from __future__ import annotations

# ==========================================
# 1. パッケージ共通メタ情報
# ==========================================

PACKAGE_NAME: str = "ANN_simulation"
PACKAGE_PHASE: str = "S2.2b"

# ==========================================
# 2. EXP01_DEFAULTS（S1.1）
# ==========================================

EXP01_DEFAULTS: dict[str, float] = {
    "a": 0.05,
    "mu": 1.0,
    "k": 1.0,
    "h": 1.0,
    "r0_x": 0.0,
    "r0_y": 0.0,
    "r0_z": 1.0,
}

# ==========================================
# 3. EXP01_RELAXATION_DEFAULTS（S1.2）
# ==========================================

EXP01_RELAXATION_DEFAULTS: dict[str, float] = {
    "dx": 0.2,
    "dy": -0.1,
    "dz": 0.05,
    "t_end": 12.0,
    "n_eval": 401,
}

# ==========================================
# 4. EXP01_DRIVE_DEFAULTS（S1.5）
# ==========================================
# 相反: F = (F0 cos(ωt), 0, 0)。最後の n_avg_periods 周期で Q を平均する。

EXP01_DRIVE_DEFAULTS: dict[str, float] = {
    "F_0": 1.0,  # 駆動振幅
    "omega": 2.0 * 3.141592653589793,  # ω = 2π → 周期 T=1
    "n_periods": 8.0,  # 総積分周期数
    "n_avg_periods": 2.0,  # Q 評価に使う末尾周期数
    "n_eval_per_period": 200.0,  # 1周期あたりの出力点数
    "Q_tol_factor": 1.0e-3,  # |Q| < factor * (F0 h /(π μ)) なら Q≈0
}

# ==========================================
# 5. EXP01_NONRECIPROCAL_DEFAULTS（S1.6）
# ==========================================
# 非相反: F = (F0 cos(ωt), 0, Fz sin(ωt))、Fz = F_z_ratio * F0。

EXP01_NONRECIPROCAL_DEFAULTS: dict[str, float] = {
    "F_z_ratio": 1.0,  # F_z / F_0
    "Q_min_factor": 1.0e-2,  # |Q| > factor * (F0 h /(π μ)) なら十分大きい
    "Q_vs_rec_ratio_min": 100.0,  # |Q_non| / max(|Q_rec|, eps) の下限
    "z_std_min": 5.0e-2,  # 高さが動いていることの下限
}

# ==========================================
# 6. CLOSED_LOOP_DEFAULTS（S2.2a）
# ==========================================
# 方策を呼ぶ刻み Δt_c = dt_control_T0 * T_0。各刻みを n_substeps 回の RK4 で積分。
# 駆動力は各成分を [-F_max, F_max] にクリップする（Hartl の |F_i| < F_0 に対応）。

CLOSED_LOOP_DEFAULTS: dict[str, float] = {
    "dt_control_T0": 1.0e-2,  # Δt_c / T_0
    "n_substeps": 4.0,  # RK4 サブステップ数
    "F_max": 1.0,  # 駆動力の各成分の上限
}

# ==========================================
# 7. EVAL_DEFAULTS（S2.2b）
# ==========================================
# 適応度 = [V(T_w+T_eval) - V(T_w)] / T_eval。時間は T_0 単位で、周期とは無関係。
# 打ち切り誤差 ≤ (Ṽ の振れ幅) / T_eval なので、T_eval は想定周期より十分長く取る。

EVAL_DEFAULTS: dict[str, float] = {
    "T_warm_T0": 10.0,  # 助走（過渡を捨てる）
    "T_eval_T0": 40.0,  # 評価窓
    "dt_control_T0": CLOSED_LOOP_DEFAULTS["dt_control_T0"],
    "n_substeps": CLOSED_LOOP_DEFAULTS["n_substeps"],
    "F_max": CLOSED_LOOP_DEFAULTS["F_max"],
    "wall_penalty": -1.0,  # 壁侵入時の適応度（到達しうる Q より十分低い）
}
