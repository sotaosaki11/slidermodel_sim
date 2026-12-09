"""
実験出力の最小 I/O / Minimal experiment I/O helpers.

【目的 / Purpose】
    exp01 以降で output/<exp>/<timestamp>/ に結果を残す共通処理。
    cilia_simulation.core.utils には依存せず、必要最小限だけ持つ。

【構成 / Contents】
    1. make_run_directory — output/<exp>/<YYYYMMDD_HHMMSS>/
    2. save_json — parameters.json 等
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ==========================================
# 1. 実行ディレクトリ
# ==========================================


def make_run_directory(
    exp_name: str,
    base: Path | str = "output",
) -> Path:
    """
    実行ごとの出力フォルダを作成する / Create output/<exp>/<YYYYMMDD_HHMMSS>/.

    Parameters
    ----------
    exp_name : str
        実験名（例: exp01_single_bead_spring）。
    base : Path or str
        出力ルート。

    Returns
    -------
    Path
        作成したディレクトリ。
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(base) / exp_name / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run directory created: %s", run_dir)
    return run_dir


# ==========================================
# 2. JSON 保存
# ==========================================


def _to_json_serializable(obj: Any) -> Any:
    """dataclass / numpy を JSON 化可能な形へ / Convert values for JSON."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {key: _to_json_serializable(val) for key, val in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(key): _to_json_serializable(val) for key, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_serializable(val) for val in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_json(path: Path | str, payload: dict[str, Any] | Any) -> None:
    """
    JSON を保存する / Write a JSON file.

    Parameters
    ----------
    path : Path or str
        保存先。
    payload : dict or dataclass
        内容。
    """
    target = Path(path)
    with target.open("w", encoding="utf-8") as file:
        json.dump(_to_json_serializable(payload), file, indent=2, ensure_ascii=False)
    logger.info("JSON saved: %s", target)
