"""系统数据加载与 MATLAB 维度约定对齐。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.paths import DATA_DIR

# ── 分时电价 / 气价（与 MATLAB 源码一致，24 小时） ──────────────────
PRICE_E_24 = np.array(
    [
        0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35,
        0.75, 0.75, 1.35, 1.35, 1.35, 1.35, 1.35,
        0.75, 0.75, 0.75, 0.75, 1.35, 1.35, 0.75, 0.75, 0.75,
    ],
    dtype=np.float64,
)

PRICE_G_24 = np.array(
    [
        3.20, 3.20, 3.20, 3.20, 3.20, 3.20, 3.20, 3.50,
        3.80, 3.80, 3.50, 3.20, 3.20, 3.20, 3.50,
        3.80, 3.80, 3.80, 3.80, 3.80, 3.80, 3.50, 3.20, 3.20,
    ],
    dtype=np.float64,
)

NUM_TYPICAL_DAYS = 4
NUM_HOURS = 24


@dataclass(frozen=True)
class SystemData:
    """4 典型日系统输入数据（维度已与 MATLAB 对齐）。"""

    # 优化用预测负荷 (4, 25)：第 0 列为初始时刻，1~24 为优化时段
    p_load: np.ndarray
    h_load: np.ndarray
    c_load: np.ndarray

    # 实际负荷：MATLAB 中 load 后转置，取 2:25 行再转置得 (4, 24)
    p_load_real: np.ndarray
    h_load_real: np.ndarray
    c_load_real: np.ndarray

    # 风光出力上限 (4, 25)
    p_wt_max: np.ndarray
    p_pv_max: np.ndarray

    # 电价 / 气价 (4, 25)
    price_e: np.ndarray
    price_g: np.ndarray

    # 标准 PSO 收敛曲线 (30, 1)
    normal_pso_record: np.ndarray


def _expand_price(price_24: np.ndarray) -> np.ndarray:
    """
    MATLAB:
        price = [price(1); price]';   -> (1, 25)
        repmat(..., 4, 1)             -> (4, 25)
    """
    row = np.concatenate([[price_24[0]], price_24])  # 25
    return np.tile(row, (NUM_TYPICAL_DAYS, 1))


def _build_forecast_load(fore: np.ndarray) -> np.ndarray:
    """
    MATLAB: p_load = [p_load_fore(:,1), p_load_fore];  -> (4, 25)
    """
    first_col = fore[:, [0]]
    return np.hstack([first_col, fore])


def _build_renewable_max(max_arr: np.ndarray) -> np.ndarray:
    """
    MATLAB: max_p_wt 为 (24, 4)
        p_wt_max = [max_p_wt(1,:); max_p_wt]'  -> (4, 25)
    """
    if max_arr.shape == (24, NUM_TYPICAL_DAYS):
        stacked = np.vstack([max_arr[0:1, :], max_arr])  # (25, 4)
        return stacked.T
    raise ValueError(f"期望 max 数组 shape (24, 4)，实际 {max_arr.shape}")


def _real_load_for_dispatch(raw: np.ndarray) -> np.ndarray:
    """
    MATLAB:
        p_load_real = p_load_real';        % (4,25) -> (25,4)
        使用时 p_load_real(2:25,:)'       % -> (4, 24)
    """
    transposed = raw.T  # (25, 4)
    return transposed[1:25, :].T  # (4, 24)


def load_system_data(data_dir: Path | None = None) -> SystemData:
    """从 data/*.npz 加载并预处理全部输入数据。"""
    data_dir = data_dir or DATA_DIR

    def _npz(name: str) -> np.lib.npyio.NpzFile:
        path = data_dir / f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"未找到 {path}，请先运行: python data/convert_mat_to_npz.py"
            )
        return np.load(path)

    p_real = _npz("p_load_real")["p_load_real"]
    h_real = _npz("h_load_real")["h_load_real"]
    c_real = _npz("c_load_real")["c_load_real"]

    fore = _npz("load_fore_data")
    p_fore = fore["p_load_fore"]
    h_fore = fore["h_load_fore"]
    c_fore = fore["c_load_fore"]

    max_wt = _npz("max_p_wt")["max_p_wt"]
    max_pv = _npz("max_p_pv")["max_p_pv"]
    pso = _npz("normal_PSO")["record"]

    return SystemData(
        p_load=_build_forecast_load(p_fore),
        h_load=_build_forecast_load(h_fore),
        c_load=_build_forecast_load(c_fore),
        p_load_real=_real_load_for_dispatch(p_real),
        h_load_real=_real_load_for_dispatch(h_real),
        c_load_real=_real_load_for_dispatch(c_real),
        p_wt_max=_build_renewable_max(max_wt),
        p_pv_max=_build_renewable_max(max_pv),
        price_e=_expand_price(PRICE_E_24),
        price_g=_expand_price(PRICE_G_24),
        normal_pso_record=pso,
    )


def load_raw_arrays(data_dir: Path | None = None) -> dict[str, np.ndarray]:
    """加载 .npz 中的原始数组（不做 MATLAB 维度变换），供校验用。"""
    data_dir = data_dir or DATA_DIR
    result: dict[str, np.ndarray] = {}
    for name, key in [
        ("p_load_real", "p_load_real"),
        ("h_load_real", "h_load_real"),
        ("c_load_real", "c_load_real"),
        ("max_p_wt", "max_p_wt"),
        ("max_p_pv", "max_p_pv"),
        ("normal_PSO", "record"),
    ]:
        result[key if name != "normal_PSO" else "record"] = np.load(data_dir / f"{name}.npz")[key if name != "normal_PSO" else "record"]
    fore = np.load(data_dir / "load_fore_data.npz")
    for k in ("p_load_fore", "h_load_fore", "c_load_fore"):
        result[k] = fore[k]
    return result
