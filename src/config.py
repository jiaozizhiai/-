"""算法参数、容量边界与设备运行常量。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from src.parameters import EconomicParameters, get_default_parameters


@dataclass(frozen=True)
class GaPsoConfig:
    """上层 GA-PSO 算法参数。"""

    number: int = 20          # 粒子数
    v_max: float = 0.10       # 速度上限 = 变量区间 × 10%
    iter_max: int = 30        # 最大迭代次数
    w: float = 0.8            # 惯性权重
    c1: float = 0.5           # 个体学习因子
    c2: float = 0.5           # 群体学习因子
    mutation_rate: float = 0.05
    crossover_rate: float = 0.10
    speed_factor: float = 0.10  # speed = speed_factor × (cap_max - cap_min)

    penalty_M: float = 1e12   # 上层容量越界惩罚，区别于下层负荷削减惩罚
    planning_years: int = 10    # 投资成本折算天数：365 * planning_years


@dataclass(frozen=True)
class CapacityBounds:
    """9 维容量决策变量的上下限 [kW 或 kWh]。"""

    cap_es: tuple[float, float] = (400.0, 800.0)
    cap_pv: tuple[float, float] = (600.0, 900.0)
    cap_wind: tuple[float, float] = (400.0, 600.0)
    cap_gt: tuple[float, float] = (800.0, 1200.0)
    cap_diyuan: tuple[float, float] = (300.0, 500.0)
    cap_gb: tuple[float, float] = (150.0, 200.0)
    cap_hs: tuple[float, float] = (400.0, 600.0)
    cap_ac: tuple[float, float] = (400.0, 600.0)
    cap_p2c: tuple[float, float] = (100.0, 150.0)

    @property
    def names(self) -> tuple[str, ...]:
        return (
            "cap_es", "cap_pv", "cap_wind", "cap_gt", "cap_diyuan",
            "cap_gb", "cap_hs", "cap_ac", "cap_p2c",
        )

    def as_dict(self) -> dict[str, tuple[float, float]]:
        return {name: getattr(self, name) for name in self.names}

    def mins(self) -> np.ndarray:
        return np.array([getattr(self, n)[0] for n in self.names])

    def maxs(self) -> np.ndarray:
        return np.array([getattr(self, n)[1] for n in self.names])

    def ranges(self) -> np.ndarray:
        return self.maxs() - self.mins()

    def speed_limits(self, cfg: GaPsoConfig | None = None) -> np.ndarray:
        cfg = cfg or get_default_ga_pso_config()
        return cfg.speed_factor * self.ranges()


@dataclass(frozen=True)
class CapacityVector:
    """单组容量配置（9 维）。"""

    cap_es: float
    cap_pv: float
    cap_wind: float
    cap_gt: float
    cap_diyuan: float
    cap_gb: float
    cap_hs: float
    cap_ac: float
    cap_p2c: float

    def as_tuple(self) -> tuple[float, ...]:
        return (
            self.cap_es, self.cap_pv, self.cap_wind, self.cap_gt,
            self.cap_diyuan, self.cap_gb, self.cap_hs, self.cap_ac, self.cap_p2c,
        )

    def as_dict(self) -> dict[str, float]:
        return dict(zip(CapacityBounds().names, self.as_tuple()))


@dataclass(frozen=True)
class DownLayerConstants:
    """下层 MILP 模型中的固定技术系数（my_down_layer.m）。"""

    # 天然气低热值 kWh/m³
    gas_lhv: float = 9.78

    # CHP 发电约束沿用 MATLAB 模型中的 0.3，容量上限仍按 yita_gt_p 计算。
    chp_power_eff: float = 0.3
    chp_heat_eff: float = 0.4
    chp_power_eff_for_post: float = 0.3  # 后处理反算 p_gt_real
    chp_heat_eff_for_post: float = 0.4   # 后处理反算 g_gt_real

    yita_gt_p: float = 0.4   # 用于计算 p_gt_max = cap_gt * yita_gt_p
    yita_gt_h: float = 0.4   # 用于计算 h_gt_max = cap_gt * yita_gt_h

    chp_p_min: float = 20.0   # kW 最小技术出力
    chp_ramp: float = 40.0    # kW/h 爬坡限制

    # 储能 / 储热
    storage_c_rate: float = 0.5   # 充放电功率 = 0.5 × 容量
    soc_max: float = 0.9
    soc_min: float = 0.1
    soc_initial: float = 0.55
    yita_p: float = 0.95      # 电储能效率（down_layer 使用，非 e_yita=0.96）
    yita_h: float = 0.95      # 储热效率

    # 设备 COP / 效率
    cop_gshp: float = 3.5     # 地源热泵
    cop_ec: float = 4.2       # 电制冷
    cop_ac: float = 1.2       # 吸收式制冷
    gb_eff: float = 0.9       # 燃气锅炉

    num_typical_days: int = 4
    num_hours: int = 24
    num_periods: int = 25     # 含初始时刻


@dataclass(frozen=True)
class SolverConfig:
    """MILP 求解器设置。"""

    name: str = "highs"       # 默认 HiGHS；若有 Gurobi 许可证可改为 gurobi
    mip_gap: float = 0.05     # 对应 gurobi.MIPGap = 0.05
    tee: bool = False


@dataclass
class DeviceRuntimeParams:
    """由上层容量配置推导的下层设备运行上限（my_down_layer.m L110-142）。"""

    p_cap: float
    p_ch_max: float
    p_dh_max: float
    p_soc_max: float
    p_soc_min: float
    yita_p: float

    p_gt_max: float
    h_gt_max: float
    p_diyuan_max: float
    p_p2c_max: float
    h_gb_max: float

    h_cap: float
    h_ch_max: float
    h_dh_max: float
    h_soc_max: float
    h_soc_min: float
    yita_h: float

    h_ac_max: float


MATLAB_GA_PSO_REFERENCE: Mapping[str, float | int] = {
    "number": 20, "v_max": 0.10, "iter_max": 30,
    "w": 0.8, "c1": 0.5, "c2": 0.5,
    "mutation_rate": 0.05, "crossover_rate": 0.10,
    "speed_factor": 0.10, "penalty_M": 1e12, "planning_years": 10,
}

MATLAB_CAPACITY_BOUNDS_REFERENCE: Mapping[str, tuple[float, float]] = {
    "cap_es": (400, 800), "cap_pv": (600, 900), "cap_wind": (400, 600),
    "cap_gt": (800, 1200), "cap_diyuan": (300, 500), "cap_gb": (150, 200),
    "cap_hs": (400, 600), "cap_ac": (400, 600), "cap_p2c": (100, 150),
}

MATLAB_DOWN_LAYER_REFERENCE: Mapping[str, float | int] = {
    "gas_lhv": 9.78, "chp_power_eff": 0.3, "chp_heat_eff": 0.4,
    "yita_gt_p": 0.4, "yita_gt_h": 0.4,
    "chp_p_min": 20, "chp_ramp": 40,
    "storage_c_rate": 0.5, "soc_max": 0.9, "soc_min": 0.1, "soc_initial": 0.55,
    "yita_p": 0.95, "yita_h": 0.95,
    "cop_gshp": 3.5, "cop_ec": 4.2, "cop_ac": 1.2, "gb_eff": 0.9,
    "num_typical_days": 4, "num_hours": 24, "num_periods": 25,
    "mip_gap": 0.05,
}


def get_default_ga_pso_config() -> GaPsoConfig:
    return GaPsoConfig()


def get_default_capacity_bounds() -> CapacityBounds:
    return CapacityBounds()


def get_default_down_layer_constants() -> DownLayerConstants:
    return DownLayerConstants()


def get_default_solver_config() -> SolverConfig:
    return SolverConfig()


def build_device_runtime_params(
    cap: CapacityVector,
    constants: DownLayerConstants | None = None,
) -> DeviceRuntimeParams:
    """根据容量配置计算下层设备运行参数。"""
    c = constants or get_default_down_layer_constants()
    return DeviceRuntimeParams(
        p_cap=cap.cap_es,
        p_ch_max=c.storage_c_rate * cap.cap_es,
        p_dh_max=c.storage_c_rate * cap.cap_es,
        p_soc_max=c.soc_max,
        p_soc_min=c.soc_min,
        yita_p=c.yita_p,
        p_gt_max=cap.cap_gt * c.yita_gt_p,
        h_gt_max=cap.cap_gt * c.yita_gt_h,
        p_diyuan_max=cap.cap_diyuan,
        p_p2c_max=cap.cap_p2c,
        h_gb_max=cap.cap_gb,
        h_cap=cap.cap_hs,
        h_ch_max=c.storage_c_rate * cap.cap_hs,
        h_dh_max=c.storage_c_rate * cap.cap_hs,
        h_soc_max=c.soc_max,
        h_soc_min=c.soc_min,
        yita_h=c.yita_h,
        h_ac_max=cap.cap_ac,
    )


def boundary_penalty(
    value: float,
    lower: float,
    upper: float,
    penalty_M: float,
) -> float:
    """
    单变量容量越界惩罚，对齐 MATLAB 上层目标函数。
    在 [lower, upper] 内返回 0，否则返回 max(|v-upper|, |v-lower|) * M。
    """
    if lower <= value <= upper:
        return 0.0
    return max(abs(value - upper), abs(value - lower)) * penalty_M


def total_boundary_penalty(
    cap: CapacityVector,
    bounds: CapacityBounds | None = None,
    cfg: GaPsoConfig | None = None,
) -> float:
    """9 维容量变量的总边界惩罚。"""
    b = bounds or get_default_capacity_bounds()
    cfg = cfg or get_default_ga_pso_config()
    total = 0.0
    for name in b.names:
        lo, hi = getattr(b, name)
        val = getattr(cap, name)
        total += boundary_penalty(val, lo, hi, cfg.penalty_M)
    return total
