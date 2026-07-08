"""技术经济参数、环境因子与投资折算公式。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


def crf(discount_rate: float, lifetime_years: int) -> float:
    """
    资本回收系数 (CRF)。
    MATLAB: rp*(rp+1)^n / ((rp+1)^n - 1)
    """
    rp = discount_rate
    n = lifetime_years
    return rp * (1 + rp) ** n / ((1 + rp) ** n - 1)


@dataclass(frozen=True)
class EconomicParameters:
    """my_parameter_settings.m 中的全部标量参数。"""

    # 折现率
    rp: float = 0.08

    # 设备寿命（年）
    res: int = 10   # 电储能
    rpv: int = 20   # 光伏
    rwind: int = 15  # 风电
    rgt: int = 15   # CHP
    rhp: int = 20   # 地源热泵
    rwh: int = 15   # 余热锅炉（参数文件中定义，上层投资未使用）
    rgb: int = 15   # 燃气锅炉
    rhs: int = 10   # 储热
    rac: int = 15   # 吸收式制冷
    rec: int = 15   # 电制冷
    rcs: int = 10   # 储冷（参数文件中定义，上层投资未使用）

    # 单位容量投资成本
    ces: float = 1500.0    # 元/kWh 电储能
    cpv: float = 4800.0    # 元/kW 光伏
    cwind: float = 6000.0  # 元/kW 风电
    cgt: float = 7900.0    # 元/kW CHP
    chp: float = 1050.0    # 元/kW 地源热泵
    cwh: float = 800.0     # 元/kW 余热锅炉
    cgb: float = 900.0     # 元/kW 燃气锅炉
    chs: float = 150.0     # 元/kWh 储热
    cac: float = 1200.0    # 元/kW 吸收式制冷
    cec: float = 800.0     # 元/kW 电制冷
    ccs: float = 180.0     # 元/kWh 储冷

    # 运维成本系数（元/kWh）
    c_wt_om: float = 0.9
    c_pv_om: float = 0.4
    c_gt_om: float = 0.007
    c_es_om: float = 0.0018
    c_hp_om: float = 0.026
    c_wh_om: float = 0.006
    c_gb_om: float = 0.0082
    c_hs_om: float = 0.0015
    c_ac_om: float = 0.03
    c_ec_om: float = 0.08
    c_cs_om: float = 0.0012

    # 系统运行参数（parameter_settings 中定义）
    M: float = 1e8
    p_lianluo_max: float = 500.0
    e_yita: float = 0.96
    h_yita: float = 0.95

    # 碳排放因子（kg CO2/kWh）
    emission_chp_e: float = 0.85
    emission_chp_h: float = 0.18
    emission_grid: float = 1.05
    emission_gb: float = 0.2


# MATLAB my_parameter_settings.m 参考值（用于单元测试逐项对照）
MATLAB_PARAMETER_REFERENCE: Mapping[str, float | int] = {
    "rp": 0.08,
    "res": 10, "rpv": 20, "rwind": 15, "rgt": 15, "rhp": 20,
    "rwh": 15, "rgb": 15, "rhs": 10, "rac": 15, "rec": 15, "rcs": 10,
    "ces": 1500, "cpv": 4800, "cwind": 6000, "cgt": 7900, "chp": 1050,
    "cwh": 800, "cgb": 900, "chs": 150, "cac": 1200, "cec": 800, "ccs": 180,
    "c_wt_om": 0.9, "c_pv_om": 0.4, "c_gt_om": 0.007, "c_es_om": 0.0018,
    "c_hp_om": 0.026, "c_wh_om": 0.006, "c_gb_om": 0.0082, "c_hs_om": 0.0015,
    "c_ac_om": 0.03, "c_ec_om": 0.08, "c_cs_om": 0.0012,
    "M": 1e8, "p_lianluo_max": 500.0, "e_yita": 0.96, "h_yita": 0.95,
    "emission_chp_e": 0.85, "emission_chp_h": 0.18,
    "emission_grid": 1.05, "emission_gb": 0.2,
}


def get_default_parameters() -> EconomicParameters:
    """返回与 MATLAB 默认脚本一致的参数实例。"""
    return EconomicParameters()


def annual_investment_cost(
    cap_es: float,
    cap_pv: float,
    cap_wind: float,
    cap_gt: float,
    cap_diyuan: float,
    cap_gb: float,
    cap_hs: float,
    cap_ac: float,
    params: EconomicParameters | None = None,
) -> float:
    """
    等年值投资成本 C_touzi，对齐 MATLAB 上层模型。

    MATLAB 原型未将电制冷机 cap_p2c 纳入该投资项。
    """
    p = params or get_default_parameters()
    return (
        crf(p.rp, p.res) * p.ces * cap_es
        + crf(p.rp, p.rpv) * p.cpv * cap_pv
        + crf(p.rp, p.rwind) * p.cwind * cap_wind
        + crf(p.rp, p.rgt) * p.cgt * cap_gt
        + crf(p.rp, p.rhp) * p.chp * cap_diyuan
        + crf(p.rp, p.rgb) * p.cgb * cap_gb
        + crf(p.rp, p.rhs) * p.chs * cap_hs
        + crf(p.rp, p.rac) * p.cac * cap_ac
    )


def daily_investment_cost(
    cap_es: float,
    cap_pv: float,
    cap_wind: float,
    cap_gt: float,
    cap_diyuan: float,
    cap_gb: float,
    cap_hs: float,
    cap_ac: float,
    params: EconomicParameters | None = None,
    planning_years: int = 10,
) -> float:
    """等年值投资折算为典型日成本：C_touzi / (planning_years * 365)。"""
    return annual_investment_cost(
        cap_es, cap_pv, cap_wind, cap_gt, cap_diyuan, cap_gb, cap_hs, cap_ac, params
    ) / (planning_years * 365)
