"""下层 MILP 运行调度模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:  # pragma: no cover - 运行环境可能尚未安装 Pyomo
    import pyomo.environ as pyo
except Exception as exc:  # pragma: no cover
    pyo = None  # type: ignore[assignment]
    _PYOMO_IMPORT_ERROR = exc
else:
    _PYOMO_IMPORT_ERROR = None

from src.config import (
    CapacityVector,
    DownLayerConstants,
    DeviceRuntimeParams,
    SolverConfig,
    build_device_runtime_params,
    get_default_down_layer_constants,
    get_default_solver_config,
)
from src.data_loader import SystemData, load_system_data
from src.parameters import EconomicParameters, get_default_parameters


@dataclass(frozen=True)
class DayResult:
    """单个典型日的求解结果。"""

    day_index: int
    status: str
    termination_condition: str
    objective: float
    cost_real: float
    co2: float
    cost_buy: float
    cost_gas: float
    cost_om_env: float
    p_buy: np.ndarray = field(repr=False)
    p_sell: np.ndarray = field(repr=False)
    p_ch: np.ndarray = field(repr=False)
    p_dh: np.ndarray = field(repr=False)
    soc_p: np.ndarray = field(repr=False)
    p_gt: np.ndarray = field(repr=False)
    h_gt: np.ndarray = field(repr=False)
    g_gt: np.ndarray = field(repr=False)
    p_diyuan: np.ndarray = field(repr=False)
    h_diyuan: np.ndarray = field(repr=False)
    p_p2c: np.ndarray = field(repr=False)
    c_p2c: np.ndarray = field(repr=False)
    g_gb: np.ndarray = field(repr=False)
    h_gb: np.ndarray = field(repr=False)
    h_ch: np.ndarray = field(repr=False)
    h_dh: np.ndarray = field(repr=False)
    soc_h: np.ndarray = field(repr=False)
    h_ac: np.ndarray = field(repr=False)
    c_ac: np.ndarray = field(repr=False)
    g_buy: np.ndarray = field(repr=False)
    p_pv: np.ndarray = field(repr=False)
    p_wind: np.ndarray = field(repr=False)
    p_buy_real: np.ndarray = field(repr=False)
    h_gt_real: np.ndarray = field(repr=False)
    g_gt_real: np.ndarray = field(repr=False)
    p_gt_real: np.ndarray = field(repr=False)
    g_buy_real: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class DownLayerResult:
    """下层模型总结果，包含 4 个典型日。"""

    day_results: tuple[DayResult, ...]
    total_objective: float
    total_cost_real: float
    total_co2: float

    @property
    def cost1(self) -> float:
        return self.day_results[0].cost_real

    @property
    def cost2(self) -> float:
        return self.day_results[1].cost_real

    @property
    def cost3(self) -> float:
        return self.day_results[2].cost_real

    @property
    def cost4(self) -> float:
        return self.day_results[3].cost_real

    @property
    def co2_1(self) -> float:
        return self.day_results[0].co2

    @property
    def co2_2(self) -> float:
        return self.day_results[1].co2

    @property
    def co2_3(self) -> float:
        return self.day_results[2].co2

    @property
    def co2_4(self) -> float:
        return self.day_results[3].co2


class DownLayerUnavailableError(RuntimeError):
    """Pyomo / 求解器不可用时抛出。"""


@dataclass(frozen=True)
class DownLayerSolution:
    """内部返回的单日调度变量。"""

    p_buy: np.ndarray
    p_sell: np.ndarray
    p_ch: np.ndarray
    p_dh: np.ndarray
    soc_p: np.ndarray
    p_gt: np.ndarray
    h_gt: np.ndarray
    g_gt: np.ndarray
    p_diyuan: np.ndarray
    h_diyuan: np.ndarray
    p_p2c: np.ndarray
    c_p2c: np.ndarray
    g_gb: np.ndarray
    h_gb: np.ndarray
    h_ch: np.ndarray
    h_dh: np.ndarray
    soc_h: np.ndarray
    h_ac: np.ndarray
    c_ac: np.ndarray
    c_shed: np.ndarray
    g_buy: np.ndarray
    p_pv: np.ndarray
    p_wind: np.ndarray
    objective: float
    solver_status: str
    termination_condition: str


def _require_pyomo() -> None:
    if pyo is None:  # pragma: no cover - 依赖环境问题
        raise DownLayerUnavailableError(
            "Pyomo 不可用，无法构建下层 MILP。"
        ) from _PYOMO_IMPORT_ERROR


def _validate_inputs(capacity: CapacityVector, data: SystemData) -> None:
    if data.p_load.shape != (4, 25):
        raise ValueError(f"p_load shape 应为 (4, 25)，实际 {data.p_load.shape}")
    if data.h_load.shape != (4, 25):
        raise ValueError(f"h_load shape 应为 (4, 25)，实际 {data.h_load.shape}")
    if data.c_load.shape != (4, 25):
        raise ValueError(f"c_load shape 应为 (4, 25)，实际 {data.c_load.shape}")
    if data.p_wt_max.shape != (4, 25):
        raise ValueError(f"p_wt_max shape 应为 (4, 25)，实际 {data.p_wt_max.shape}")
    if data.p_pv_max.shape != (4, 25):
        raise ValueError(f"p_pv_max shape 应为 (4, 25)，实际 {data.p_pv_max.shape}")
    if data.p_load_real.shape != (4, 24):
        raise ValueError(f"p_load_real shape 应为 (4, 24)，实际 {data.p_load_real.shape}")
    if data.h_load_real.shape != (4, 24):
        raise ValueError(f"h_load_real shape 应为 (4, 24)，实际 {data.h_load_real.shape}")
    if data.c_load_real.shape != (4, 24):
        raise ValueError(f"c_load_real shape 应为 (4, 24)，实际 {data.c_load_real.shape}")
    if capacity.cap_es <= 0 or capacity.cap_gt <= 0:
        raise ValueError("容量配置必须为正")


def _to_numpy_25(var: Any) -> np.ndarray:
    return np.array([pyo.value(var[t]) for t in range(25)], dtype=np.float64)


def _to_numpy_24(var: Any) -> np.ndarray:
    return np.array([pyo.value(var[t]) for t in range(1, 25)], dtype=np.float64)


def _build_single_day_model(
    day_index: int,
    capacity: CapacityVector,
    data: SystemData,
    runtime: DeviceRuntimeParams,
    params: EconomicParameters,
    constants: DownLayerConstants,
) -> Any:
    """构建单个典型日的 Pyomo MILP 模型。"""
    m = pyo.ConcreteModel(name=f"down_layer_day_{day_index + 1}")
    T0 = range(25)
    T = range(1, 25)
    BIG_M = max(
        runtime.p_ch_max,
        runtime.p_dh_max,
        runtime.p_gt_max,
        runtime.h_gt_max,
        runtime.p_diyuan_max,
        runtime.p_p2c_max,
        runtime.h_gb_max,
        runtime.h_ch_max,
        runtime.h_dh_max,
        1.0,
    ) * 10.0

    # 连续变量
    m.p_buy = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.p_sell = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.p_pv = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.p_wind = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.p_ch = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.p_dh = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.soc_p = pyo.Var(T0, bounds=(constants.soc_min, constants.soc_max))
    m.p_gt = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.h_gt = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.g_gt = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.p_diyuan = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.h_diyuan = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.p_p2c = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.c_p2c = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.g_gb = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.h_gb = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.h_ch = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.h_dh = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.soc_h = pyo.Var(T0, bounds=(constants.soc_min, constants.soc_max))
    m.h_ac = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.c_ac = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.c_shed = pyo.Var(T0, domain=pyo.NonNegativeReals)
    m.g_buy = pyo.Var(T0, domain=pyo.NonNegativeReals)

    # 二进制变量
    m.u_buy = pyo.Var(T0, domain=pyo.Binary)
    m.u_sell = pyo.Var(T0, domain=pyo.Binary)
    m.u_ch_p = pyo.Var(T0, domain=pyo.Binary)
    m.u_dh_p = pyo.Var(T0, domain=pyo.Binary)
    m.u_ch_h = pyo.Var(T0, domain=pyo.Binary)
    m.u_dh_h = pyo.Var(T0, domain=pyo.Binary)

    # 初始状态
    m.p_buy[0].fix(0)
    m.p_sell[0].fix(0)
    m.p_pv[0].fix(0)
    m.p_wind[0].fix(0)
    m.p_ch[0].fix(0)
    m.p_dh[0].fix(0)
    m.soc_p[0].fix(constants.soc_initial)
    m.p_gt[0].fix(0)
    m.h_gt[0].fix(0)
    m.g_gt[0].fix(0)
    m.p_diyuan[0].fix(0)
    m.h_diyuan[0].fix(0)
    m.p_p2c[0].fix(0)
    m.c_p2c[0].fix(0)
    m.g_gb[0].fix(0)
    m.h_gb[0].fix(0)
    m.h_ch[0].fix(0)
    m.h_dh[0].fix(0)
    m.soc_h[0].fix(constants.soc_initial)
    m.h_ac[0].fix(0)
    m.c_ac[0].fix(0)
    m.c_shed[0].fix(0)
    m.g_buy[0].fix(0)
    m.u_buy[0].fix(0)
    m.u_sell[0].fix(0)
    m.u_ch_p[0].fix(0)
    m.u_dh_p[0].fix(0)
    m.u_ch_h[0].fix(0)
    m.u_dh_h[0].fix(0)

    p_load = data.p_load[day_index]
    h_load = data.h_load[day_index]
    c_load = data.c_load[day_index]
    p_wt = data.p_wt_max[day_index]
    p_pv = data.p_pv_max[day_index]
    price_e = data.price_e[day_index]
    price_g = data.price_g[day_index]

    def obj_rule(mod: Any) -> Any:
        return sum(
            (
                (mod.p_buy[t] - mod.p_sell[t]) * float(price_e[t])
                + mod.g_buy[t] * float(price_g[t])
                + params.c_wt_om * mod.p_wind[t]
                + params.c_pv_om * mod.p_pv[t]
                + params.c_gt_om * mod.p_gt[t]
                + params.c_es_om * mod.p_dh[t]
                + params.c_es_om * mod.p_ch[t]
                + params.c_hp_om * mod.p_diyuan[t]
                + params.c_gb_om * mod.h_gb[t]
                + params.c_hs_om * mod.h_ch[t]
                + params.c_hs_om * mod.h_dh[t]
                + params.c_ac_om * mod.c_ac[t]
                + params.c_ec_om * mod.p_p2c[t]
                + params.M * mod.c_shed[t]
                + params.emission_chp_e * mod.p_gt[t]
                + params.emission_chp_h * mod.h_gt[t]
                + params.emission_gb * mod.h_gb[t]
                + params.emission_grid * (mod.p_buy[t] - mod.p_sell[t])
            )
            for t in T
        )

    m.objective = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    # 1. 电力系统约束
    def elec_balance_rule(mod: Any, t: int) -> Any:
        return (
            mod.p_buy[t]
            + mod.p_wind[t]
            + mod.p_pv[t]
            + mod.p_gt[t]
            + mod.p_dh[t] * constants.yita_p
            == mod.p_sell[t]
            + float(p_load[t])
            + mod.p_ch[t] / constants.yita_p
            + mod.p_diyuan[t]
            + mod.p_p2c[t]
        )

    m.elec_balance = pyo.Constraint(T, rule=elec_balance_rule)
    m.wind_fix = pyo.Constraint(T, rule=lambda mod, t: mod.p_wind[t] == float(p_wt[t]))
    m.pv_fix = pyo.Constraint(T, rule=lambda mod, t: mod.p_pv[t] == float(p_pv[t]))

    m.chp_power_link = pyo.Constraint(T, rule=lambda mod, t: mod.p_gt[t] == constants.chp_power_eff * constants.gas_lhv * mod.g_gt[t])
    m.chp_heat_link = pyo.Constraint(T, rule=lambda mod, t: mod.h_gt[t] == constants.chp_heat_eff * constants.gas_lhv * mod.g_gt[t])
    m.chp_power_upper = pyo.Constraint(T, rule=lambda mod, t: mod.p_gt[t] <= runtime.p_gt_max)
    m.chp_heat_upper = pyo.Constraint(T, rule=lambda mod, t: mod.h_gt[t] <= runtime.h_gt_max)
    m.chp_power_min = pyo.Constraint(T, rule=lambda mod, t: mod.p_gt[t] >= constants.chp_p_min)
    m.chp_heat_ge_ac = pyo.Constraint(T, rule=lambda mod, t: mod.h_gt[t] >= mod.h_ac[t])

    def chp_ramp_rule(mod: Any, t: int) -> Any:
        if t == 1:
            return pyo.Constraint.Skip
        return (-constants.chp_ramp, mod.p_gt[t] - mod.p_gt[t - 1], constants.chp_ramp)

    m.chp_ramp = pyo.Constraint(T, rule=chp_ramp_rule)

    m.ees_soc = pyo.Constraint(T, rule=lambda mod, t: capacity.cap_es * (mod.soc_p[t] - mod.soc_p[t - 1]) == mod.p_ch[t] - mod.p_dh[t])
    m.ees_ch_upper = pyo.Constraint(T, rule=lambda mod, t: mod.p_ch[t] <= mod.u_ch_p[t] * runtime.p_ch_max)
    m.ees_dh_upper = pyo.Constraint(T, rule=lambda mod, t: mod.p_dh[t] <= mod.u_dh_p[t] * runtime.p_dh_max)
    m.ees_mutex = pyo.Constraint(T, rule=lambda mod, t: mod.u_ch_p[t] + mod.u_dh_p[t] <= 1)
    m.ees_initial = pyo.Constraint(expr=m.soc_p[24] == constants.soc_initial)

    m.gshp_link = pyo.Constraint(T, rule=lambda mod, t: mod.h_diyuan[t] == constants.cop_gshp * mod.p_diyuan[t])
    m.gshp_upper = pyo.Constraint(T, rule=lambda mod, t: mod.p_diyuan[t] <= runtime.p_diyuan_max)

    m.ec_link = pyo.Constraint(T, rule=lambda mod, t: mod.c_p2c[t] == constants.cop_ec * mod.p_p2c[t])
    m.ec_upper = pyo.Constraint(T, rule=lambda mod, t: mod.p_p2c[t] <= runtime.p_p2c_max)

    # 2. 热力系统约束
    m.heat_balance = pyo.Constraint(
        T,
        rule=lambda mod, t: (
            mod.h_gt[t]
            + mod.h_diyuan[t]
            + mod.h_gb[t]
            + mod.h_dh[t] * constants.yita_h
            == float(h_load[t])
            + mod.h_ch[t] / constants.yita_p
            + mod.h_ac[t]
        ),
    )
    m.gb_link = pyo.Constraint(T, rule=lambda mod, t: mod.h_gb[t] == 0.9 * constants.gas_lhv * mod.g_gb[t])
    m.gb_upper = pyo.Constraint(T, rule=lambda mod, t: mod.h_gb[t] <= runtime.h_gb_max)
    m.ac_link = pyo.Constraint(T, rule=lambda mod, t: mod.c_ac[t] == constants.cop_ac * mod.h_ac[t])
    m.ac_upper = pyo.Constraint(T, rule=lambda mod, t: mod.h_ac[t] <= runtime.h_ac_max)

    m.esh_soc = pyo.Constraint(T, rule=lambda mod, t: capacity.cap_hs * (mod.soc_h[t] - mod.soc_h[t - 1]) == mod.h_ch[t] - mod.h_dh[t])
    m.esh_ch_upper = pyo.Constraint(T, rule=lambda mod, t: mod.h_ch[t] <= mod.u_ch_h[t] * runtime.h_ch_max)
    m.esh_dh_upper = pyo.Constraint(T, rule=lambda mod, t: mod.h_dh[t] <= mod.u_dh_h[t] * runtime.h_dh_max)
    m.esh_mutex = pyo.Constraint(T, rule=lambda mod, t: mod.u_ch_h[t] + mod.u_dh_h[t] <= 1)
    m.esh_initial = pyo.Constraint(expr=m.soc_h[24] == constants.soc_initial)

    # 3. 冷系统约束
    m.cool_balance = pyo.Constraint(T, rule=lambda mod, t: mod.c_p2c[t] + mod.c_ac[t] + mod.c_shed[t] == float(c_load[t]))

    # 4. 天然气系统约束
    m.gas_balance = pyo.Constraint(T, rule=lambda mod, t: mod.g_buy[t] == mod.g_gt[t] + mod.g_gb[t])

    # 与 MATLAB 中的二进制状态变量保持一致，附加最小能量关系以避免松弛退化
    m.buy_link = pyo.Constraint(T, rule=lambda mod, t: mod.p_buy[t] <= BIG_M * mod.u_buy[t])
    m.sell_link = pyo.Constraint(T, rule=lambda mod, t: mod.p_sell[t] <= BIG_M * mod.u_sell[t])
    m.buy_sell_mutex = pyo.Constraint(T, rule=lambda mod, t: mod.u_buy[t] + mod.u_sell[t] <= 1)

    return m


def _solve_single_day(
    day_index: int,
    capacity: CapacityVector,
    data: SystemData,
    runtime: DeviceRuntimeParams,
    params: EconomicParameters,
    constants: DownLayerConstants,
    solver_cfg: SolverConfig,
) -> DownLayerSolution:
    _require_pyomo()
    model = _build_single_day_model(day_index, capacity, data, runtime, params, constants)

    solver = pyo.SolverFactory(solver_cfg.name)
    if solver is None or not solver.available(exception_flag=False):
        raise DownLayerUnavailableError(
            f"求解器 {solver_cfg.name!r} 不可用，请安装 Highs/Gurobi。"
        )

    options: dict[str, Any] = {}
    if solver_cfg.name.lower() == "highs":
        options["mip_rel_gap"] = solver_cfg.mip_gap
    else:
        options["MIPGap"] = solver_cfg.mip_gap
    if options:
        solver.options.update(options)

    results = solver.solve(model, tee=solver_cfg.tee)

    status = str(results.solver.status)
    termination_condition = str(results.solver.termination_condition)

    p_buy = _to_numpy_25(model.p_buy)
    p_sell = _to_numpy_25(model.p_sell)
    p_ch = _to_numpy_25(model.p_ch)
    p_dh = _to_numpy_25(model.p_dh)
    soc_p = _to_numpy_25(model.soc_p)
    p_gt = _to_numpy_25(model.p_gt)
    h_gt = _to_numpy_25(model.h_gt)
    g_gt = _to_numpy_25(model.g_gt)
    p_diyuan = _to_numpy_25(model.p_diyuan)
    h_diyuan = _to_numpy_25(model.h_diyuan)
    p_p2c = _to_numpy_25(model.p_p2c)
    c_p2c = _to_numpy_25(model.c_p2c)
    g_gb = _to_numpy_25(model.g_gb)
    h_gb = _to_numpy_25(model.h_gb)
    h_ch = _to_numpy_25(model.h_ch)
    h_dh = _to_numpy_25(model.h_dh)
    soc_h = _to_numpy_25(model.soc_h)
    h_ac = _to_numpy_25(model.h_ac)
    c_ac = _to_numpy_25(model.c_ac)
    c_shed = _to_numpy_25(model.c_shed)
    g_buy = _to_numpy_25(model.g_buy)
    p_pv = _to_numpy_25(model.p_pv)
    p_wind = _to_numpy_25(model.p_wind)

    p_load_real = data.p_load_real[day_index]
    h_load_real = data.h_load_real[day_index]

    p_buy_real = (p_sell[1:] + p_load_real + p_ch[1:] / constants.yita_p + p_diyuan[1:] + p_p2c[1:]) - (
        p_wind[1:] + p_pv[1:] + p_gt[1:] + p_dh[1:] * constants.yita_p
    )
    h_gt_real = (h_load_real + h_ch[1:] / constants.yita_p + h_ac[1:]) - (
        h_diyuan[1:] + h_gb[1:] + h_dh[1:] * constants.yita_h
    )
    g_gt_real = h_gt_real / (constants.chp_heat_eff_for_post * constants.gas_lhv)
    p_gt_real = constants.chp_power_eff_for_post * constants.gas_lhv * g_gt_real
    g_buy_real = g_gt_real + g_gb[1:]

    cost_buy = float(np.sum((p_buy[1:] - p_sell[1:]) * data.price_e[day_index, 1:]))
    cost_gas = float(np.sum(g_buy[1:] * data.price_g[day_index, 1:]))
    cost_om_env = float(
        np.sum(
            params.c_wt_om * p_wind[1:]
            + params.c_pv_om * p_pv[1:]
            + params.c_gt_om * p_gt[1:]
            + params.c_es_om * p_dh[1:]
            + params.c_es_om * p_ch[1:]
            + params.c_hp_om * p_diyuan[1:]
            + params.c_gb_om * h_gb[1:]
            + params.c_hs_om * h_ch[1:]
            + params.c_hs_om * h_dh[1:]
            + params.c_ac_om * c_ac[1:]
            + params.c_ec_om * p_p2c[1:]
            + params.M * 10 * c_shed[1:]
            + params.emission_chp_e * p_gt[1:]
            + params.emission_chp_h * h_gt[1:]
            + params.emission_gb * h_gb[1:]
            + params.emission_grid * (p_buy[1:] - p_sell[1:])
        )
    )
    objective = cost_buy + cost_gas + cost_om_env

    co2 = float(
        np.sum(params.emission_chp_e * p_gt_real)
        + np.sum(params.emission_chp_h * h_gt_real)
        + np.sum(params.emission_grid * (p_buy_real - p_sell[1:]))
        + np.sum(params.emission_gb * h_gb[1:])
        + np.sum(params.M * 10 * c_shed[1:])
    )

    return DownLayerSolution(
        p_buy=p_buy,
        p_sell=p_sell,
        p_ch=p_ch,
        p_dh=p_dh,
        soc_p=soc_p,
        p_gt=p_gt,
        h_gt=h_gt,
        g_gt=g_gt,
        p_diyuan=p_diyuan,
        h_diyuan=h_diyuan,
        p_p2c=p_p2c,
        c_p2c=c_p2c,
        g_gb=g_gb,
        h_gb=h_gb,
        h_ch=h_ch,
        h_dh=h_dh,
        soc_h=soc_h,
        h_ac=h_ac,
        c_ac=c_ac,
        c_shed=_to_numpy_25(model.c_shed),
        g_buy=g_buy,
        p_pv=p_pv,
        p_wind=p_wind,
        objective=objective,
        solver_status=status,
        termination_condition=termination_condition,
    )


def _solution_to_day_result(day_index: int, sol: DownLayerSolution, data: SystemData, constants: DownLayerConstants, params: EconomicParameters) -> DayResult:
    p_buy_real = (sol.p_sell[1:] + data.p_load_real[day_index] + sol.p_ch[1:] / constants.yita_p + sol.p_diyuan[1:] + sol.p_p2c[1:]) - (
        sol.p_wind[1:] + sol.p_pv[1:] + sol.p_gt[1:] + sol.p_dh[1:] * constants.yita_p
    )
    h_gt_real = (data.h_load_real[day_index] + sol.h_ch[1:] / constants.yita_p + sol.h_ac[1:]) - (
        sol.h_diyuan[1:] + sol.h_gb[1:] + sol.h_dh[1:] * constants.yita_h
    )
    g_gt_real = h_gt_real / (constants.chp_heat_eff_for_post * constants.gas_lhv)
    p_gt_real = constants.chp_power_eff_for_post * constants.gas_lhv * g_gt_real
    g_buy_real = g_gt_real + sol.g_gb[1:]

    cost_buy = float(np.sum((sol.p_buy[1:] - sol.p_sell[1:]) * data.price_e[day_index, 1:]))
    cost_gas = float(np.sum(sol.g_buy[1:] * data.price_g[day_index, 1:]))
    cost_om_env = float(
        np.sum(
            params.c_wt_om * sol.p_wind[1:]
            + params.c_pv_om * sol.p_pv[1:]
            + params.c_gt_om * sol.p_gt[1:]
            + params.c_es_om * sol.p_dh[1:]
            + params.c_es_om * sol.p_ch[1:]
            + params.c_hp_om * sol.p_diyuan[1:]
            + params.c_gb_om * sol.h_gb[1:]
            + params.c_hs_om * sol.h_ch[1:]
            + params.c_hs_om * sol.h_dh[1:]
            + params.c_ac_om * sol.c_ac[1:]
            + params.c_ec_om * sol.p_p2c[1:]
            + params.emission_chp_e * sol.p_gt[1:]
            + params.emission_chp_h * sol.h_gt[1:]
            + params.emission_gb * sol.h_gb[1:]
            + params.emission_grid * (sol.p_buy[1:] - sol.p_sell[1:])
        )
    )
    co2 = float(
        np.sum(params.emission_chp_e * p_gt_real)
        + np.sum(params.emission_chp_h * h_gt_real)
        + np.sum(params.emission_grid * (p_buy_real - sol.p_sell[1:]))
        + np.sum(params.emission_gb * sol.h_gb[1:])
    )

    return DayResult(
        day_index=day_index,
        status=sol.solver_status,
        termination_condition=sol.termination_condition,
        objective=sol.objective,
        cost_real=cost_buy + cost_gas + cost_om_env,
        co2=co2,
        cost_buy=cost_buy,
        cost_gas=cost_gas,
        cost_om_env=cost_om_env,
        p_buy=sol.p_buy[1:],
        p_sell=sol.p_sell[1:],
        p_ch=sol.p_ch[1:],
        p_dh=sol.p_dh[1:],
        soc_p=sol.soc_p[1:],
        p_gt=sol.p_gt[1:],
        h_gt=sol.h_gt[1:],
        g_gt=sol.g_gt[1:],
        p_diyuan=sol.p_diyuan[1:],
        h_diyuan=sol.h_diyuan[1:],
        p_p2c=sol.p_p2c[1:],
        c_p2c=sol.c_p2c[1:],
        g_gb=sol.g_gb[1:],
        h_gb=sol.h_gb[1:],
        h_ch=sol.h_ch[1:],
        h_dh=sol.h_dh[1:],
        soc_h=sol.soc_h[1:],
        h_ac=sol.h_ac[1:],
        c_ac=sol.c_ac[1:],
        g_buy=sol.g_buy[1:],
        p_pv=sol.p_pv[1:],
        p_wind=sol.p_wind[1:],
        p_buy_real=p_buy_real,
        h_gt_real=h_gt_real,
        g_gt_real=g_gt_real,
        p_gt_real=p_gt_real,
        g_buy_real=g_buy_real,
    )


def down_layer(
    cap_es: float,
    cap_pv: float,
    cap_wind: float,
    cap_gt: float,
    cap_diyuan: float,
    cap_gb: float,
    cap_hs: float,
    cap_ac: float,
    cap_p2c: float,
    data: SystemData | None = None,
    params: EconomicParameters | None = None,
    constants: DownLayerConstants | None = None,
    solver_cfg: SolverConfig | None = None,
) -> DownLayerResult:
    """复现 MATLAB `my_down_layer.m` 的下层运行调度模型。"""

    data = data or load_system_data()
    params = params or get_default_parameters()
    constants = constants or get_default_down_layer_constants()
    solver_cfg = solver_cfg or get_default_solver_config()
    capacity = CapacityVector(
        cap_es=cap_es,
        cap_pv=cap_pv,
        cap_wind=cap_wind,
        cap_gt=cap_gt,
        cap_diyuan=cap_diyuan,
        cap_gb=cap_gb,
        cap_hs=cap_hs,
        cap_ac=cap_ac,
        cap_p2c=cap_p2c,
    )
    _validate_inputs(capacity, data)
    runtime = build_device_runtime_params(capacity, constants)

    day_results = []
    total_objective = 0.0
    total_cost_real = 0.0
    total_co2 = 0.0
    print(
        f"[DownLayer] 开始求解：容量={capacity.as_tuple()}，"
        f"典型日数量={constants.num_typical_days}",
        flush=True,
    )
    for day_index in range(4):
        print(f"[DownLayer] 典型日 {day_index + 1}/{constants.num_typical_days} 开始求解", flush=True)
        day_start = __import__('time').perf_counter()
        sol = _solve_single_day(day_index, capacity, data, runtime, params, constants, solver_cfg)
        day = _solution_to_day_result(day_index, sol, data, constants, params)
        day_results.append(day)
        total_objective += day.objective
        total_cost_real += day.cost_real
        total_co2 += day.co2
        day_elapsed = __import__('time').perf_counter() - day_start
        print(
            f"[DownLayer] 典型日 {day_index + 1}/{constants.num_typical_days} 完成 | "
            f"状态={day.status} | 终止条件={day.termination_condition} | "
            f"成本={day.cost_real:.4f} | 用时={day_elapsed:.1f}s",
            flush=True,
        )
    print(
        f"[DownLayer] 完成求解 | total_objective={total_objective:.4f} | "
        f"total_cost_real={total_cost_real:.4f} | total_co2={total_co2:.4f}",
        flush=True,
    )

    return DownLayerResult(
        day_results=tuple(day_results),
        total_objective=total_objective,
        total_cost_real=total_cost_real,
        total_co2=total_co2,
    )


def summarize_result(result: DownLayerResult) -> dict[str, float]:
    """提取便于上层使用的标量摘要。"""

    return {
        "cost1": result.cost1,
        "cost2": result.cost2,
        "cost3": result.cost3,
        "cost4": result.cost4,
        "co2_1": result.co2_1,
        "co2_2": result.co2_2,
        "co2_3": result.co2_3,
        "co2_4": result.co2_4,
        "total_objective": result.total_objective,
        "total_cost_real": result.total_cost_real,
        "total_co2": result.total_co2,
    }
