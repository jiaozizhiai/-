"""上层 GA-PSO 双层优化主流程。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable

import numpy as np

from src.config import (
    CapacityBounds,
    CapacityVector,
    GaPsoConfig,
    SolverConfig,
    get_default_capacity_bounds,
    get_default_ga_pso_config,
    total_boundary_penalty,
)
from src.data_loader import SystemData, load_system_data
from src.down_layer import DownLayerResult, down_layer
from src.ga_pso import GAPSOUpdateResult, ga_pso_update
from src.parameters import annual_investment_cost, get_default_parameters


@dataclass(frozen=True)
class UpperLayerResult:
    """上层优化结果。"""

    best_capacity: CapacityVector
    best_objective: float
    best_penalty: float
    best_investment_daily: float
    best_operating_cost: float
    best_down_layer: DownLayerResult
    record: np.ndarray = field(repr=False)
    penalty_record: np.ndarray = field(repr=False)
    investment_record: np.ndarray = field(repr=False)
    operating_record: np.ndarray = field(repr=False)


@dataclass
class _ParticleState:
    position: np.ndarray
    velocity: np.ndarray
    pbest_position: np.ndarray
    pbest_fitness: float
    pbest_penalty: float
    pbest_investment_daily: float
    pbest_operating_cost: float
    pbest_down_layer: DownLayerResult | None

    current_fitness: float = np.inf
    current_penalty: float = np.inf
    current_investment_daily: float = np.inf
    current_operating_cost: float = np.inf
    current_down_layer: DownLayerResult | None = None


def _to_capacity_vector(values: np.ndarray) -> CapacityVector:
    return CapacityVector(*map(float, values.tolist()))


def _clip_to_bounds(values: np.ndarray, bounds: CapacityBounds) -> np.ndarray:
    return np.clip(values, bounds.mins(), bounds.maxs())


def _init_population(
    cfg: GaPsoConfig,
    bounds: CapacityBounds,
    rng: np.random.Generator,
) -> list[_ParticleState]:
    min_vals = bounds.mins()
    max_vals = bounds.maxs()
    span = max_vals - min_vals
    speed_limit = np.clip(cfg.speed_factor * span, 1e-9, None)

    particles: list[_ParticleState] = []
    for _ in range(cfg.number):
        position = rng.uniform(min_vals, max_vals)
        velocity = rng.uniform(-speed_limit, speed_limit)
        particles.append(
            _ParticleState(
                position=position,
                velocity=velocity,
                pbest_position=position.copy(),
                pbest_fitness=np.inf,
                pbest_penalty=np.inf,
                pbest_investment_daily=np.inf,
                pbest_operating_cost=np.inf,
                pbest_down_layer=None,
            )
        )
    return particles


def _evaluate_particle(
    position: np.ndarray,
    data: SystemData,
    bounds: CapacityBounds,
    cfg: GaPsoConfig,
    solver_cfg: SolverConfig,
    seed: int | None = None,
) -> tuple[float, float, float, float, DownLayerResult]:
    cap = _to_capacity_vector(position)
    penalty = total_boundary_penalty(cap, bounds, cfg)
    dl = down_layer(
        cap.cap_es,
        cap.cap_pv,
        cap.cap_wind,
        cap.cap_gt,
        cap.cap_diyuan,
        cap.cap_gb,
        cap.cap_hs,
        cap.cap_ac,
        cap.cap_p2c,
        data=data,
        solver_cfg=solver_cfg,
    )
    params = get_default_parameters()
    investment_annual = annual_investment_cost(
        cap.cap_es,
        cap.cap_pv,
        cap.cap_wind,
        cap.cap_gt,
        cap.cap_diyuan,
        cap.cap_gb,
        cap.cap_hs,
        cap.cap_ac,
        params,
    )
    investment_daily = investment_annual / (cfg.planning_years * 365)
    operating_cost = dl.total_cost_real
    fitness = penalty + investment_daily + operating_cost
    return fitness, penalty, investment_daily, operating_cost, dl


def optimize_upper_layer(
    data: SystemData | None = None,
    cfg: GaPsoConfig | None = None,
    bounds: CapacityBounds | None = None,
    solver_cfg: SolverConfig | None = None,
    seed: int | None = 42,
    quick: bool = False,
    initial_population: np.ndarray | None = None,
) -> UpperLayerResult:
    """运行 MATLAB `my_up_layer_GA_PSO.m` 的 Python 版主循环。"""

    data = data or load_system_data()
    cfg = cfg or get_default_ga_pso_config()
    bounds = bounds or get_default_capacity_bounds()
    solver_cfg = solver_cfg or SolverConfig()
    rng = np.random.default_rng(seed)

    if quick:
        cfg = GaPsoConfig(
            number=min(cfg.number, 4),
            v_max=cfg.v_max,
            iter_max=min(cfg.iter_max, 2),
            w=cfg.w,
            c1=cfg.c1,
            c2=cfg.c2,
            mutation_rate=cfg.mutation_rate,
            crossover_rate=cfg.crossover_rate,
            speed_factor=cfg.speed_factor,
            penalty_M=cfg.penalty_M,
            planning_years=cfg.planning_years,
        )

    particles = _init_population(cfg, bounds, rng)
    if initial_population is not None:
        init = np.asarray(initial_population, dtype=np.float64)
        if init.ndim != 2 or init.shape[1] != len(bounds.names):
            raise ValueError("initial_population 维度应为 (n, 9)")
        for idx, row in enumerate(init[: len(particles)]):
            particles[idx].position = _clip_to_bounds(row, bounds)
            particles[idx].pbest_position = particles[idx].position.copy()
    speed_limits = bounds.speed_limits(cfg)
    record = np.full(cfg.iter_max, np.nan, dtype=np.float64)
    penalty_record = np.full(cfg.iter_max, np.nan, dtype=np.float64)
    investment_record = np.full(cfg.iter_max, np.nan, dtype=np.float64)
    operating_record = np.full(cfg.iter_max, np.nan, dtype=np.float64)

    global_best_fitness = np.inf
    global_best_capacity = None
    global_best_dl: DownLayerResult | None = None
    global_best_penalty = np.inf
    global_best_investment_daily = np.inf
    global_best_operating_cost = np.inf
    global_best_total_cost = np.inf

    total_evaluations = cfg.iter_max * len(particles)
    completed_evaluations = 0
    print(
        f"[GA-PSO] 开始优化：粒子数={len(particles)}，迭代数={cfg.iter_max}，"
        f"预计评估次数={total_evaluations}",
        flush=True,
    )

    for iteration in range(cfg.iter_max):
        iter_best_fitness = np.inf
        iter_best_penalty = np.inf
        iter_best_investment = np.inf
        iter_best_operating = np.inf
        iter_best_idx = -1
        iter_start = perf_counter()
        print(f"[GA-PSO] 迭代 {iteration + 1}/{cfg.iter_max} 开始", flush=True)

        for idx, particle in enumerate(particles):
            position = _clip_to_bounds(particle.position, bounds)
            fitness, penalty, investment_daily, operating_cost, dl = _evaluate_particle(
                position, data, bounds, cfg, solver_cfg
            )
            completed_evaluations += 1
            print(
                f"[GA-PSO] 迭代 {iteration + 1}/{cfg.iter_max} | 粒子 {idx + 1}/{len(particles)} "
                f"| 已完成 {completed_evaluations}/{total_evaluations} | 适应度={fitness:.4f}",
                flush=True,
            )
            particle.current_fitness = fitness
            particle.current_penalty = penalty
            particle.current_investment_daily = investment_daily
            particle.current_operating_cost = operating_cost
            particle.current_down_layer = dl
            particle.position = position

            if fitness < particle.pbest_fitness:
                particle.pbest_fitness = fitness
                particle.pbest_position = position.copy()
                particle.pbest_penalty = penalty
                particle.pbest_investment_daily = investment_daily
                particle.pbest_operating_cost = operating_cost
                particle.pbest_down_layer = dl

            if fitness < iter_best_fitness:
                iter_best_fitness = fitness
                iter_best_penalty = penalty
                iter_best_investment = investment_daily
                iter_best_operating = operating_cost
                iter_best_idx = idx

        if iter_best_idx >= 0:
            best_particle = particles[iter_best_idx]
            if iter_best_fitness < global_best_fitness:
                global_best_fitness = iter_best_fitness
                global_best_capacity = best_particle.pbest_position.copy()
                global_best_dl = best_particle.pbest_down_layer
                global_best_penalty = best_particle.pbest_penalty
                global_best_investment_daily = best_particle.pbest_investment_daily
                global_best_operating_cost = best_particle.pbest_operating_cost
                global_best_total_cost = best_particle.pbest_penalty + best_particle.pbest_investment_daily + best_particle.pbest_operating_cost

        # 记录当前迭代最优
        record[iteration] = global_best_fitness
        penalty_record[iteration] = global_best_penalty
        investment_record[iteration] = global_best_investment_daily
        operating_record[iteration] = global_best_operating_cost

        elapsed = perf_counter() - iter_start
        print(
            f"[GA-PSO] 迭代 {iteration + 1}/{cfg.iter_max} 结束 | "
            f"当前全局最优={global_best_fitness:.4f} | 用时={elapsed:.1f}s",
            flush=True,
        )

        # 更新所有粒子
        if global_best_capacity is None:
            raise RuntimeError("全局最优尚未初始化")
        for particle in particles:
            update = ga_pso_update(
                position=particle.position,
                velocity=particle.velocity,
                pbest_position=particle.pbest_position,
                gbest_position=global_best_capacity,
                w=cfg.w,
                c1=cfg.c1,
                c2=cfg.c2,
                mutation_rate=cfg.mutation_rate,
                crossover_rate=cfg.crossover_rate,
                speed=speed_limits,
                rng=rng,
            )
            particle.position = _clip_to_bounds(update.position, bounds)
            particle.velocity = np.clip(update.velocity, -speed_limits, speed_limits)

    if global_best_capacity is None or global_best_dl is None:
        raise RuntimeError("未得到有效最优解")

    return UpperLayerResult(
        best_capacity=_to_capacity_vector(global_best_capacity),
        best_objective=float(global_best_fitness),
        best_penalty=float(global_best_penalty),
        best_investment_daily=float(global_best_investment_daily),
        best_operating_cost=float(global_best_operating_cost),
        best_down_layer=global_best_dl,
        record=record,
        penalty_record=penalty_record,
        investment_record=investment_record,
        operating_record=operating_record,
    )
