"""GA-PSO 的位置与速度更新。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class RNGProtocol(Protocol):
    def random(self, size: int | tuple[int, ...] | None = None) -> np.ndarray | float: ...
    def normal(self, loc: float = 0.0, scale: float = 1.0, size: int | tuple[int, ...] | None = None) -> np.ndarray | float: ...
    def integers(self, low: int, high: int | None = None, size: int | tuple[int, ...] | None = None) -> np.ndarray | int: ...


@dataclass(frozen=True)
class GAPSOUpdateResult:
    """单次 GA-PSO 更新结果。"""

    position: np.ndarray
    velocity: np.ndarray


def _as_1d_array(value: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    return arr.copy()


def ga_pso_update(
    position: np.ndarray | list[float] | tuple[float, ...],
    velocity: np.ndarray | list[float] | tuple[float, ...],
    pbest_position: np.ndarray | list[float] | tuple[float, ...],
    gbest_position: np.ndarray | list[float] | tuple[float, ...],
    w: float,
    c1: float,
    c2: float,
    mutation_rate: float,
    crossover_rate: float,
    speed: np.ndarray | list[float] | tuple[float, ...] | float,
    rng: RNGProtocol | None = None,
) -> GAPSOUpdateResult:
    """执行一次粒子位置更新，并加入变异与交叉扰动。"""

    rng = rng or np.random.default_rng()
    position_arr = _as_1d_array(position)
    velocity_arr = _as_1d_array(velocity)
    pbest_arr = _as_1d_array(pbest_position)
    gbest_arr = _as_1d_array(gbest_position)
    speed_arr = np.asarray(speed, dtype=np.float64)
    if speed_arr.ndim == 0:
        speed_arr = np.full_like(position_arr, float(speed_arr))
    else:
        speed_arr = speed_arr.reshape(-1)

    if not (position_arr.shape == velocity_arr.shape == pbest_arr.shape == gbest_arr.shape == speed_arr.shape):
        raise ValueError("position/velocity/pbest/gbest/speed 维度必须一致")

    # 标准 PSO 更新：惯性项 + 认知项 + 社会项
    r1 = float(rng.random())
    r2 = float(rng.random())
    new_velocity = velocity_arr * w + c1 * r1 * (pbest_arr - position_arr) + c2 * r2 * (gbest_arr - position_arr)
    new_position = position_arr + new_velocity

    # 速度限幅
    new_velocity = np.clip(new_velocity, -speed_arr, speed_arr)

    # 变异：对当前粒子位置引入随机扰动
    if float(rng.random()) < mutation_rate:
        mutation = np.asarray(rng.normal(loc=0.0, scale=0.1, size=new_position.shape), dtype=np.float64)
        new_position = new_position + mutation * new_position

    # 交叉：沿用 MATLAB 代码中的单点交换思想
    if float(rng.random()) < crossover_rate and new_position.size > 1:
        crossover_point = int(rng.integers(1, new_position.size))
        new_position = np.concatenate([position_arr[:crossover_point], position_arr[crossover_point:]])

    return GAPSOUpdateResult(position=new_position, velocity=new_velocity)
