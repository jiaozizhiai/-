"""上层优化辅助函数测试。"""

from __future__ import annotations

import unittest

import numpy as np

from src.ga_pso import ga_pso_update
from src.up_layer import _clip_to_bounds
from src.config import CapacityBounds


class TestGAPSO(unittest.TestCase):
    def test_ga_pso_update_shapes(self) -> None:
        position = np.array([1.0, 2.0, 3.0], dtype=float)
        velocity = np.array([0.1, 0.1, 0.1], dtype=float)
        pbest = np.array([1.5, 2.5, 3.5], dtype=float)
        gbest = np.array([2.0, 3.0, 4.0], dtype=float)
        speed = np.array([0.2, 0.2, 0.2], dtype=float)

        result = ga_pso_update(
            position=position,
            velocity=velocity,
            pbest_position=pbest,
            gbest_position=gbest,
            w=0.8,
            c1=0.5,
            c2=0.5,
            mutation_rate=0.0,
            crossover_rate=0.0,
            speed=speed,
            rng=np.random.default_rng(0),
        )

        self.assertEqual(result.position.shape, position.shape)
        self.assertEqual(result.velocity.shape, velocity.shape)

    def test_clip_to_bounds(self) -> None:
        bounds = CapacityBounds()
        values = np.array([100.0, 1000.0, 300.0, 1500.0, 100.0, 100.0, 100.0, 100.0, 100.0])
        clipped = _clip_to_bounds(values, bounds)
        self.assertTrue(np.all(clipped >= bounds.mins()))
        self.assertTrue(np.all(clipped <= bounds.maxs()))


if __name__ == "__main__":
    unittest.main()
