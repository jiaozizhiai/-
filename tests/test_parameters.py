"""参数、边界与投资折算测试。"""

from __future__ import annotations

import unittest

from src.config import (
    CapacityBounds,
    CapacityVector,
    GaPsoConfig,
    MATLAB_CAPACITY_BOUNDS_REFERENCE,
    MATLAB_DOWN_LAYER_REFERENCE,
    MATLAB_GA_PSO_REFERENCE,
    build_device_runtime_params,
    boundary_penalty,
    get_default_down_layer_constants,
    total_boundary_penalty,
)
from src.parameters import (
    MATLAB_PARAMETER_REFERENCE,
    annual_investment_cost,
    crf,
    get_default_parameters,
)


class TestParameters(unittest.TestCase):
    def test_all_scalars_match_matlab(self) -> None:
        p = get_default_parameters()
        for name, expected in MATLAB_PARAMETER_REFERENCE.items():
            actual = getattr(p, name)
            self.assertEqual(actual, expected, msg=name)

    def test_crf_formula(self) -> None:
        p = get_default_parameters()
        # 电储能：res=10, rp=0.08
        expected = 0.08 * (1.08**10) / ((1.08**10) - 1)
        self.assertAlmostEqual(crf(p.rp, p.res), expected, places=12)

    def test_annual_investment_example(self) -> None:
        """用 MATLAB 默认容量中值估算 C_touzi。"""
        cap = CapacityVector(
            cap_es=600, cap_pv=750, cap_wind=500, cap_gt=1000,
            cap_diyuan=400, cap_gb=175, cap_hs=500, cap_ac=500, cap_p2c=125,
        )
        cost = annual_investment_cost(
            cap.cap_es, cap.cap_pv, cap.cap_wind, cap.cap_gt,
            cap.cap_diyuan, cap.cap_gb, cap.cap_hs, cap.cap_ac,
        )
        self.assertGreater(cost, 0)
        # 手工核对首项：CRF(0.08,10)*1500*600
        first_term = crf(0.08, 10) * 1500 * 600
        self.assertAlmostEqual(first_term, crf(0.08, 10) * 1500 * 600)
        self.assertGreater(cost, first_term)


class TestConfig(unittest.TestCase):
    def test_ga_pso_params(self) -> None:
        cfg = GaPsoConfig()
        for name, expected in MATLAB_GA_PSO_REFERENCE.items():
            self.assertEqual(getattr(cfg, name), expected, msg=name)

    def test_capacity_bounds(self) -> None:
        b = CapacityBounds()
        for name, expected in MATLAB_CAPACITY_BOUNDS_REFERENCE.items():
            self.assertEqual(getattr(b, name), expected, msg=name)

    def test_down_layer_constants(self) -> None:
        c = get_default_down_layer_constants()
        for name, expected in MATLAB_DOWN_LAYER_REFERENCE.items():
            if name == "mip_gap":
                continue  # 在 SolverConfig 中
            self.assertEqual(getattr(c, name), expected, msg=name)

    def test_device_runtime_params(self) -> None:
        cap = CapacityVector(
            cap_es=600, cap_pv=750, cap_wind=500, cap_gt=1000,
            cap_diyuan=400, cap_gb=175, cap_hs=500, cap_ac=500, cap_p2c=125,
        )
        dev = build_device_runtime_params(cap)
        self.assertAlmostEqual(dev.p_cap, 600)
        self.assertAlmostEqual(dev.p_ch_max, 300)   # 0.5 * 600
        self.assertAlmostEqual(dev.p_gt_max, 400)   # 1000 * 0.4
        self.assertAlmostEqual(dev.h_gt_max, 400)
        self.assertAlmostEqual(dev.p_diyuan_max, 400)
        self.assertAlmostEqual(dev.p_p2c_max, 125)
        self.assertAlmostEqual(dev.h_gb_max, 175)
        self.assertAlmostEqual(dev.h_cap, 500)
        self.assertAlmostEqual(dev.h_ac_max, 500)
        self.assertAlmostEqual(dev.yita_p, 0.95)

    def test_boundary_penalty(self) -> None:
        cfg = GaPsoConfig()
        self.assertEqual(boundary_penalty(500, 400, 800, cfg.penalty_M), 0.0)
        # max(|900-800|, |900-400|) = 500，与 MATLAB 一致
        self.assertEqual(boundary_penalty(900, 400, 800, cfg.penalty_M), 500 * cfg.penalty_M)
        self.assertEqual(boundary_penalty(300, 400, 800, cfg.penalty_M), 500 * cfg.penalty_M)

    def test_total_boundary_penalty_in_bounds(self) -> None:
        cap = CapacityVector(600, 750, 500, 1000, 400, 175, 500, 500, 125)
        self.assertEqual(total_boundary_penalty(cap), 0.0)


if __name__ == "__main__":
    unittest.main()
