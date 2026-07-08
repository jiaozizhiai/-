"""下层结果摘要测试。"""

from __future__ import annotations

import unittest

import numpy as np

from src.down_layer import DayResult, DownLayerResult, summarize_result


class TestDownLayerSummary(unittest.TestCase):
    def test_summarize_result(self) -> None:
        zeros24 = np.zeros(24, dtype=float)
        day = DayResult(
            day_index=0,
            status="ok",
            termination_condition="optimal",
            objective=1.0,
            cost_real=2.0,
            co2=3.0,
            cost_buy=0.4,
            cost_gas=0.5,
            cost_om_env=1.1,
            p_buy=zeros24,
            p_sell=zeros24,
            p_ch=zeros24,
            p_dh=zeros24,
            soc_p=zeros24,
            p_gt=zeros24,
            h_gt=zeros24,
            g_gt=zeros24,
            p_diyuan=zeros24,
            h_diyuan=zeros24,
            p_p2c=zeros24,
            c_p2c=zeros24,
            g_gb=zeros24,
            h_gb=zeros24,
            h_ch=zeros24,
            h_dh=zeros24,
            soc_h=zeros24,
            h_ac=zeros24,
            c_ac=zeros24,
            g_buy=zeros24,
            p_pv=zeros24,
            p_wind=zeros24,
            p_buy_real=zeros24,
            h_gt_real=zeros24,
            g_gt_real=zeros24,
            p_gt_real=zeros24,
            g_buy_real=zeros24,
        )
        result = DownLayerResult(
            day_results=(day, day, day, day),
            total_objective=4.0,
            total_cost_real=8.0,
            total_co2=12.0,
        )

        summary = summarize_result(result)
        self.assertEqual(summary["cost1"], 2.0)
        self.assertEqual(summary["cost4"], 2.0)
        self.assertEqual(summary["co2_2"], 3.0)
        self.assertEqual(summary["total_objective"], 4.0)
        self.assertEqual(summary["total_cost_real"], 8.0)
        self.assertEqual(summary["total_co2"], 12.0)


if __name__ == "__main__":
    unittest.main()
