"""验证参数、容量边界与投资折算公式。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CapacityBounds,
    CapacityVector,
    GaPsoConfig,
    SolverConfig,
    build_device_runtime_params,
    get_default_capacity_bounds,
    get_default_down_layer_constants,
    get_default_ga_pso_config,
    total_boundary_penalty,
)
from src.parameters import (  # noqa: E402
    annual_investment_cost,
    crf,
    daily_investment_cost,
    get_default_parameters,
)


def check_parameters() -> list[str]:
    from src.parameters import MATLAB_PARAMETER_REFERENCE

    errors = []
    p = get_default_parameters()
    for name, expected in MATLAB_PARAMETER_REFERENCE.items():
        if getattr(p, name) != expected:
            errors.append(f"EconomicParameters.{name}: {getattr(p, name)} != {expected}")
    return errors


def check_crf_values() -> list[str]:
    """CRF 与公式 rp*(1+rp)^n/((1+rp)^n-1) 逐项一致。"""
    p = get_default_parameters()
    errors = []
    for label, n in [("res=10", p.res), ("rpv=20", p.rpv), ("rgt=15", p.rgt)]:
        expected = p.rp * (1 + p.rp) ** n / ((1 + p.rp) ** n - 1)
        val = crf(p.rp, n)
        if abs(val - expected) > 1e-15:
            errors.append(f"CRF({label})={val}, formula={expected}")
    return errors


def check_investment_formula() -> list[str]:
    """验证 C_touzi 分项与 MATLAB 公式一致。"""
    cap = CapacityVector(600, 750, 500, 1000, 400, 175, 500, 500, 125)
    p = get_default_parameters()
    total = annual_investment_cost(
        cap.cap_es, cap.cap_pv, cap.cap_wind, cap.cap_gt,
        cap.cap_diyuan, cap.cap_gb, cap.cap_hs, cap.cap_ac, p,
    )
    manual = (
        crf(p.rp, p.res) * p.ces * 600
        + crf(p.rp, p.rpv) * p.cpv * 750
        + crf(p.rp, p.rwind) * p.cwind * 500
        + crf(p.rp, p.rgt) * p.cgt * 1000
        + crf(p.rp, p.rhp) * p.chp * 400
        + crf(p.rp, p.rgb) * p.cgb * 175
        + crf(p.rp, p.rhs) * p.chs * 500
        + crf(p.rp, p.rac) * p.cac * 500
    )
    if abs(total - manual) > 1e-6:
        return [f"C_touzi 不一致: {total} vs {manual}"]
    daily = daily_investment_cost(
        cap.cap_es, cap.cap_pv, cap.cap_wind, cap.cap_gt,
        cap.cap_diyuan, cap.cap_gb, cap.cap_hs, cap.cap_ac, p,
    )
    if abs(daily - total / (10 * 365)) > 1e-9:
        return [f"daily_investment 折算错误: {daily}"]
    return []


def check_config_summary() -> None:
    cfg = get_default_ga_pso_config()
    bounds = get_default_capacity_bounds()
    dl = get_default_down_layer_constants()
    solver = SolverConfig()
    cap = CapacityVector(600, 750, 500, 1000, 400, 175, 500, 500, 125)
    dev = build_device_runtime_params(cap, dl)

    print(f"  GA-PSO       : particles={cfg.number}, iter={cfg.iter_max}, w={cfg.w}")
    print(f"  惩罚系数     : upper M={cfg.penalty_M:.0e}, down_layer M={get_default_parameters().M:.0e}")
    print(f"  容量维度     : {len(bounds.names)} 个变量")
    print(f"  C_touzi 示例 : {annual_investment_cost(cap.cap_es, cap.cap_pv, cap.cap_wind, cap.cap_gt, cap.cap_diyuan, cap.cap_gb, cap.cap_hs, cap.cap_ac):,.0f} 元/年")
    print(f"  日投资折算   : {daily_investment_cost(cap.cap_es, cap.cap_pv, cap.cap_wind, cap.cap_gt, cap.cap_diyuan, cap.cap_gb, cap.cap_hs, cap.cap_ac):,.2f} 元/典型日")
    print(f"  设备参数示例 : p_gt_max={dev.p_gt_max:.0f} kW, p_ch_max={dev.p_ch_max:.0f} kW")
    print(f"  求解器       : {solver.name}, MIPGap={solver.mip_gap}")
    print(f"  边界惩罚(内点): {total_boundary_penalty(cap):.0f}")


def main() -> int:
    print("=" * 55)
    print("参数与配置自检")
    print("=" * 55)

    all_errors: list[str] = []

    print("\n[1] EconomicParameters 与 MATLAB 对照")
    errs = check_parameters()
    if errs:
        all_errors.extend(errs)
        for e in errs[:5]:
            print(f"  [FAIL] {e}")
    else:
        print(f"  [OK] {len(get_default_parameters().__dataclass_fields__)} 个字段全部一致")

    print("\n[2] CRF 公式抽查")
    errs = check_crf_values()
    if errs:
        all_errors.extend(errs)
        for e in errs:
            print(f"  [FAIL] {e}")
    else:
        print("  [OK] CRF 计算正确")

    print("\n[3] C_touzi 投资成本公式")
    errs = check_investment_formula()
    if errs:
        all_errors.extend(errs)
        for e in errs:
            print(f"  [FAIL] {e}")
    else:
        print("  [OK] 等年值 / 日折算公式正确")

    print("\n[4] unittest 单元测试")
    suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_parameters")
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=0)
    result = runner.run(suite)
    if not result.wasSuccessful():
        all_errors.append(f"unittest 失败: {len(result.failures)} failures, {len(result.errors)} errors")
        print(f"  [FAIL] failures={len(result.failures)}, errors={len(result.errors)}")
    else:
        print(f"  [OK] {result.testsRun} 个测试全部通过")

    print("\n[5] 配置摘要")
    check_config_summary()

    print("\n" + "=" * 55)
    if all_errors:
        print(f"自检未通过，共 {len(all_errors)} 项错误")
        return 1
    print("参数与配置自检通过")
    print("=" * 55)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
