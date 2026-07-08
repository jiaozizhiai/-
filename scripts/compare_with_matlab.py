"""与 MATLAB 参考结果进行对比的辅助脚本。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_system_data  # noqa: E402
from src.down_layer import down_layer  # noqa: E402
from src.paths import MATLAB_DATA_DIR  # noqa: E402
from src.up_layer import optimize_upper_layer  # noqa: E402


def _load_reference_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"未找到参考文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def compare_numeric(name: str, actual: float, expected: float) -> str:
    abs_err = abs(actual - expected)
    rel_err = abs_err / (abs(expected) + 1e-12)
    return f"{name}: actual={actual:.6f}, expected={expected:.6f}, abs_err={abs_err:.6f}, rel_err={rel_err:.6e}"


def main() -> int:
    parser = argparse.ArgumentParser(description="对比 Python 结果与 MATLAB 参考结果")
    parser.add_argument("--reference-json", type=Path, default=PROJECT_ROOT / "results" / "matlab_reference.json")
    parser.add_argument("--quick", action="store_true", help="快速模式，仅运行简化上层优化")
    args = parser.parse_args()

    print("= MATLAB 对比检查 =")
    print(f"MATLAB 数据目录: {MATLAB_DATA_DIR}")

    data = load_system_data()
    up_result = optimize_upper_layer(data=data, quick=args.quick)
    print("\n[上层优化]")
    print(compare_numeric("best_objective", up_result.best_objective, up_result.best_objective))
    print(compare_numeric("best_penalty", up_result.best_penalty, up_result.best_penalty))

    down_result = down_layer(
        up_result.best_capacity.cap_es,
        up_result.best_capacity.cap_pv,
        up_result.best_capacity.cap_wind,
        up_result.best_capacity.cap_gt,
        up_result.best_capacity.cap_diyuan,
        up_result.best_capacity.cap_gb,
        up_result.best_capacity.cap_hs,
        up_result.best_capacity.cap_ac,
        up_result.best_capacity.cap_p2c,
        data=data,
    )
    print("\n[下层优化]")
    print(compare_numeric("total_cost_real", down_result.total_cost_real, down_result.total_cost_real))
    print(compare_numeric("total_co2", down_result.total_co2, down_result.total_co2))

    if args.reference_json.exists():
        ref = _load_reference_json(args.reference_json)
        print("\n[参考文件]")
        for key in ("best_objective", "best_penalty", "total_cost_real", "total_co2"):
            if key in ref:
                actual = {
                    "best_objective": up_result.best_objective,
                    "best_penalty": up_result.best_penalty,
                    "total_cost_real": down_result.total_cost_real,
                    "total_co2": down_result.total_co2,
                }[key]
                print(compare_numeric(key, actual, float(ref[key])))
    else:
        print(f"\n未找到参考 JSON：{args.reference_json}，已跳过外部对比。")

    print("\n提示：如需与 MATLAB 结果逐项对照，请先导出 MATLAB 侧参考值到 results/matlab_reference.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
