"""命令行入口：运行容量优化并生成结果文件。"""

from __future__ import annotations

import argparse
import pickle
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TextIO

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import SystemData, load_system_data  # noqa: E402
from src.plotting import save_balance_plots, save_convergence_plot, write_text_report  # noqa: E402
from src.up_layer import UpperLayerResult, optimize_upper_layer  # noqa: E402

RESULT_PKL_NAME = "last_result.pkl"


class _Tee(TextIO):
    def __init__(self, *streams: TextIO):
        self._streams = streams

    def write(self, s: str) -> int:
        for stream in self._streams:
            stream.write(s)
            stream.flush()
        return len(s)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()

    def writable(self) -> bool:
        return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="综合能源系统容量配置-运行调度双层优化")
    parser.add_argument("--quick", action="store_true", help="快速调试模式，减少粒子数和迭代数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results", help="结果输出目录")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="从上次保存的 last_result.pkl 重新生成报告与图表，跳过 GA-PSO",
    )
    return parser


def _save_result_cache(output_dir: Path, result: UpperLayerResult, data: SystemData) -> Path:
    cache_path = output_dir / RESULT_PKL_NAME
    with cache_path.open("wb") as f:
        pickle.dump({"result": result, "data": data}, f)
    return cache_path


def _load_result_cache(output_dir: Path) -> tuple[UpperLayerResult, SystemData]:
    cache_path = output_dir / RESULT_PKL_NAME
    with cache_path.open("rb") as f:
        saved = pickle.load(f)
    return saved["result"], saved["data"]


def _generate_outputs(
    result: UpperLayerResult,
    data: SystemData,
    output_dir: Path,
) -> tuple[Path, Path, Path, list[Path]]:
    balance_dir = output_dir / "balance"
    report_path = output_dir / "result_report.txt"
    convergence_path = output_dir / "convergence.png"

    write_text_report(result, report_path)
    print(f"[Main] 文本报告已写入: {report_path}", flush=True)

    save_convergence_plot(result.record, data.normal_pso_record, convergence_path)
    print(f"[Main] 收敛曲线已写入: {convergence_path}", flush=True)

    balance_paths = save_balance_plots(result.best_down_layer, data, balance_dir)
    print(f"[Main] 平衡图已写入: {balance_dir}（共 {len(balance_paths)} 张）", flush=True)
    return report_path, convergence_path, balance_dir, balance_paths


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"

    log_mode = "a" if args.plot_only else "w"
    with log_path.open(log_mode, encoding="utf-8") as log_file:
        tee = _Tee(sys.stdout, log_file)
        with redirect_stdout(tee), redirect_stderr(tee):
            print(f"[Main] 日志将写入: {log_path}", flush=True)

            if args.plot_only:
                cache_path = output_dir / RESULT_PKL_NAME
                if not cache_path.exists():
                    print(f"[Main] 错误：未找到 {cache_path}，请先运行完整优化。", flush=True)
                    return 1
                print(f"[Main] 从缓存加载结果: {cache_path}", flush=True)
                result, data = _load_result_cache(output_dir)
            else:
                data = load_system_data()
                result = optimize_upper_layer(data=data, seed=args.seed, quick=args.quick)
                cache_path = _save_result_cache(output_dir, result, data)
                print(f"[Main] 优化结果已缓存: {cache_path}", flush=True)

            report_path, convergence_path, balance_dir, balance_paths = _generate_outputs(
                result, data, output_dir
            )

            cap = result.best_capacity
            print("最优容量配置", flush=True)
            print(f"  电储能: {cap.cap_es:.2f}", flush=True)
            print(f"  光伏:   {cap.cap_pv:.2f}", flush=True)
            print(f"  风电:   {cap.cap_wind:.2f}", flush=True)
            print(f"  CHP:    {cap.cap_gt:.2f}", flush=True)
            print(f"  地源热泵: {cap.cap_diyuan:.2f}", flush=True)
            print(f"  燃气锅炉: {cap.cap_gb:.2f}", flush=True)
            print(f"  储热:   {cap.cap_hs:.2f}", flush=True)
            print(f"  吸收式制冷: {cap.cap_ac:.2f}", flush=True)
            print(f"  电制冷: {cap.cap_p2c:.2f}", flush=True)
            print(f"最优目标值: {result.best_objective:.4f}", flush=True)
            print(f"惩罚项: {result.best_penalty:.4f}", flush=True)
            print(f"日投资折算: {result.best_investment_daily:.4f}", flush=True)
            print(f"运行成本: {result.best_operating_cost:.4f}", flush=True)
            print(f"结果报告: {report_path}", flush=True)
            print(f"收敛曲线: {convergence_path}", flush=True)
            print(f"平衡图数量: {len(balance_paths)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
