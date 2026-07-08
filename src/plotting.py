"""结果输出与可视化。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.down_layer import DownLayerResult
from src.up_layer import UpperLayerResult


def _setup_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.dpi"] = 160


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_convergence_plot(
    ga_pso_record: np.ndarray,
    normal_pso_record: np.ndarray,
    output_path: Path,
) -> Path:
    """绘制 GA-PSO 与普通 PSO 收敛曲线。"""

    _setup_matplotlib()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(np.asarray(normal_pso_record).reshape(-1), label="普通PSO", linewidth=2.0)
    ax.plot(np.asarray(ga_pso_record).reshape(-1), label="GA-PSO", linewidth=2.0)
    ax.set_xlabel("迭代次数")
    ax.set_ylabel("适应度")
    ax.set_title("GA-PSO 与普通 PSO 收敛曲线")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _stacked_balance_plot(
    ax: plt.Axes,
    lower_components: list[np.ndarray],
    component_labels: list[str],
    load: np.ndarray,
    title: str,
    ylabel: str,
) -> None:
    x = np.arange(24)
    bottom = np.zeros(24, dtype=float)
    for arr, label in zip(lower_components, component_labels):
        arr = np.asarray(arr, dtype=float).reshape(-1)
        ax.bar(x, arr, bottom=bottom, label=label, width=0.85)
        bottom += arr
    ax.plot(x, np.asarray(load, dtype=float).reshape(-1), marker="s", linewidth=2.0, label="负荷")
    ax.set_xlim(-0.5, 23.5)
    ax.set_title(title)
    ax.set_xlabel("时刻")
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.set_xticklabels(["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "23:00"])
    ax.grid(True, axis="y", alpha=0.2)
    ax.legend(ncol=2, fontsize=8)


def save_balance_plots(
    result: DownLayerResult,
    data,
    output_dir: Path,
) -> list[Path]:
    """保存 4 个典型日的电/热/冷平衡图，共 12 张。"""

    _setup_matplotlib()
    ensure_dir(output_dir)
    saved: list[Path] = []

    for day_idx, day in enumerate(result.day_results, start=1):
        # 电平衡
        fig, ax = plt.subplots(figsize=(9, 5))
        _stacked_balance_plot(
            ax,
            [day.p_wind, day.p_pv, day.p_gt, day.p_dh],
            ["风电", "光伏", "CHP", "储能放电"],
            data.p_load[day_idx - 1, 1:],
            f"典型日{day_idx}电平衡",
            "功率/kW",
        )
        ax.legend(loc="upper right", fontsize=8)
        path = output_dir / f"day{day_idx}_electric.png"
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        saved.append(path)

        # 热平衡
        fig, ax = plt.subplots(figsize=(9, 5))
        _stacked_balance_plot(
            ax,
            [day.h_gt, day.h_diyuan, day.h_gb, day.h_dh],
            ["CHP供热", "地源热泵", "燃气锅炉", "储热放热"],
            data.h_load[day_idx - 1, 1:],
            f"典型日{day_idx}热平衡",
            "功率/kW",
        )
        ax.legend(loc="upper right", fontsize=8)
        path = output_dir / f"day{day_idx}_heat.png"
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        saved.append(path)

        # 冷平衡
        fig, ax = plt.subplots(figsize=(9, 5))
        _stacked_balance_plot(
            ax,
            [day.p_p2c, day.c_ac],
            ["电制冷", "吸收式制冷"],
            data.c_load[day_idx - 1, 1:],
            f"典型日{day_idx}冷平衡",
            "功率/kW",
        )
        ax.legend(loc="upper right", fontsize=8)
        path = output_dir / f"day{day_idx}_cooling.png"
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        saved.append(path)

    return saved


def format_capacity_summary(result: UpperLayerResult) -> str:
    cap = result.best_capacity
    return "\n".join(
        [
            "最优容量配置",
            f"  电储能: {cap.cap_es:.2f}",
            f"  光伏: {cap.cap_pv:.2f}",
            f"  风电: {cap.cap_wind:.2f}",
            f"  CHP: {cap.cap_gt:.2f}",
            f"  地源热泵: {cap.cap_diyuan:.2f}",
            f"  燃气锅炉: {cap.cap_gb:.2f}",
            f"  储热: {cap.cap_hs:.2f}",
            f"  吸收式制冷: {cap.cap_ac:.2f}",
            f"  电制冷: {cap.cap_p2c:.2f}",
            f"最优目标值: {result.best_objective:.4f}",
            f"惩罚项: {result.best_penalty:.4f}",
            f"日投资折算: {result.best_investment_daily:.4f}",
            f"运行成本: {result.best_operating_cost:.4f}",
        ]
    )


def write_text_report(result: UpperLayerResult, output_path: Path) -> Path:
    """写出文本报告。"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(format_capacity_summary(result), encoding="utf-8")
    return output_path
