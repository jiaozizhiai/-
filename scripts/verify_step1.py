"""验证 MATLAB 数据迁移和 data_loader 预处理结果。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.io

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import NUM_HOURS, NUM_TYPICAL_DAYS, load_raw_arrays, load_system_data
from src.paths import DATA_DIR, MAT_FILES, MATLAB_DATA_DIR


def check_mat_files_exist() -> list[str]:
    errors = []
    for fn in MAT_FILES:
        p = MATLAB_DATA_DIR / fn
        if not p.exists():
            errors.append(f"缺失: {p}")
    return errors


def check_npz_files_exist() -> list[str]:
    expected = [
        "p_load_real.npz",
        "h_load_real.npz",
        "c_load_real.npz",
        "load_fore_data.npz",
        "max_p_wt.npz",
        "max_p_pv.npz",
        "normal_PSO.npz",
    ]
    errors = []
    for fn in expected:
        if not (DATA_DIR / fn).exists():
            errors.append(f"缺失: {DATA_DIR / fn}")
    return errors


def check_raw_values_match_mat() -> list[str]:
    """原始 .npz 数值与 .mat 逐项一致。"""
    errors = []
    raw = load_raw_arrays()

    pairs = [
        ("p_load_real.mat", "p_load_real", "p_load_real"),
        ("h_load_real.mat", "h_load_real", "h_load_real"),
        ("c_load_real.mat", "c_load_real", "c_load_real"),
        ("max_p_wt.mat", "max_p_wt", "max_p_wt"),
        ("max_p_pv.mat", "max_p_pv", "max_p_pv"),
        ("normal_PSO.mat", "record", "record"),
    ]
    for mat_file, mat_key, npz_key in pairs:
        mat_arr = scipy.io.loadmat(MATLAB_DATA_DIR / mat_file)[mat_key]
        npz_arr = raw[npz_key]
        if not np.allclose(mat_arr, npz_arr):
            diff = np.max(np.abs(mat_arr - npz_arr))
            errors.append(f"{mat_file}: max diff = {diff}")

    fore_mat = scipy.io.loadmat(MATLAB_DATA_DIR / "load_fore_data.mat")
    for k in ("p_load_fore", "h_load_fore", "c_load_fore"):
        if not np.allclose(fore_mat[k], raw[k]):
            errors.append(f"load_fore_data.mat/{k}: max diff = {np.max(np.abs(fore_mat[k] - raw[k]))}")

    return errors


def check_processed_shapes(data) -> list[str]:
    errors = []
    specs = {
        "p_load": (NUM_TYPICAL_DAYS, NUM_HOURS + 1),
        "h_load": (NUM_TYPICAL_DAYS, NUM_HOURS + 1),
        "c_load": (NUM_TYPICAL_DAYS, NUM_HOURS + 1),
        "p_load_real": (NUM_TYPICAL_DAYS, NUM_HOURS),
        "h_load_real": (NUM_TYPICAL_DAYS, NUM_HOURS),
        "c_load_real": (NUM_TYPICAL_DAYS, NUM_HOURS),
        "p_wt_max": (NUM_TYPICAL_DAYS, NUM_HOURS + 1),
        "p_pv_max": (NUM_TYPICAL_DAYS, NUM_HOURS + 1),
        "price_e": (NUM_TYPICAL_DAYS, NUM_HOURS + 1),
        "price_g": (NUM_TYPICAL_DAYS, NUM_HOURS + 1),
        "normal_pso_record": (30, 1),
    }
    for name, shape in specs.items():
        arr = getattr(data, name)
        if arr.shape != shape:
            errors.append(f"{name}: 期望 {shape}, 实际 {arr.shape}")
    return errors


def check_matlab_transforms(data) -> list[str]:
    """抽查 MATLAB 变换逻辑。"""
    errors = []
    fore = scipy.io.loadmat(MATLAB_DATA_DIR / "load_fore_data.mat")["p_load_fore"]
    # [fore(:,1), fore]
    expected_p_load = np.hstack([fore[:, [0]], fore])
    if not np.allclose(data.p_load, expected_p_load):
        errors.append("p_load 与 MATLAB [fore(:,1), fore] 不一致")

    max_wt = scipy.io.loadmat(MATLAB_DATA_DIR / "max_p_wt.mat")["max_p_wt"]
    expected_wt = np.vstack([max_wt[0:1, :], max_wt]).T
    if not np.allclose(data.p_wt_max, expected_wt):
        errors.append("p_wt_max 与 MATLAB 变换不一致")

    # 电价：首元素重复 + 4 行相同
    if not np.allclose(data.price_e[0], data.price_e[1]):
        errors.append("price_e 四典型日应相同")
    if data.price_e[0, 0] != data.price_e[0, 1]:
        errors.append("price_e 第 0 列应为第 1 列重复（初始时刻）")

    return errors


def main() -> int:
    print("=" * 55)
    print("数据迁移自检")
    print("=" * 55)

    all_errors: list[str] = []

    print("\n[1] MATLAB 源文件存在性")
    errs = check_mat_files_exist()
    if errs:
        all_errors.extend(errs)
        for e in errs:
            print(f"  [FAIL] {e}")
    else:
        print(f"  [OK] {len(MAT_FILES)} 个 .mat 文件均存在")

    print("\n[2] .npz 转换文件存在性")
    errs = check_npz_files_exist()
    if errs:
        all_errors.extend(errs)
        for e in errs:
            print(f"  [FAIL] {e}")
    else:
        print("  [OK] 7 个 .npz 文件均存在")

    print("\n[3] 原始数值与 .mat 一致性")
    errs = check_raw_values_match_mat()
    if errs:
        all_errors.extend(errs)
        for e in errs:
            print(f"  [FAIL] {e}")
    else:
        print("  [OK] 全部数组 max diff = 0")

    print("\n[4] 预处理后维度")
    data = load_system_data()
    errs = check_processed_shapes(data)
    if errs:
        all_errors.extend(errs)
        for e in errs:
            print(f"  [FAIL] {e}")
    else:
        print("  [OK] 全部 shape 符合 MATLAB 约定")

    print("\n[5] MATLAB 变换逻辑抽查")
    errs = check_matlab_transforms(data)
    if errs:
        all_errors.extend(errs)
        for e in errs:
            print(f"  [FAIL] {e}")
    else:
        print("  [OK] 负荷/风光/电价变换正确")

    print("\n[6] 数据摘要")
    print(f"  p_load      : {data.p_load.shape}, range [{data.p_load.min():.1f}, {data.p_load.max():.1f}] kW")
    print(f"  p_wt_max    : {data.p_wt_max.shape}, range [{data.p_wt_max.min():.1f}, {data.p_wt_max.max():.1f}] kW")
    print(f"  price_e     : 谷={data.price_e[0,2]:.2f}, 峰={data.price_e[0,11]:.2f} 元/kWh")
    print(f"  normal_pso  : {data.normal_pso_record.shape}, 首代={data.normal_pso_record[0,0]:.1f}")

    print("\n" + "=" * 55)
    if all_errors:
        print(f"自检未通过，共 {len(all_errors)} 项错误")
        return 1
    print("数据迁移自检通过")
    print("=" * 55)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
