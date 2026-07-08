"""将 MATLAB 数据文件转换为 Python 使用的 .npz 格式。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.io

# 支持从项目根目录直接运行脚本
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import DATA_DIR, MAT_FILES, get_matlab_data_dir  # noqa: E402


def _load_mat_var(path: Path, var_name: str | None = None) -> np.ndarray:
    """加载 .mat 中的数组变量（跳过元数据键）。"""
    data = scipy.io.loadmat(path)
    keys = [k for k in data if not k.startswith("__")]
    if var_name is not None:
        if var_name not in data:
            raise KeyError(f"{path.name} 中未找到变量 {var_name!r}，现有: {keys}")
        return np.asarray(data[var_name], dtype=np.float64)
    if len(keys) != 1:
        raise ValueError(f"{path.name} 含多个变量 {keys}，请指定 var_name")
    return np.asarray(data[keys[0]], dtype=np.float64)


def convert_all() -> dict[str, Path]:
    """转换全部 7 个 .mat 文件，返回输出路径映射。"""
    matlab_data_dir = get_matlab_data_dir()
    if not matlab_data_dir.is_dir():
        candidates = "\n".join(f"- {p}" for p in (getattr(__import__('src.paths', fromlist=['MATLAB_DATA_DIR_CANDIDATES']), 'MATLAB_DATA_DIR_CANDIDATES')))
        raise FileNotFoundError(f"MATLAB 数据目录不存在。候选路径如下:\n{candidates}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    # 1. 实际负荷（各 1 个变量）
    for name, var in [
        ("p_load_real", "p_load_real"),
        ("h_load_real", "h_load_real"),
        ("c_load_real", "c_load_real"),
    ]:
        arr = _load_mat_var(matlab_data_dir / f"{name}.mat", var)
        out = DATA_DIR / f"{name}.npz"
        np.savez(out, **{var: arr})
        outputs[name] = out
        print(f"[OK] {name}.mat -> {out.name}  shape={arr.shape}")

    # 2. 预测负荷（3 个变量在同一文件）
    fore_path = matlab_data_dir / "load_fore_data.mat"
    fore = scipy.io.loadmat(fore_path)
    fore_vars = {k: np.asarray(fore[k], dtype=np.float64) for k in ("p_load_fore", "h_load_fore", "c_load_fore")}
    out = DATA_DIR / "load_fore_data.npz"
    np.savez(out, **fore_vars)
    outputs["load_fore_data"] = out
    for k, v in fore_vars.items():
        print(f"[OK] load_fore_data.mat -> {out.name}  {k} shape={v.shape}")

    # 3. 风光出力上限
    for name in ("max_p_wt", "max_p_pv"):
        arr = _load_mat_var(matlab_data_dir / f"{name}.mat", name)
        out = DATA_DIR / f"{name}.npz"
        np.savez(out, **{name: arr})
        outputs[name] = out
        print(f"[OK] {name}.mat -> {out.name}  shape={arr.shape}")

    # 4. 标准 PSO 收敛记录
    record = _load_mat_var(matlab_data_dir / "normal_PSO.mat", "record")
    out = DATA_DIR / "normal_PSO.npz"
    np.savez(out, record=record)
    outputs["normal_PSO"] = out
    print(f"[OK] normal_PSO.mat -> {out.name}  shape={record.shape}")

    # 5. 写入 manifest 便于校验
    manifest = DATA_DIR / "manifest.txt"
    manifest.write_text(
        "\n".join(
            [
                f"source_dir={matlab_data_dir}",
                f"mat_files={len(MAT_FILES)}",
                *[f"{k}={v}" for k, v in outputs.items()],
            ]
        ),
        encoding="utf-8",
    )
    print(f"\n[完成] 共转换 {len(outputs)} 个数据包 -> {DATA_DIR}")
    return outputs


if __name__ == "__main__":
    convert_all()
