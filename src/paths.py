"""项目内常用路径。"""

from __future__ import annotations

from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 转换后的数据
DATA_DIR = PROJECT_ROOT / "data"

# MATLAB 源数据目录可能随本地整理而变化，这里按候选路径自动匹配。
MATLAB_DATA_DIR_CANDIDATES = (
    PROJECT_ROOT.parent / "7.基于matlab的综合能源系统\u201c容量配置-运行调度\u201d双层优化模型",
    PROJECT_ROOT.parent / "基于matlab版本（原版本）",
)


def get_matlab_data_dir() -> Path:
    """返回当前实际存在的 MATLAB 源数据目录。"""

    for path in MATLAB_DATA_DIR_CANDIDATES:
        if path.is_dir():
            return path
    return MATLAB_DATA_DIR_CANDIDATES[0]


MATLAB_DATA_DIR = get_matlab_data_dir()

MAT_FILES = (
    "p_load_real.mat",
    "h_load_real.mat",
    "c_load_real.mat",
    "load_fore_data.mat",
    "max_p_wt.mat",
    "max_p_pv.mat",
    "normal_PSO.mat",
)
