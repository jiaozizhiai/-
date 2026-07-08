# 综合能源系统容量配置与运行调度双层优化

一个将 MATLAB 原型迁移到 Python 的综合能源系统优化项目。项目采用 **GA-PSO + MILP** 的双层结构：上层搜索设备容量配置，下层基于 Pyomo/HiGHS 求解典型日运行调度，并输出收敛曲线、能量平衡图和结果报告。

这个仓库的重点不只是“把 MATLAB 代码翻译成 Python”，而是把原型模型整理成更容易复现、验证和继续扩展的工程版本，为后续接入光伏/风能日前预测模型打基础。

## 项目亮点

- **双层优化建模**：上层 GA-PSO 搜索 9 维设备容量，下层 MILP 求解 4 个典型日、24 小时运行调度。
- **工程化迁移**：完成 MATLAB `.mat` 数据到 NumPy `.npz` 的转换、参数对齐、路径管理、日志输出和结果缓存。
- **结果可复现**：固定随机种子 `seed=42`，完整模式约 4 分钟完成 600 次容量评估。
- **可视化完整**：提供系统架构图、GA-PSO 与普通 PSO 收敛对比、12 张电/热/冷平衡图。
- **验证体系**：包含数据迁移检查、参数公式检查和单元测试，便于后续修改时回归验证。

## 结果速览

完整模式配置为 `20` 个粒子、`30` 代迭代，共 `600` 次上层评估。每次评估都会调用下层 MILP，计算 4 个典型日的运行成本。

| 指标 | 结果 |
|------|------|
| 综合目标值 | **77,481.20 元/典型日** |
| 日投资折算 | 560.84 元/典型日 |
| 运行成本 | 76,920.35 元/典型日 |
| 碳排放 | 22,640.16 kg CO2 |
| 边界惩罚 | 0.00 |
| 完整运行耗时 | 约 4 分钟 |

最优容量配置如下：

| 设备 | 最优容量 | 搜索范围 | 结果特征 |
|------|----------|----------|----------|
| 电储能 | 800.00 kWh | 400 - 800 | 触达上限 |
| 光伏 | 719.38 kW | 600 - 900 | 中等偏高 |
| 风电 | 400.00 kW | 400 - 600 | 触达下限 |
| CHP | 1,200.00 kW | 800 - 1,200 | 触达上限 |
| 地源热泵 | 300.00 kW | 300 - 500 | 触达下限 |
| 燃气锅炉 | 151.60 kW | 150 - 200 | 接近下限 |
| 储热 | 600.00 kWh | 400 - 600 | 触达上限 |
| 吸收式制冷 | 479.16 kW | 400 - 600 | 中等 |
| 电制冷 | 138.21 kW | 100 - 150 | 中等偏高 |

多个设备容量落在边界附近，说明当前参数下容量配置对设备约束较敏感；这也是面试中可以展开解释的一点：模型不是简单取中值，而是在投资折算、运行成本和设备约束之间做权衡。

## 可视化结果

系统架构示意图：

![综合能源系统架构](results/项目架构图.png)

GA-PSO 与普通 PSO 的收敛曲线对比：

![GA-PSO 与普通 PSO 收敛曲线](results/convergence.png)

部分典型日能量平衡结果：

![典型日1电平衡](results/balance/day1_electric.png)

![典型日2热平衡](results/balance/day2_heat.png)

![典型日4冷平衡](results/balance/day4_cooling.png)

完整平衡图位于 [`results/balance/`](results/balance/)。

## 模型方法

### 上层：容量配置优化

上层决策变量为 9 类设备容量：

```text
电储能、光伏、风电、CHP、地源热泵、燃气锅炉、储热、吸收式制冷、电制冷
```

目标函数由三部分组成：

```text
综合目标 = 日投资折算 + 4 个典型日运行成本 + 容量边界惩罚
```

GA-PSO 在标准粒子群更新的基础上加入变异和交叉扰动，用于提升全局搜索能力。由于每次容量评估都需要调用下层 MILP，单次评估代价较高，因此上层算法更强调在有限迭代次数内得到稳定可行解。

### 下层：运行调度优化

给定容量配置后，下层对每个典型日求解 24 小时运行调度。模型主要包括：

- 电、热、冷、气能量平衡约束
- 设备出力上下限约束
- 电储能和储热的 SOC 约束
- 购售电互斥、充放电互斥约束
- CHP、燃气锅炉、地源热泵、制冷设备的耦合关系

下层模型使用 `Pyomo` 建模，默认调用 `HiGHS` 求解 MILP。

## 项目结构

```text
python版本-github/
├── data/                  # 转换后的 .npz 数据与数据转换脚本
├── results/               # 结果报告、收敛曲线、平衡图、架构图
├── scripts/               # 数据与参数验证脚本
├── src/                   # 核心模型代码
│   ├── config.py          # 算法参数、容量边界、设备运行常量
│   ├── data_loader.py     # 数据加载与 MATLAB 维度对齐
│   ├── down_layer.py      # 下层 MILP 调度模型
│   ├── ga_pso.py          # GA-PSO 更新逻辑
│   ├── parameters.py      # 技术经济参数与投资折算
│   ├── plotting.py        # 结果报告与图表输出
│   └── up_layer.py        # 上层容量优化流程
├── tests/                 # 单元测试
├── main.py                # 命令行入口
├── requirements.txt
└── README.md
```

## 环境依赖

推荐使用 Python 3.11：

```bash
pip install -r requirements.txt
```

主要依赖：

```text
NumPy / SciPy / Pandas
Pyomo + HiGHS
Matplotlib
PyTest
```

如果使用 conda，可以先创建并激活环境：

```bash
conda create -n power-opt python=3.11
conda activate power-opt
pip install -r requirements.txt
```

## 运行方式

完整优化：

```bash
python main.py
```

快速调试模式：

```bash
python main.py --quick
```

仅根据缓存结果重新生成报告和图表：

```bash
python main.py --plot-only
```

指定随机种子：

```bash
python main.py --seed 42
```

## 验证方式

数据迁移检查：

```bash
python scripts/verify_step1.py
```

参数与公式检查：

```bash
python scripts/verify_step2.py
```

单元测试：

```bash
pytest tests/
```

## 输出文件

| 文件 | 说明 |
|------|------|
| `results/result_report.txt` | 最优方案文本摘要 |
| `results/convergence.png` | GA-PSO 与普通 PSO 收敛曲线 |
| `results/balance/*.png` | 12 张电/热/冷平衡图 |
| `results/项目架构图.png` | 综合能源系统架构示意图 |
| `results/run.log` | 完整运行日志，本地生成 |
| `results/last_result.pkl` | 优化结果缓存，供 `--plot-only` 使用 |

`run.log` 和 `last_result.pkl` 属于运行产物，已在 `.gitignore` 中排除；用于 README 展示的 PNG 图片保留在仓库中。

## 迁移与验证说明

本项目以 MATLAB 原型为参考，重点完成了以下迁移工作：

- 将 7 个 MATLAB `.mat` 数据文件转换为 `.npz`
- 对齐负荷、风光出力、电价和气价的维度处理方式
- 对齐经济参数、CRF 资本回收系数和投资折算公式
- 使用 Pyomo/HiGHS 替代 MATLAB 优化建模与求解流程
- 补充日志、结果缓存、绘图和测试脚本

当前仓库更适合作为后续研究和工程扩展的基础版本。下一步接入光伏/风电日前预测结果，将预测输出直接作为调度模型输入，形成“预测 + 优化”的一体化流程。



