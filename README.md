# 基于 CatBoost 的高炉出铁量与时长预测

根据高炉工况表格预测单次出铁的铁量和时长。项目比较独立回归、双目标共享回归和平均流率辅助监督，并分别评估分目标选源、特征剪枝和超参数调整。

初次阅读可从炉料下降、煤气上升和炉前出铁三个过程入手，再对照每个字段的中文含义、单位与建模用途。[高炉炼铁原理与数据字段](docs/高炉炼铁原理与数据字段.md)

在相同的 551 条留出记录上，用调参后的流率辅助模型预测铁量，用 8 列独立模型预测时长，两项目标平均 WMAPE 从独立全列基线的 **4.430466%** 降至 **4.344108%**。[实验汇总与展示方案](docs/CatBoost实验汇报方案.md)

## 环境与数据

使用 Python 3.13.9，模型训练在 CPU 上运行。在仓库根目录执行：

```powershell
conda env create -f environment.yml
conda activate sheffield-course
python -m unittest discover -s tests
```

三个训练入口默认读取仓库根目录下的 `data/`。两张 CSV 由使用者在本地提供，克隆代码后可将文件放入该目录，也可用 `--data-dir` 指定已有数据的位置。

| 文件 | 内容 |
| --- | --- |
| `train_features.csv` | `sample_id` 和 21 个工况数值特征 |
| `train_samples.csv` | `sample_id`、铁口编号 `spout_no`、铁量 `tap_iron`、时长 `tap_time_len` |

程序通过唯一的 `sample_id` 对齐两张表。标签必须为正且有限。铁口编号用于划分及分组评价。完整字段列表和验证规则见 [数据与实验设计](docs/项目与实验设计.md)。

## 运行实验

```powershell
python train_stage1.py
python evaluate_column_pruning.py
python evaluate_catboost_tuning.py --pruning-dir artifacts/column_pruning
python summarize_catboost_course.py
```

前三个入口均支持 `--smoke` 短流程检查。正式运行按上面的顺序执行。若第一步指定了自定义输出目录，在剪枝和调参命令中使用 `--stage1-dir` 指向它。调参时提供剪枝目录，四个铁量方案会使用相同的 8 列时长预测来计算平均 WMAPE。

| 环节 | 默认输出 | 主要文件 |
| --- | --- | --- |
| 四组目标对照 | `artifacts/stage1/` | `split_manifest.csv`、`oof.csv`、`selection.json`、`stage1_report.md` |
| 特征剪枝 | `artifacts/column_pruning/` | 选列记录、留出预测、模型和指标 |
| 铁量调参 | `artifacts/catboost_tuning/` | 网格搜索与换折结果、模型、`tuning_report.md` |
| 结果汇总 | `artifacts/catboost_course_summary/` | `course_comparison.csv`、`course_comparison.md` |

各入口可用 `--output-dir` 指定新目录。汇总脚本从保存的预测重算同一批留出记录的指标，可用 `--pruning-dir` 和 `--tuning-dir` 指定已有产物。调参中断后可在原命令添加 `--resume`，使用与记录一致的代码、配置和数据及原目录中的检查点。

## 实验记录

- [第一阶段开发集对照](docs/第一阶段结果.md)
- [分目标留出结果](docs/分目标留出结果.md)
- [列剪枝补充实验](docs/列剪枝补充实验.md)
- [调参与目标设计对照计划](docs/CatBoost调参与目标设计对照计划.md)
- [调参结果](docs/CatBoost调参与目标设计对照结果.md)
