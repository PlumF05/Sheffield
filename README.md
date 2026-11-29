# 高炉出铁量与时长预测

机器学习课程项目。第一阶段用 CatBoost 比较独立回归、双目标回归和平均流率辅助监督。第二阶段用 RealMLP 训练开发集上选出的配置，并在同一批留出样本上比较两种模型。[实验设计](docs/课程实验方案.md) 和 [代码实施方案](docs/代码实施方案.md) 说明了两阶段的选择规则与数据划分。

## 运行第一阶段

在本仓库根目录使用 Python 3.13.9。首次安装可执行 `conda env create -f environment.yml`。若已有之前配置的 `sheffield-course` 环境，先激活环境并运行 `python -m pip install -r requirements.txt` 以补齐 CatBoost 1.2.10。

```powershell
conda activate sheffield-course
python -m unittest discover -s tests
python train_stage1.py --data-dir "D:\Sheffield\复赛_train" --smoke
python train_stage1.py --data-dir "D:\Sheffield\复赛_train"
```

输入目录应包含 `train_samples.csv` 和 `train_features.csv`。烟雾测试和正式运行分别写入 `artifacts/stage1_smoke/` 与 `artifacts/stage1/`；重跑时可用 `--output-dir` 指定新的目录。两种运行都经过相同的数据和评价流程，烟雾测试每次仅拟合两棵树。

正式运行从 `stage1_report.md` 阅读结果，`selection.json` 记录第二阶段需要的输出来源。`split_manifest.csv` 标记开发折和最终留出 ID，`oof.csv` 仅含开发集预测。`fold_0/` 至 `fold_2/` 各保存四种模型、目标变换和该折的特征填充值，`manifest.json` 记录输入与代码哈希、软件版本和实验配置。

## 运行第二阶段

第一阶段正式运行完成后，使用 CUDA 环境执行以下命令。短流程使用开发集第 0 折，正式流程使用预留的 551 条记录。若第一阶段指定了自定义目录，用 `--stage1-dir` 指向该目录。

```powershell
python evaluate_final.py --data-dir "D:\Sheffield\复赛_train" --smoke
python evaluate_final.py --data-dir "D:\Sheffield\复赛_train"
```

短流程输出在 `artifacts/stage2_smoke/`，正式输出在 `artifacts/stage2/`。重跑时使用一个新的 `--output-dir`。两个入口都在完成训练、重载检查和评分后发布结果目录。

正式运行的 `final_report.md`、`final_metrics.csv` 和 `final_comparison.png` 给出最终对照。`predictions.csv` 保存逐炉预测，`final_paired_metrics.csv` 汇总逐炉误差增减，`final_by_spout.csv` 汇总两个铁口的指标。正式运行还生成 `final_uncertainty.csv`，报告固定预测的分层配对重采样区间。本地模型、目标标准化参数和填补参数供复核使用。RealMLP 的模型文件包含 Python 序列化对象，加载时使用本项目可信运行生成的文件。

阅读实测结论可查阅 [第一阶段结果](docs/第一阶段结果.md) 和 [第二阶段结果](docs/第二阶段结果.md)。

## 运行列剪枝补充实验

第一阶段完成后，可以用同一开发集比较 CatBoost 的全列及剪枝配置。此入口对初筛通过的配置换折复核，随后才在原留出集评估确认的候选。若第一阶段使用自定义产物目录，将路径传给 `--stage1-dir`。

```powershell
python evaluate_column_pruning.py --data-dir "D:\Sheffield\复赛_train" --smoke
python evaluate_column_pruning.py --data-dir "D:\Sheffield\复赛_train"
```

正式产物保存在 `artifacts/column_pruning/`，包括开发折预测和选列记录、留出指标、重载检查过的模型。实验方法与实际结果见 [列剪枝补充实验](docs/列剪枝补充实验.md)。

## 后续 CatBoost 对照

[CatBoost 调参与目标设计对照计划](docs/CatBoost调参与目标设计对照计划.md) 约定了先调独立铁量模型 A、再评估流率辅助模型 D 的搜索空间和验证顺序。
