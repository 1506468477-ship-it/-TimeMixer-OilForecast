# TimeMixer 原油期货价格预测

[![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7.1-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

用 [TimeMixer](https://openreview.net/forum?id=7oLshfEIC2)（Wang et al., ICLR 2024；[官方实现](https://github.com/kwuking/TimeMixer)）的可分解多尺度混合结构，对原油期货**下一交易日收盘价**做日频预测，并与 5 日滚动均线基线放在同一套指标下比较。

本仓库是一份可阅读、可复现实验入口的研究原型：模型、数据切分、损失、指标和出图都写在代码里。仓库中**没有**已保存的训练日志、指标表或结果图，因此这里不报告具体的 MSE、R² 或提升幅度。这些数只会在你本地跑完 `timemixer.py` 之后写到 `results_nbd/`。

## 目录

- [项目在做什么](#项目在做什么)
- [目录结构](#目录结构)
- [数据](#数据)
- [方法与默认配置](#方法与默认配置)
- [评估指标](#评估指标)
- [环境与运行](#环境与运行)
- [运行后的图表和文件](#运行后的图表和文件)
- [实现口径](#实现口径)
- [许可证](#许可证)

## 项目在做什么

原油实验的入口是仓库根目录的 `timemixer.py`。它会：

1. 读取 `mydata/dataset2.csv`，检查目标列 `原油期货收盘价`，并按列名计算输入维度。
2. 以 `seq_len=30`、`label_len=15`、`pred_len=1` 构造滑动窗口，用 `TimeMixer` 做多变量短期预测。
3. 在测试段上把预测还原到价格量纲，计算 16 项回归指标，并与 **5 日滚动均线**（向前平移 1 天）比较。
4. 把配置、指标、逐日预测和三张图写到 `results_nbd/TimeMixer-<时间戳>-mse_<片段>/`。

`timemixer/` 目录保留了 TimeMixer 的模型、数据接口和公开基准脚本。原油任务不走那些 shell 脚本。

## 目录结构

```text
.
├── LICENSE                         # Apache License 2.0
├── README.md
├── requirements.txt                # 随仓库附带的依赖版本
├── metrics.py                      # 独立的 MAE/MSE/RMSE/MAPE/MSPE，入口未调用
├── timemixer.py                    # 原油期货实验入口与评估、出图
├── mydata/
│   └── dataset2.csv                # 日频样本，2018-04-10 至 2025-09-30
└── timemixer/
    ├── models/TimeMixer.py         # Past Decomposable Mixing 模型
    ├── layers/                     # 序列分解、嵌入、Normalize
    ├── data_provider/              # ETT / Custom / M4 等数据集
    ├── exp/                        # 长短期预测、填补、分类、异常检测实验类
    ├── utils/                      # 损失、指标、早停、时间特征
    └── scripts/                    # 上游公开数据集的启动脚本（见下文）
```

## 数据

`mydata/dataset2.csv` 共 **1818** 行、**35** 列，无空单元格。日期从 **2018-04-10** 到 **2025-09-30**。目标列 `原油期货收盘价` 的样本范围是 **206.6–806.6**，均值约 **499.43**。这是原始价格的描述统计，不是模型误差。

第一列必须命名为 `date`。读取时使用 `utf-8-sig`，Excel 导出的 BOM 不会把列名变成 `\ufeffdate`。

除日期外的列一并作为多变量序列（`features='M'`）。按列名可以分成几组，含义以表头为准，仓库里没有另附字段字典：

| 分组 | 列 |
| :--- | :--- |
| 商品、股指与波动 | `CRB指数`，`VIX恐慌指数`，`上证指数`，`标普高盛商品指数GSCI`，`波罗的海干散货运价指数`，`标普500`，`OVX原油ETF波动率指数`，`南华综合指数` |
| 经济政策不确定性 | `英国EPU`，`中国EPU`，`俄罗斯EPU`，`加拿大EPU`，`日本EPU`，`美国EPU`，`全球EPU` |
| 原油市场 | `原油期货交易量`，`原油期货持仓量`，`open`，`high`，`low`，`settle_price`，`原油期货收盘价` |
| 其余技术与活动指标 | `关注指数`，`中国沿海散货运价指数`，`中国原油进口金额`，`Bias`，`CDP`，`DMA`，`AR`，`BR`，`pctChg`，`night`，`RV_V`，`RV` |

`Dataset_Custom` 按行数切分，不打乱时间顺序：

```text
num_train = int(len(df_raw) * 0.7)
num_test  = int(len(df_raw) * 0.2)
num_vali  = len(df_raw) - num_train - num_test
```

对当前这个文件，三段行数是 **1272 / 183 / 363**（训练 / 验证 / 测试）。验证集和测试集的窗口起点会再向前重叠 `seq_len` 行，以便每个样本仍有 30 天历史。每个样本的输入长度是 30，解码器可见的标签长度是 15，预测长度是 1。

输入侧默认 `scale=True`：`StandardScaler` 只在训练行上拟合，再变换全表。

## 方法与默认配置

模型类是 `timemixer/models/TimeMixer.py` 里的 `Model`。原油配置实际走到的结构是：

- **序列分解**：`decomp_method='moving_avg'`，`moving_avg=15`。`series_decomp` 用长度为 15 的平均池化得到趋势，残差作为季节项。窗口为偶数时，入口会把它改成 13。
- **Past Decomposable Mixing**：堆叠 `e_layers=48` 个 PDM 块（`d_model=96`，`d_ff=64`，`dropout=0.1`，激活函数 GELU）。`channel_independence=1` 时，季节项和趋势项不再各自经过交叉前馈；块内仍做分解，再把分解结果与一条 `d_model → d_ff → d_model` 的前馈残差相加。
- **通道独立**：`channel_independence=1`。各变量在嵌入前被拆成独立通道，嵌入维度为 1，投影层输出维度为 1。
- **多尺度下采样**：代码里有 bottom-up 季节混合和 top-down 趋势混合，以及 `avg` / `max` / `conv` 下采样。原油默认 `down_sampling_layers=0`、`down_sampling_window=1`，前向只有**一个**时间尺度，多尺度混合分支会直接返回该尺度。
- **归一化层**：`use_norm=0` 时 `Normalize` 的 `non_norm=True`，前向原样返回，不在模型内部做 RevIN。
- **时间特征**：`embed='timeF'`、`freq='b'`。数据加载器使用 `time_features`，工作日频率对应星期、月内日期和年内日期。`use_future_temporal_feature=0`，预测头不叠加未来时间标记。

训练发生在 `Exp_Short_Term_Forecast.train`，验证和测试在开跑前被 `patch_all_methods` 换成面向自定义日频数据的实现（上游短预测实验类原本按 M4 的 `timeseries` 接口写验证）。

| 项目 | 代码中的取值 |
| :--- | :--- |
| 任务 | `task_name='short_term_forecast'`，`model='TimeMixer'`，`data='custom'` |
| 目标列 | `原油期货收盘价` |
| 特征模式 | `features='M'`（除 `date` 外的全部数值列） |
| 窗口 | `seq_len=30`，`label_len=15`，`pred_len=1` |
| 优化 | Adam，`learning_rate=0.01`，`loss='MSE'`（`nn.MSELoss`） |
| 学习率日程 | `lradj='TST'`，`OneCycleLR`，`pct_start=0.25`，`max_lr` 即上面的学习率 |
| 训练长度 | `train_epochs=10`，`batch_size=32`，`patience=15`，`itr=1` |
| 设备 | `use_gpu=True`，`use_multi_gpu=True`，`devices='0'` |
| 随机种子 | `20050824`（`random`、NumPy、PyTorch；未另设 cuDNN 确定性开关） |

`patience=15` 大于 `train_epochs=10`，早停计数在默认设置下不会在第 10 个 epoch 之前触发。最优验证损失对应的权重仍会写到 `./checkpoints/<setting>/checkpoint.pth`。

`Args` 里的 `n_heads=128`、`d_layers=16`、`top_k`、`num_kernels`、`p_hidden_dims` 会进入实验名或保留为配置字段。当前 `TimeMixer.Model` 的构造函数不读取 `n_heads` 和 `d_layers`。`top_k` 只在 `decomp_method='dft_decomp'` 时使用，原油配置用的是滑动平均分解。

`timemixer/scripts/` 下的 shell 脚本调用的是 `python -u run.py`，超参与上表不同（例如 ETT 脚本使用 `e_layers=2`、`down_sampling_layers=3`）。本仓库**没有** `run.py`，也没有 ETT、Weather、Traffic、ECL、Solar、M4、PEMS 数据，这些脚本不能直接作为原油实验的启动方式。

## 评估指标

测试流程在价格量纲上调用 `metric_all(preds, trues)`。预测和真实值都会先被拉成一维，并丢掉任一侧为 NaN 的点。MAPE、MSPE 在真实值出现 0 时记为 NaN；当前收盘价列没有 0。

| 指标 | 定义（与 `metric_all` 一致） |
| :--- | :--- |
| MAE / MSE / RMSE | 绝对误差、平方误差，以及 MSE 的平方根 |
| R² | `sklearn.metrics.r2_score(真实值, 预测值)` |
| MAPE / MSPE | 相对误差及其平方的均值，再乘 100，单位是百分比 |
| MBE | 预测减真实值的均值 |
| RAE / RSE | 绝对误差和、平方误差和，分别除以真实值相对其均值的离差 |
| MSLE / RMSLE | 对两侧取绝对值后加 `1e-8`，再算对数平方误差及其平方根 |
| NRMSE | RMSE 除以真实值的极差 |
| RRMSE | RMSE 除以真实值均值 |
| HuberLoss | `huber_delta=1.0` 的 Huber 损失 |
| LogCoshLoss | `log(cosh(预测-真实))` 的均值 |
| QuantileLoss | 分位数损失，默认 `quantile=0.5` |

5 日均线基线在测试段的真实价格上计算：`rolling(window=5, min_periods=1).mean()`，再整体向前平移 1 天，用过去窗口的均值作为下一天的预测。序列第一天用平移前的第一个均值填充。样本短于 5 天时退化为全程均值；当前测试段远长于 5 天。

同一套 `metric_all` 会分别对 TimeMixer 和这条均线各算一遍，并在 `daily_metrics.txt` 里写入 MSE 相对降幅 `(MSE_ma5 - MSE_model) / MSE_ma5 * 100`。仓库里没有现成的降幅数字。

根目录 `metrics.py` 和 `timemixer/utils/metrics.py` 是另外两套更短的指标函数。原油入口的测试报告用的是 `timemixer.py` 里的 `metric_all`。`utils/metrics.py` 的 MAPE 不乘 100，且会把大于 5 的比例截成 0，不要和上表混用。

## 环境与运行

依赖版本写在 `requirements.txt`，与 TimeMixer 代码栈一致，包括 `torch==1.7.1`、`pandas==1.1.5`、`numpy==1.22.4`、`matplotlib==3.4.3`、`scikit_learn==1.2.1`、`sktime==0.4.1`。这些 pin 对应 **Python 3.8** 一代的二进制包。入口会导入 PyTorch、pandas、NumPy、Matplotlib、scikit-learn，并且 `data_loader.py` 在导入时会加载 `sktime`，所以需要安装完整的 `requirements.txt`。本仓库没有 lockfile，也没有在这次整理中重新训练。

在仓库根目录执行：

```bash
git clone https://github.com/1506468477-ship-it/-TimeMixer-OilForecast.git
cd ./-TimeMixer-OilForecast

python3.8 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 无图形界面时避免 plt.show() 停住
export MPLBACKEND=Agg

python timemixer.py
```

目录名以 `-` 开头，`cd` 时请写成 `cd ./-TimeMixer-OilForecast` 或 `cd -- -TimeMixer-OilForecast`。

脚本**不解析命令行参数**。`python timemixer.py --train` 不会切换模式。训练与否看 `Args.is_training`：

- `1`（默认）：训练，然后测试。
- `0`：不训练，按 setting 名称从 `./checkpoints/<setting>/checkpoint.pth` 加载权重后测试。

默认 `use_gpu=True`。没有 CUDA 时，把 `Args` 里的 `use_gpu` 和 `use_multi_gpu` 都改为 `False`，设备会落到 CPU。图中的中文标签依赖 `SimHei` 或 `Microsoft YaHei`，否则 Matplotlib 会回退到 `DejaVu Sans`，中文可能显示为方框。

数据文件和目标列名都在 `Args` 中：`root_path='./mydata'`，`data_path='dataset2.csv'`，`target='原油期货收盘价'`。换数据时保持首列名为 `date`，并让目标列名与 `target` 一致。

## 运行后的图表和文件

下面三张图由测试流程在运行结束时写出，dpi 为 300。它们**尚未**放进仓库，所以 README 不嵌入图片。

| 文件 | 内容 |
| :--- | :--- |
| `daily_predictions.png` | 真实收盘价与 TimeMixer 预测的时序曲线、误差填充带，标题和图内文本含 R²、MSE、MAE、RMSE |
| `prediction_comparison_simple.png` | 四联图：时序对比、真实值对预测值散点（含对角线）、残差、误差直方图 |
| `5day_ma_comparison.png` | 四联图：真实值 / TimeMixer / 5 日均线、最近最多 60 天放大、两条残差、两个误差分布 |

同一目录还会写出：

| 文件 | 内容 |
| :--- | :--- |
| `model_config.csv` | 模型名、目标列、窗口、输入输出维度、特征列、epoch、batch size |
| `timemixer_metrics.csv` / `ma5_metrics.csv` | 上表 16 项指标各一行 |
| `predictions_vs_true.csv` | 日期、真实值、两条预测、两条误差 |
| `original_data_statistics.csv` | 目标列在原始表中的位置、最小、最大、均值、标准差 |
| `experiment_report.txt` | 实验设置、两侧指标、测试样本数和取值范围 |
| `test_results/<setting>/daily_metrics.txt` | TimeMixer 与 5 日均线的 MSE、MAE、R²，以及 MSE 相对降幅 |
| `test_results/<setting>/daily_pred.npy` | 反标准化之前的模型输出 |
| `test_results/<setting>/daily_true.npy` | 反标准化之前的真实值 |

结果目录名形如 `TimeMixer-20260101_120000-mse_00012345`。其中 `mse_` 后面的 8 位数字，是把 MSE 格式化成 8 位小数、去掉小数点后截取前 8 个字符。

## 实现口径

这些行为和默认配置写在代码里，阅读结果或写进简历、论文前需要一起看。

**输入维度。** `features='M'` 时，`Dataset_Custom` 使用除 `date` 以外的全部列，本数据是 **34** 个数值通道，并把目标列移到最后。入口另把 `enc_in` / `dec_in` 设成去掉日期和目标列之后的列数，本数据是 **33**。日志里打印的 `enc_in` 与 batch 的通道数不是同一个数。`use_norm=0` 且通道独立时，归一化层会直接返回输入，嵌入按单通道进行。

**目标列的取出。** 评估时用原始表里目标列的下标去切模型输出。本数据中该下标是 34，输出宽度是 34（下标 0–33），对不上时代码退回最后一列。`Dataset_Custom` 已把目标列放到最后一列，因此退回之后取到的仍是 `原油期货收盘价`。

**两套缩放。** 模型输入用训练集 `StandardScaler`。测试出图和 `metric_all` 则始终调用 `manual_inverse_scale_global`：用目标列**全样本**均值和标准差做 `x * std + mean`。`Args.inverse` 不控制这条路径。全样本标准差包含测试期价格，和训练集 scaler 的逆变换不是同一个变换。

**指标参数顺序。** `metric_all` 的签名是 `(preds, trues)`。入口按这个顺序传入 TimeMixer 预测和 5 日均线预测。图里的 R² 另外用 `r2_score(真实值, 预测值)` 计算；两边不一致时测试日志会打印警告。

**补丁覆盖的范围。** `patch_all_methods` 替换的是验证、测试、模型构建打印和归一化层宽度。它不改 PDM 块内部的前向公式。空 batch 会被跳过，单个 batch 出错时验证循环会打印异常并继续。

## 许可证

仓库根目录的 `LICENSE` 是 **Apache License 2.0**。附录中的版权人占位符仍是 `[yyyy] [name of copyright owner]`，尚未填具体姓名。

`timemixer/utils/losses.py` 顶部另有一段 Element AI / N-BEATS 的说明，对应文件中的 MAPE、sMAPE、MASE 损失，许可是 **CC BY-NC 4.0**。原油默认损失是 `nn.MSELoss`，不调用这三个类。若把 `Args.loss` 改成 `MAPE`、`MASE` 或 `SMAPE`，需要同时遵守该文件里的非商业许可说明。
