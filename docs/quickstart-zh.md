# 中文说明

[返回英文首页](../README.md) · [实验细节 (English)](experiments.md)

这是我硕士毕业论文（五章版 v2）对应的实验代码。平时跑任务统一用 `reproduce.py`。如果想直接看算法代码：
- 点云缩减和空间细化在 `reduction.py`、`methods.py`、`methods_dev.py`
- 七项簇统计特征（`cell7`）和建缓存在 `cell_features.py`、`make_cache_dev.py`、`make_cache_final.py`
- 网络结构、损失函数和训练评估在 `model.py`、`losses.py`、`train.py`、`train_dev.py`

## 先不下数据集试跑一下

在项目根目录打开 PowerShell（需要 Python 3.11+），下面几行不依赖 SemanticKITTI 数据集，也不用显卡，几秒钟就能测完代码能不能跑通：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe smoke_test.py
.\.venv\Scripts\python.exe reproduce.py plan
```

`smoke_test.py` 会生成 1,024 个合成点并缩减到 128 个代表点，在 CPU 上把 7 种缩减方法、11 维特征标准化、随机初始化的固定图网络和硬/软两种标签传播都跑一遍（只测流程，不代表精度和速度）。`reproduce.py plan` 只打印将要执行的命令，不会动数据。

## 用 SemanticKITTI 跑实验

跑正式缓存和训练需要带标签的 SemanticKITTI `00`–`10` 序列和 CUDA 版 PyTorch（请先在同一个 `.venv` 里装好匹配本机驱动的 CUDA 版 PyTorch）。

通过两个环境变量指定路径：
- `SEMANTICKITTI_ROOT`：指向包含 `00` 到 `10` 的 `sequences` 目录（默认 `data/sequences`），比如底下能直接找到 `00\velodyne\000000.bin` 和 `00\labels\000000.label`。
- `QBL_CACHE_ROOT`：放缓存的目录（默认 `cache`，建议放到剩余空间够大的盘）。

如果只想先跑单个配置（比如 `P4`、2,048 点、种子 0）：

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:SEMANTICKITTI_ROOT = "D:\datasets\SemanticKITTI\sequences"
$env:QBL_CACHE_ROOT = "D:\experiments\qbl-cache"

& $py reproduce.py plan    --method P4 --budget 2048 --seed 0 --main-only
& $py reproduce.py prepare --method P4 --budget 2048 --seed 0 --main-only
& $py reproduce.py train   --method P4 --budget 2048 --seed 0 --main-only
& $py analysis/summarize.py
```

因为 `cell7` 特征是用 `B0` 和 `P3` 的训练帧计算标准化均值和标准差的，所以就算只跑 `P4`，`prepare` 也会顺带把这两个方法对应预算的训练缓存建好。

去掉筛选参数就是完整的 132 组实验（42 组主实验 + 90 组消融）：

```powershell
& $py reproduce.py prepare
& $py reproduce.py train
& $py analysis/summarize.py
& $py analysis/check_retention.py
```

跑全量队列耗时和占盘都比较大，同一时间只开一个队列即可。中断后用原命令重跑会自动校验并跳过已完成的缓存和模型；如果换了数据集或改了缩减超参，记得换新的缓存目录并清空旧的 `results/`。

## 查看结果、测速与画图

| 内容 | 命令或输出位置 |
|---|---|
| 各模型指标和权重 | `results/formal_v2/<运行名>/metrics.json` 和 `model.pth` |
| 从混淆矩阵重算并按种子汇总 mIoU | `python analysis/summarize.py`（加 `--pairs` 可查看 84 对 `cell7` 相比 `xyzr` 的按种子配对提升） |
| 多数标签上限与混合簇比例统计 | `python analysis/check_retention.py`（结果在 `results/retention/`） |
| 在线 `batch = 1` 延迟和显存测试 | 跑完 132 组训练后，在 Windows + CUDA 下依次执行 `python run_benchmark_final.py --check` 和 `python run_benchmark_final.py --run`（结果在 `results/benchmark_final_v1/`） |
| 论文图 4.3、4.4 场景图复现 | 测速完成后依次执行 `python analysis/scene_eval.py` 和 `python analysis/scene_plot.py`（结果在 `results/scenes/`） |
