# 变更记录 (Changelog)

本文件记录本仓库的所有重要变更。

**维护约定**
- 最新的改动追加到 `[未发布]` 一节的**顶部**；发布/提交后移入对应日期小节。
- 日期格式 `YYYY-MM-DD`。
- 分类标签：`新增` / `变更` / `修复` / `移除` / `整理` / `文档`。
- 涉及实验结果的改动，请注明对应的运行批次时间戳（如 `20260604_121443`），
  以便和 `code/output/*/results/model_stats.csv` 里的记录对应。
- 改动了路径、目录结构或配置的，请写清楚**改动前**和**改动后**，便于回溯。

---

## [未发布]

### 2026-09-16

#### 整理 — 合并 output 目录

**问题**：仓库里同时存在两个 `output/` 目录，容易混淆。

| | 改动前 | 文件数 | 体积 |
|---|---|---:|---:|
| 根目录 | `output/` | 96 | 157 MB |
| code 下 | `code/output/` | 503 | 369 MB |

根目录的那个是 5 月 4–15 日的早期实验，早已被 `code/output/` 取代；
三个主力脚本用的是 `OUTPUTFOLDER = "./output/"`（从 `code/` 启动），
实际写入的一直是 `code/output/`。

**改动后**：统一为 `code/output/`，根目录 `output/` 已移除。

```
code/output/                     525M
├── exp_superdiagnostic/          92M   论文用，23 个运行批次
├── exp_subdiagnostic/           122M   论文用，11 个运行批次
├── exp_rhythm/                   99M   论文用，9 个运行批次
├── ablation/                     59M   E0_full / E1_no_stft / E2_no_attn / E3_no_mask
└── legacy/                      155M   5 月 4–15 日早期实验，仅存档
    ├── exp0/                     85M   （含 fastai_xresnet1d101 预训练权重）
    ├── exp_ncp_superdiagnostic/  34M
    ├── exp_superdiagnostic_test/ 33M
    ├── exp_cfc_ncp/             3.3M
    ├── results/                 120K
    └── logs/                    8.0K
```

**校验**：迁移前后均为 **599 个文件 / 548,724,859 字节**，文件大小指纹 md5 一致，零丢失。
git 将全部 74 个被跟踪文件识别为 `R`（rename），0 个删除+新增，历史完整保留。

**唯一的目录碰撞**：根 `output/exp_superdiagnostic/` 下只有一个
`cfc_ncp_architecture.png`，已并入 `code/output/exp_superdiagnostic/results/plots/`
（该目录原本无同名文件，未覆盖任何内容）。注意它与仓库根目录的同名文件
`cfc_ncp_architecture.png` 是**两张不同的图**（1.5 MB vs 607 KB，md5 不同），均已保留。

#### 变更 — 统一输出路径写法

上述迁移打断了 7 处指向旧的根 `output/` 的引用，全部修正。
`.py` 文件一律改为基于 `__file__` 锚定，**从任何目录启动都解析到同一位置**。

| 文件 | 改动前 | 改动后 |
|---|---|---|
| `code/experiments/run_ncp_experiment.py` | `'../../output/'` | `__file__` 锚定 → `code/output/` |
| `code/experiments/test.py` | `'../../output/'` | 同上 |
| `code/test_baseline.py` | `'../output/'` | 同上 |
| `code/reproduce_results.py` | `'../output/'` | 同上 |
| `code/utils/utils.py` | 两处默认参数 `folder='../output/'` | 新增模块级 `OUTPUT_DIR`（`__file__` 锚定） |
| `code/models/fastai_model.py` | `'../output/exp0/models/'` | → `code/output/legacy/exp0/models/` |
| `code/Finetuning-Example.ipynb` | `'../output/'` ×4 | 按 CWD=`code/` 校准，`exp0` 指向 `legacy/` |

**注意事项**
- 路径末尾的 `/` 必须保留：`SCP_Experiment` 和 `utils` 全程用字符串拼接。
- `utils.load_dataset()` 靠 `path.split('/')[-2] == 'ptbxl'` 判断数据集类型，
  所以 `datafolder` 必须以 `/` 结尾且倒数第二段是 `ptbxl`。
- notebook 没有 `__file__`，仍是相对 CWD，按它所在的 `code/` 目录校准。

**未改动**（本来就是对的）
- `run_superdiagnostic.py` / `run_subdiagnostic.py` / `run_rhythm.py`：
  `OUTPUTFOLDER = "./output/"`，从 `code/` 启动即指向 `code/output/`。
- 四个 ablation 模型文件（`cfc_ncp_{full,no_stft,no_attn,no_mask}_model.py`）：
  已是 `dirname(abspath(__file__)) + "../output/ablation/..."`，即 `code/output/`。

**验证**：14 项路径解析全部命中真实存在的目标（含 `legacy/exp0` 下的 `.pth`
权重与 `standard_scaler.pkl`）；四个不同启动目录（仓库根 / `code` /
`code/experiments` / `/tmp`）解析结果一致；改动过的 6 个 `.py` 文件 `py_compile`
通过；notebook 仍是合法 JSON（10 cells，diff 仅 4 行，未被整体重排）。

> ⚠️ 本次改动**未通过测试套件验证**。`tests/test_utils.py` 在 collect 阶段即失败
> （`code/utils/utils.py:12` 的 `import wfdb` 找不到模块），原因是当前机器只有
> conda `base` 环境，`ecg_env` 未安装。这是既有的环境问题，与本次改动无关。

---

## 已知问题 / 待办

以下是排查过程中发现但**尚未改动**的问题，记录备查。

- **`ecg_env` 环境缺失**：当前机器只有 conda `base`，缺 `wfdb` 等依赖，
  测试套件与实验脚本都跑不起来。重建方式：`conda env create -f ecg_env.yml`。

- **`cfc_ncp_model.py` 的 STFT 全部被注释掉**：该文件 700 行中仅 161 行是活代码，
  第 273–700 行（含整个 STFT 分支）均已注释。其网络结构与
  `cfc_ncp_no_stft_model.py` 完全一致（同样的 Conv1d 12→32 stride4、32→64 stride5、
  CfC、fc + attn_fc），参数量也相同（superdiagnostic 下均为 294,950）。
  **论文中报告的 CfC-NCP 主模型是 `cfc_ncp_full`（356,390 参数），不是 `cfc_ncp`**，
  这一点在 `model_stats.csv` 里容易混淆。

- **STFT 消融结论的表述偏强**：论文结论称 STFT "actively harmful"，但该判断仅基于
  macro AUC。按 `code/output/` 中的多次运行汇总，STFT 实际上是在 AUC 与 Recall
  之间做权衡——去掉 STFT 后三个任务的 Recall **全部下降**：

  | 任务 | ΔAUC (E1−E0) | ΔRecall (E1−E0) |
  |---|---:|---:|
  | superdiagnostic | +0.0134 / +0.0086 | −0.0088 / −0.0323 |
  | subdiagnostic | +0.0173 | −0.0191 |
  | rhythm | −0.0036 | −0.0681 |

  而 macro Recall 正是论文的核心论点。

- **消融实验重复次数不足**：按当前架构可比的运行次数为
  `cfc_ncp_full` super 2 次 / sub 1 次 / rhythm 1 次，`ltc_ncp` 三个任务各 1 次。
  论文 §5.7 自述"single training run"，但 E1/E2/E3 实际各有 3 次运行，
  可直接改报 mean±std。缺口主要在 E0 和 ltc_ncp。

- **CWD 约定不统一**：`run_*.py` 假设从 `code/` 启动，notebook 假设从 `code/` 启动，
  而 `run_ncp_experiment.py` / `test.py` 原先假设从 `code/experiments/` 启动。
  `.py` 侧已通过 `__file__` 锚定消除该问题，notebook 仍依赖 CWD。

- **三个 run 脚本高度重复**：`run_superdiagnostic.py`（657 行）、
  `run_subdiagnostic.py`（658 行）、`run_rhythm.py`（656 行）绝大部分内容相同，
  仅任务名与配置不同，可抽公共模块。

---

## 历史记录（2026-05-12 ~ 2026-06-09）

本节由 git 历史整理，共 34 次提交。论文提交日为 2026-06-08。

### 2026-06
- `e10b6d6` 2026-06-09 — 重构代码结构，提升可读性与可维护性

### 2026-05（下旬：消融实验与结果定稿）
- `cef48ed` 05-29 — 更新实验结果
- `72dad43` 05-29 — 重跑 ltc_ncp，新增消融实验（E0–E3）
- `02b27ec` 05-26 — 更新训练结果
- `ceb4111` 05-26 — 优化 subdiagnostic 的 cfc
- `9f5b402` 05-24 — 为每个任务建立独立文件夹，固定各模型配色

### 2026-05（中旬：超参调整与可视化）
- `6659cad` 05-21 — 学习率 0.1 → 0.001
- `4d1f900` 05-21 — 更新训练结果
- `15d7eed` 05-21 — dropout 0.3 → 0.4
- `e7e8025` 05-21 — bug 修复
- `089f20a` 05-21 — 新增 lr / loss / auc 变化曲线图
- `df255b0` 05-20 — 为每个模型绑定固定颜色
- `c3df4d0` 05-19 — 更新
- `2f74b33` 05-19 — 更新训练结果
- `e6150c8` 05-16 — 更新训练
- `28a448f` 05-16 — 损失函数加入类别权重
- `f82cc62` 05-16 — 更新训练

### 2026-05（上旬：三个任务的实验框架搭建）
- `4c37d8e` 05-15 — CI 中忽略 `test_baseline.py`（需要 PTB-XL 数据与 GPU）
- `4cfcced` 05-15 — 更新训练
- `f458e0b` 05-15 — 更新训练
- `99b2471` 05-15 — 修复文件夹创建 bug
- `59de33f` 05-15 — 新增 subdiagnostic 实验
- `5a7c29d` 05-15 — 更新 run_rhythm
- `209a6f5` 05-15 — 新增 rhythm 实验
- `6e2f4e4` 05-15 — 新增 recall 图
- `fc0407c` 05-15 — wiring 图
- `be5e0cc` 05-14 — bug 修复
- `8c52b1c` 05-14 — 目录整理 2
- `bfcd3a5` 05-14 — 目录整理
- `6dd4952` 05-14 — 更新训练结果
- `3fbbad4` 05-13 — 更新文件路径与训练结果
- `77bde00` 05-12 — 修改文件地址
- `a54c060` 05-12 — 修改 README
- `388b802` 05-12 — 初始提交（不含数据集）
