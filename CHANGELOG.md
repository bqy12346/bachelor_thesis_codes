# 变更记录 (Changelog)

本文件逐条记录对仓库文件做的**每一次修改**：动了哪个文件、哪几行、
改动前是什么、改动后是什么、为什么改、验证了没有。

## 维护约定

> **强制规则**：每做完一次文件改动，必须立刻同步到本文件，不等提醒、不事后补。
> 该规则同时写在仓库根目录的 [`CLAUDE.md`](CLAUDE.md) 中。

- 每次工作会话开一个 `## 会话 YYYY-MM-DD` 小节。
- 会话内按**实际操作顺序**编号，每条包含：`文件` / `位置` / `改动前` / `改动后` / `原因`。
- 文件的移动、删除、新建同样算一次修改，照样编号记录。
- 行号以**改动后**的文件为准，同时标注改动前的行号。
- git 操作（commit / 分支 / push）单列在会话末尾，**不和文件修改混在一起**。
- 验证了什么、**没验证什么**，如实写下来。
- 涉及实验结果的，注明运行批次时间戳（如 `20260604_121443`），
  以便和 `code/output/*/results/model_stats.csv` 对应。

---

## 会话 2026-09-16

**背景**：仓库里同时存在两个 `output/` 目录（根目录 96 文件 / 157 MB，
`code/output/` 503 文件 / 369 MB），需要合并为一个；合并后修复因此断裂的路径引用。

### 文件修改

#### [1] 移动 `cfc_ncp_architecture.png`

- **文件**：`output/exp_superdiagnostic/results/plots/cfc_ncp_architecture.png`
- **改动前**：位于根 `output/` 下，是该目录里**唯一**的文件
- **改动后**：`code/output/exp_superdiagnostic/results/plots/cfc_ncp_architecture.png`
- **原因**：两个 output 树合并时唯一的目录同名碰撞点。目标目录原本没有同名文件，
  移动前已用 `test ! -e` 断言过，未覆盖任何内容。
- **备注**：它与仓库根目录的同名文件 `cfc_ncp_architecture.png` 是**两张不同的图**
  （1,562,856 字节 vs 606,703 字节，md5 分别为 `e8ef5993…` 和 `e562d380…`），两张都保留。

#### [2] 移动 6 个早期实验目录到 `legacy/`

- **改动前** → **改动后**（均新建 `code/output/legacy/` 作为父目录）：

  | 改动前 | 改动后 | 体积 |
  |---|---|---:|
  | `output/exp0/` | `code/output/legacy/exp0/` | 85 MB |
  | `output/exp_ncp_superdiagnostic/` | `code/output/legacy/exp_ncp_superdiagnostic/` | 34 MB |
  | `output/exp_superdiagnostic_test/` | `code/output/legacy/exp_superdiagnostic_test/` | 33 MB |
  | `output/exp_cfc_ncp/` | `code/output/legacy/exp_cfc_ncp/` | 3.3 MB |
  | `output/results/` | `code/output/legacy/results/` | 120 KB |
  | `output/logs/` | `code/output/legacy/logs/` | 8 KB |

- **原因**：这些是 5 月 4–15 日的早期实验，已被 `exp_superdiagnostic` /
  `exp_subdiagnostic` / `exp_rhythm` 完全取代，论文未使用。收进 `legacy/`
  是为了和当前在用的结果区分开，但不删除（`exp0` 里还存着 `fastai_xresnet1d101`
  的预训练权重，见 [9]）。
- **移动前对每个目标路径做了 `test ! -e` 断言**，任一存在即中止。

#### [3] 删除空的根 `output/` 目录

- **改动前**：`output/` 及其残留的空目录树 `output/exp_superdiagnostic/results/plots/`
- **改动后**：已移除
- **原因**：[1][2] 搬空后只剩空目录壳。删除前确认 `find output -type f | wc -l` 为 0。

#### [4] `code/experiments/run_ncp_experiment.py`

- **位置**：第 9–10 行 → 第 9–14 行
- **改动前**：
  ```python
  datafolder   = '../../data/ptbxl/'
  outputfolder = '../../output/'
  ```
- **改动后**：
  ```python
  _HERE        = os.path.dirname(os.path.abspath(__file__))        # code/experiments
  _REPO        = os.path.abspath(os.path.join(_HERE, '..', '..'))  # 仓库根目录

  # 末尾斜杠必须保留：SCP_Experiment 和 utils 都用字符串拼接路径
  datafolder   = os.path.join(_REPO, 'data', 'ptbxl') + '/'
  outputfolder = os.path.join(_REPO, 'code', 'output') + '/'
  ```
- **原因**：`'../../output/'` 相对 CWD，从 `code/experiments/` 启动时指向根 `output/`，
  已被 [3] 删除。改为基于 `__file__` 锚定，从任何目录启动都解析到同一位置。

#### [5] `code/experiments/test.py`

- **位置**：第 8–9 行 → 第 8–13 行
- **改动前 / 改动后 / 原因**：与 [4] 完全相同（两个文件原本就是同一套写法）。

#### [6] `code/test_baseline.py`

- **位置一**：第 7–8 行（新增）
  ```python
  import os
  ```
  原文件没有 `import os`，[位置二] 要用。

- **位置二**：第 10–11 行 → 第 12–16 行
- **改动前**：
  ```python
  datafolder = '../data/ptbxl/'
  outputfolder = '../output/'
  ```
- **改动后**：
  ```python
  # 路径锚定到本文件位置，与启动目录无关。
  # 末尾斜杠必须保留：SCP_Experiment 和 utils 都用字符串拼接路径。
  _REPO        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  datafolder   = os.path.join(_REPO, 'data', 'ptbxl') + '/'
  outputfolder = os.path.join(_REPO, 'code', 'output') + '/'
  ```
- **原因**：`'../output/'` 从 `code/` 启动时指向根 `output/`，已被 [3] 删除。
  该脚本生成的 `exp_superdiagnostic_test` 现在位于 `legacy/`；重跑会在
  `code/output/` 下生成全新的一份，不会触碰 `legacy/` 里的存档。

#### [7] `code/reproduce_results.py`

- **位置一**：第 1–2 行（新增）
  ```python
  import os
  ```

- **位置二**：第 10–12 行 → 第 12–16 行
- **改动前**：
  ```python
      datafolder = '../data/ptbxl/'
      datafolder_icbeb = '../data/ICBEB/'
      outputfolder = '../output/'
  ```
- **改动后**：
  ```python
      # 路径锚定到本文件位置，与启动目录无关。末尾斜杠必须保留（字符串拼接）。
      _repo            = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
      datafolder       = os.path.join(_repo, 'data', 'ptbxl') + '/'
      datafolder_icbeb = os.path.join(_repo, 'data', 'ICBEB') + '/'
      outputfolder     = os.path.join(_repo, 'code', 'output') + '/'
  ```
- **原因**：同 [6]。该脚本第 44 行和第 56 行调用
  `utils.generate_ptbxl_summary_table()` / `utils.ICBEBE_table()` 时不传参数，
  会走 [8] 里新的默认值，两边保持一致。

#### [8] `code/utils/utils.py`

- **位置一**：第 19–23 行（新增，紧跟 `import warnings` 之后）
  ```python
  # 输出根目录锚定到本文件位置（code/utils/ -> code/output/），与启动目录无关。
  # 末尾斜杠必须保留：下游全是字符串拼接。
  OUTPUT_DIR = os.path.join(
      os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output') + '/'
  ```

- **位置二**：第 338 行 → 第 343 行
  ```diff
  - def generate_ptbxl_summary_table(selection=None, folder='../output/'):
  + def generate_ptbxl_summary_table(selection=None, folder=OUTPUT_DIR):
  ```

- **位置三**：第 408 行 → 第 413 行
  ```diff
  - def ICBEBE_table(selection=None, folder='../output/'):
  + def ICBEBE_table(selection=None, folder=OUTPUT_DIR):
  ```

- **原因**：这两个默认参数原本指向根 `output/`。Python 的默认参数在 `def`
  执行时求值，模块级常量可以直接用作默认值。`utils.py` 原本已有 `import os`（第 1 行），
  无需新增导入。

#### [9] `code/models/fastai_model.py`

- **位置**：第 196 行 → 第 196–199 行
- **改动前**：
  ```python
                  pretrainedfolder = Path('../output/exp0/models/'+name.split("_pretrained")[0]+'/')
  ```
- **改动后**：
  ```python
                  # exp0 的预训练权重在整理 output 时归入 legacy/；路径锚定到本文件位置
                  pretrainedfolder = (Path(__file__).resolve().parent.parent
                                      / 'output' / 'legacy' / 'exp0' / 'models'
                                      / name.split("_pretrained")[0])
  ```
- **原因**：仅在 `pretrained=True` 且未显式传入 `pretrainedfolder` 时使用。
  `exp0` 已被 [2] 移入 `legacy/`，所以指向 `legacy/exp0`——那里才是权重的实际所在。
  用 `Path(__file__)` 而非 `os.path`，因为该文件只导入了 `pathlib.Path`，没有显式 `import os`。

#### [10] `code/Finetuning-Example.ipynb`

JSON 文件，共 4 处字符串替换，分布在 3 个 code cell：

- **第 39 行**（cell 1）
  ```diff
  - outputfolder='../output/'
  + outputfolder='output/'  # notebook 从 code/ 启动，整理后输出目录为 code/output/
  ```

- **第 89 行**（cell 3）
  ```diff
  - pretrainedfolder = '../output/'+experiment+'/models/'+modelname+'/'
  + pretrainedfolder = 'output/legacy/'+experiment+'/models/'+modelname+'/'  # exp0 已归入 legacy/
  ```

- **第 90 行**（cell 3）
  ```diff
  - mpath='../output/' # <=== path where the finetuned model will be stored
  + mpath='output/' # <=== path where the finetuned model will be stored
  ```

- **第 147 行**（cell 5）
  ```diff
  - standard_scaler = pickle.load(open('../output/'+experiment+'/data/standard_scaler.pkl', "rb"))
  + standard_scaler = pickle.load(open('output/legacy/'+experiment+'/data/standard_scaler.pkl', "rb"))
  ```

- **原因**：notebook 没有 `__file__`，无法像 `.py` 那样锚定，只能按 CWD 校准。
  notebook 位于 `code/`，Jupyter 的 CWD 即 `code/`，所以 `'output/'` 正是 `code/output/`。
  其中 `experiment = 'exp0'`（cell 3 第 87 行），故两处需加 `legacy/` 前缀。
- **未改动**：`datafolder='../data/ptbxl/'`（第 37 行）仍然正确，`data/` 没有移动。
- **遗留**：第 135 行有一段历史报错 traceback 的**存档输出**里仍含 `'../output/'` 字样，
  那是上次运行留下的输出记录，不是代码，未改动。

#### [11] 新建 `CHANGELOG.md`

- **改动前**：不存在
- **改动后**：仓库根目录新建，180 行
- **原因**：记录变更。
- **问题**：初版把重点放在"git 提交历史"上（34 次提交的流水账），
  而对文件的具体修改只做了表格式的汇总，粒度不符合需求。

#### [12] 重写 `CHANGELOG.md`（本次）

- **改动前**：180 行，结构为「今日改动汇总表 + 已知问题 + 34 次 git 提交历史」
- **改动后**：结构改为「**逐条记录每一次文件修改**（文件/位置/改动前/改动后/原因）
  + 版本控制操作单列 + 已知问题 + git 历史降为附录」
- **原因**：用户指出 CHANGELOG 的目的是记录**对文件做的每次更改**，
  而不是记录推了几次 git。每条改动的前后代码均从 `git show -U0` 的真实 diff 取出，
  不是事后复述。

#### [13] 新建 `CLAUDE.md`

- **改动前**：不存在
- **改动后**：仓库根目录新建
- **原因**：用户要求把"每次改动后同步 CHANGELOG"设为**强制规则**。
  `CLAUDE.md` 会被本仓库的每个 Claude Code 会话自动加载，
  因此规则不依赖单次会话的上下文或记忆即可生效。
- **内容**：强制规则本身（记录粒度、真实 diff 取值、git 操作分列、如实记录未验证项）、
  仓库要点（输出目录只有 `code/output/`、三个 run 脚本必须从 `code/` 启动、
  路径末尾斜杠不能省、`cfc_ncp` 与 `cfc_ncp_full` 的命名陷阱、`ecg_env` 环境）、
  以及上游 GPL-3.0 引用来源的说明。

#### [14] `CHANGELOG.md` 维护约定小节

- **位置**：第 6–17 行「维护约定」
- **改动前**：仅列出格式要求
- **改动后**：开头补一句说明该约定为强制规则，并指向 `CLAUDE.md`
- **原因**：同 [13]，让 CHANGELOG 自身也声明这是强制约定而非建议。

#### [15] `code/models/cfc_ncp_model.py` — 选优指标改为 val_auc

- **位置一**：第 9 行（新增 import）
  ```python
  from sklearn.metrics import roc_auc_score
  ```
- **位置二**：第 121–130 行（新增模块级辅助函数 `_macro_auc`，与
  `cfc_ncp_no_stft_model.py` 中的实现一致）
- **位置三**：第 183–186 行 → 第 194–198 行
  ```diff
  - best_val_loss = float("inf")
  - best_state    = None
  - patience      = self.epochs
  - no_improve    = 0
  + best_val_auc = -1.0
  + best_state   = None
  + y_val_np     = y_vl.cpu().numpy()
  ```
- **位置四**：第 204 行 → 第 216–219 行，验证阶段改为同时算 loss 与 macro AUC
  ```diff
  - val_loss = criterion(self.model(X_vl), y_vl).item()
  + val_logits = self.model(X_vl)
  + val_loss   = criterion(val_logits, y_vl).item()
  + val_probs  = torch.sigmoid(val_logits).cpu().numpy()
  + val_auc = _macro_auc(y_val_np, val_probs)
  ```
- **位置五**：第 212–221 行 → 第 228–231 行，选优判据翻转，并**删除不可达的早停分支**
  ```diff
  - if val_loss < best_val_loss:
  -     best_val_loss = val_loss
  + if val_auc > best_val_auc:
  +     best_val_auc = val_auc
        best_state = {...}
  -     no_improve = 0
  - else:
  -     no_improve += 1
  -     if no_improve >= patience:
  -         pbar.write(f"Early stopping at epoch {epoch+1}")
  -         break
  ```
- **位置六**：第 225 行 → 第 235 行，`Best val_loss` → `Best val_auc`；
  进度条 postfix 增加 `valAUC` / `bestAUC` 两项。
- **原因**：论文 §4.5 声明"model selection performed on the validation set (fold 9)
  according to macro AUC"，但该文件实现的是 val_loss 最小。统一为 val_auc 以消除
  正文与实现的冲突。删除早停是因为 `patience = self.epochs` 使该分支永不可达
  （循环只跑 `self.epochs` 轮，`no_improve` 最多累到 `epochs-1`），且 OneCycle
  的退火调度本就要求跑满全程。

#### [16] `code/models/ltc_ncp_model.py` — 选优指标改为 val_auc

- **位置**：第 8 行新增 import；第 64–73 行新增 `_macro_auc`；
  第 112 行 → 123–126 行；第 127 行 → 140–143 行；第 129–130 行 → 145–146 行；
  第 134 行与第 137 行的打印。
- **改动**：与 [15] 同构——`best_val_loss` → `best_val_auc`，
  `if val_loss < best_val_loss` → `if val_auc > best_val_auc`，
  周期性打印同时输出 `val_loss` 与 `val_auc`，收尾打印改为 `Best val_auc`。
- **原因**：同 [15]。该文件原本没有早停逻辑，无需删除。

#### [17] `code/models/ctrnn_model.py` — 选优指标改为 val_auc

- **位置**：第 5 行新增 import；第 10–19 行新增 `_macro_auc`；
  第 73–76 行 → 84–90 行；第 89–94 行 → 103–111 行；第 102 行 → 119 行。
- **改动**：选优判据改为 val_auc；**早停的监控量一并改为 val_auc**
  （`patience = 10` 保留），避免"按 AUC 选优、按 loss 早停"的自相矛盾。
- **原因**：同 [15]。注意 CT-RNN 是**唯一仍可能提前停止**的模型，
  其余模型均跑满 50 轮——这一不对称尚未消除，见「已知问题」。

#### [18] 四个消融模型的 Dropout 由 0.4 改回 0.3

- **文件与位置**（每个文件两处，均在 CNN 前端的两个卷积块之后）：

  | 文件 | 行号 |
  |---|---|
  | `code/models/cfc_ncp_full_model.py` | 101, 105 |
  | `code/models/cfc_ncp_no_stft_model.py` | 101, 105 |
  | `code/models/cfc_ncp_no_attn_model.py` | 102, 106 |
  | `code/models/cfc_ncp_no_mask_model.py` | 102, 106 |

- **改动前 / 改动后**：
  ```diff
  -            nn.Dropout(0.4),
  +            nn.Dropout(0.3),
  ```
  （`no_attn` / `no_mask` 两个文件的行尾带有中文注释，注释原样保留。）

- **原因**：论文图 4.3 标题与表 4.2 均声明最终采用的配置为
  **V5 = Dropout(0.3) + AdamW + random masking**，且表 4.2 把
  **V3 = Dropout(0.4) 明确判定为 "Over-regularized"**（val AUC 0.9062，
  低于 V5 的 0.9093）。但代码在提交 `15d7eed`（2026-05-21，提交信息即
  "change dropout from 0.3 to 0.4"）中被改为 0.4，而全部消融实验是
  05-28 之后才跑的——等于所有已发表数字都出自论文自己判定为过度正则化的那个值。
  本次改回 0.3，使实现与论文正文一致。

- **未改动**：`cfc_ncp_model.py` 活代码中没有任何 Dropout（见 [15] 的说明，
  它相当于表 4.2 的 V1），本次不为其新增；`wavelet.py` 的 `dropout = .25`
  是论文 §4.3.4 为 Wavelet+NN 记载的既定值，与本次无关。

- **验证**：四个文件 `py_compile` 通过；活代码中已无 `nn.Dropout(0.4)` 残留；
  未实跑训练（`ecg_env` 未安装）。

### 版本控制操作

与文件修改分开记录。

1. 新建分支 `chore/merge-output-and-fix-paths`（从 `e10b6d6` 分出）
2. commit `2014692` — `Consolidate output directories into code/output`
   （74 个文件，**0 插入 0 删除**，全部被 git 识别为 `R` rename，相似度 100%）
3. commit `ae8a7d6` — `Anchor output paths to __file__ after output consolidation`
   （7 个文件，+41 −16）
4. commit `17ee4a3` — `Add CHANGELOG.md`（+180）
5. `git checkout main && git merge --ff-only` — 快进合并，无 merge commit，历史线性
6. `git branch -d chore/merge-output-and-fix-paths` — 删除临时分支
7. **`git push origin main` 失败**，`main` 仍领先 `origin/main` 3 个提交

### 验证

- **文件完整性**：迁移前 599 文件 / 548,724,859 字节，迁移后完全一致；
  按文件大小排序后的 md5 指纹前后相同，零丢失。
- **路径解析**：14 项预期目标全部命中（含 `legacy/exp0` 下的
  `fastai_xresnet1d101.pth` 和 `standard_scaler.pkl`）。
- **启动目录无关性**：从仓库根 / `code` / `code/experiments` / `/tmp`
  四个目录解析，结果一致。
- **语法**：改动过的 6 个 `.py` 文件 `py_compile` 通过。
- **notebook**：仍是合法 JSON，10 cells，diff 仅 4 行，未被整体重排。

### 未做 / 未验证

- **未通过测试套件验证**：`tests/test_utils.py` 在 collect 阶段即失败
  （`code/utils/utils.py:12` 的 `import wfdb` 找不到模块），
  因为本机只有 conda `base`，`ecg_env` 未安装。这是既有环境问题，与本次改动无关。
- **未实际运行任何实验脚本**：同上，缺依赖。路径正确性是通过复刻路径表达式
  并检查目标是否存在来验证的，不是通过真实跑通。
- **未推送到远端**：本机无任何 GitHub 凭据（`gh` 未登录、无 credential helper、
  无 SSH 密钥），HTTPS 推送需要用户名 + PAT 而环境无交互终端。
  待推送量约 79 KB（8 blob + 3 commit + 13 tree）——rename 不产生新 blob。

---

## 会话 2026-12-23

**背景**：README 仍留有论文标题和简介的模板占位符，补全为正式说明。

### 文件修改

#### [19] 重写 `README.md`

- **文件**：`README.md`
- **位置**：第 1–25 行 → 第 1–88 行（全文重写）
- **改动前 / 改动后**（`git diff -U0`）：

~~~~diff
diff --git a/README.md b/README.md
index 01415c6..61b5fed 100644
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-# Bachelor Thesis Codes: ECG PTB-XL Benchmarking
+# Liquid Neural Networks for Biosignal Analysis
@@ -3 +3,2 @@
-[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
+[![Run tests](https://github.com/bqy12346/bachelor_thesis_codes/actions/workflows/python-tests.yml/badge.svg)](https://github.com/bqy12346/bachelor_thesis_codes/actions/workflows/python-tests.yml)
+[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
@@ -5,4 +6 @@
-> **⚠️ Acknowledgment / Copyright Notice**
-> 
-> The core framework and base code of this project are modified from the open-source repository: [helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking) by [helme]. 
-> This project is strictly for academic research and learning purposes as part of a bachelor's thesis, and fully complies with the original **GPL-3.0 License**. Sincere thanks to the original author for their contributions to the open-source community!
+Code for my bachelor thesis at ETH Zürich (Spring Semester 2026).
@@ -10 +8 @@
-## 📖 Introduction
+The project tests whether **liquid neural networks (LNNs)**, a family of continuous-time recurrent networks, are a useful alternative to CNNs and LSTMs for multi-label classification of 12-lead ECGs. Two LNNs with sparse Neural Circuit Policy (NCP) wiring, **CfC-NCP** and **LTC-NCP**, are compared with seven baselines on the public [PTB-XL](https://physionet.org/content/ptb-xl/) dataset.
@@ -12 +10 @@
-This repository contains the source code for my Bachelor's Thesis titled *"[Insert Your Thesis Title Here]"*.
+![CfC-NCP architecture](cfc_ncp_architecture.png)
@@ -14 +12 @@ This repository contains the source code for my Bachelor's Thesis titled *"[Inse
-Based on the PTB-XL electrocardiography (ECG) dataset, this project focuses on [Briefly describe your main innovation or research direction in 1-2 sentences, e.g., implementing and evaluating deep learning models for automated ECG classification].
+*The diagram shows a 64-motor-neuron configuration; the reported model uses 128.*
@@ -16 +14,29 @@ Based on the PTB-XL electrocardiography (ECG) dataset, this project focuses on [
-## 🗂️ Repository Structure
+## Results
+
+PTB-XL test set (fold 10). Recall is macro-averaged at a fixed threshold of 0.5. Best value per column in bold.
+
+| Model | Super AUC | Super Recall | Sub AUC | Sub Recall | Rhythm AUC | Rhythm Recall |
+|---|---:|---:|---:|---:|---:|---:|
+| XResNet1d101 | 0.908 | 0.696 | 0.866 | 0.342 | 0.939 | 0.416 |
+| Inception1d | 0.910 | 0.699 | 0.904 | 0.333 | 0.956 | 0.439 |
+| ResNet-Wang | 0.907 | 0.695 | 0.906 | 0.331 | 0.916 | 0.377 |
+| LSTM | **0.914** | 0.648 | **0.918** | 0.345 | 0.955 | 0.455 |
+| GRU | 0.903 | 0.642 | 0.905 | 0.341 | 0.948 | 0.412 |
+| CT-RNN | 0.608 | 0.095 | 0.612 | 0.015 | 0.621 | 0.083 |
+| Wavelet + NN | 0.870 | 0.564 | 0.862 | 0.205 | 0.862 | 0.311 |
+| LTC-NCP | 0.905 | 0.668 | 0.868 | 0.255 | 0.927 | 0.275 |
+| **CfC-NCP** | 0.899 | **0.791** | 0.893 | **0.604** | **0.970** | **0.703** |
+
+- CfC-NCP has the highest recall on all three tasks. Its AUC is the best on rhythm but below the LSTM on the two diagnostic tasks.
+- CfC-NCP has 356,390 parameters, compared with 808,197 for the LSTM.
+- On the superdiagnostic task, CfC-NCP trained in about 19 minutes and LTC-NCP in about 23 hours.
+
+### How to read these numbers
+
+- **Loss functions differ.** CfC-NCP is trained with a class-weighted loss; the CNN and RNN baselines and LTC-NCP are not. Class weighting raises recall at a fixed threshold, so the recall gap cannot be attributed to the architecture alone.
+- **Checkpoint selection differs.** The LNNs use the best validation checkpoint, while the CNN and RNN baselines use the final epoch.
+- **Single runs.** The table reports one training run per model, without confidence intervals.
+- **The code has changed since.** The table was produced before the September 2026 changes to dropout and checkpoint selection, so retraining with the current code will not reproduce it exactly. See [CHANGELOG.md](CHANGELOG.md).
+- **Cross-dataset results are under review.** `transfer_eval.py` reads raw CPSC2018 values without converting them to millivolts, so its scores are not listed here until it is fixed and rerun.
+
+## Repository structure
@@ -19,7 +45,44 @@ Based on the PTB-XL electrocardiography (ECG) dataset, this project focuses on [
-bachelor_thesis_codes/
-│
-├── data/               # Dataset folder (Ignored via .gitignore, requires manual download)
-├── code/               # Core source code and model definitions
-│   └── models/         # Model architectures (e.g., rnn1d.py)
-├── LICENSE             # GPL-3.0 License file
-└── README.md           # Project documentation
\ No newline at end of file
+code/
+├── experiments/   # One run script per task, transfer evaluation, plots
+├── models/        # CfC-NCP, LTC-NCP, ablation variants and baselines
+├── configs/       # Baseline configurations
+├── utils/         # Data loading, preprocessing and metrics
+└── output/        # Stored results, ablations and early experiments (legacy/)
+tests/             # Unit tests
+ecg_env.yml        # Conda environment
+get_datasets.sh    # Dataset download script
+```
+
+The model reported as CfC-NCP is [`cfc_ncp_full_model.py`](code/models/cfc_ncp_full_model.py), not `cfc_ncp_model.py`.
+
+## Getting started
+
+The repository is large because it includes stored outputs; a shallow clone is faster.
+
+```bash
+git clone --depth 1 https://github.com/bqy12346/bachelor_thesis_codes.git
+cd bachelor_thesis_codes
+conda env create -f ecg_env.yml
+conda activate ecg_env
+```
+
+1. Download [PTB-XL](https://physionet.org/content/ptb-xl/) into `data/ptbxl/`. `get_datasets.sh` contains the original download commands for version 1.0.1.
+2. In the run script you want to use, set `DATAFOLDER` to your `data/ptbxl/` path. Keep the trailing slash.
+3. Start the experiment **from the `code/` directory**, because the output path is relative:
+
+```bash
+cd code
+python experiments/run_superdiagnostic.py
+```
+
+`run_subdiagnostic.py` and `run_rhythm.py` work the same way. The `models` list in each script controls what is trained. LTC-NCP is enabled in `run_superdiagnostic.py` and is very slow; comment it out for a quicker run.
+
+## Acknowledgments and license
+
+This project builds on [helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking), which provides the benchmark framework and most baseline models. Many thanks to its authors.
+
+Released under the [GPL-3.0 License](LICENSE), like the original project.
+
+## Author
+
+Boxuan Yu
~~~~

- **原因**：补上论文题目、结果表、运行方法和结果的解读限制。
  跨数据集结果没有列出：`transfer_eval.py` 用 `loadmat` 读取 CPSC2018 原始值，
  没有按头文件中的增益（1000/mV）换算成 mV，需修复并重跑后再引用。
- **验证**：结果表已与论文表 5.2 和 `model_stats.csv` 核对。
- **未做 / 未验证**：未修改 `transfer_eval.py`，未重跑任何实验，未实际执行 README 中的安装和训练命令。

#### [20] 新建 `code/utils/wfdb_units.py`

- **位置**：无 → 第 1–38 行
- **改动后**：新增 `adc_to_mv()`，按 `.hea` 中每个导联的增益和基线换算：mV = (原始值 − 基线) / 增益。
  缺少增益、增益为 0 或单位不是 mV 时抛出 `ValueError`。
- **原因**：供 [21] 使用；单独成模块，不依赖 torch，CI 可以直接测试。

#### [21] `code/experiments/transfer_eval.py` — CPSC2018 换算为 mV

- **改动前 / 改动后**（`git diff -U0`，行号见 `@@`）：

~~~~diff
diff --git a/code/experiments/transfer_eval.py b/code/experiments/transfer_eval.py
index f2a1ea0..adf17f0 100644
--- a/code/experiments/transfer_eval.py
+++ b/code/experiments/transfer_eval.py
@@ -8,0 +9 @@ sys.path.insert(0, "/scratch2/bsc26f19/projects/bachelor_thesis_codes/code")
+from utils.wfdb_units import adc_to_mv
@@ -34,0 +36,3 @@ def load_cpsc_record(hea_path):
+    # loadmat 返回原始 ADC 整数值；PTB-XL 训练数据和 scaler 的单位是 mV
+    sig = adc_to_mv(sig, lines)
+
@@ -77 +81,2 @@ def load_cpsc(data_dirs):
-            except:
+            except Exception as e:
+                print(f"  Skipped {f}: {e}")
~~~~

- **原因**：`loadmat` 返回原始 ADC 整数值（增益 1000/mV），而训练数据和 scaler 的单位是 mV，
  输入因此放大了约 1000 倍。裸 `except` 会静默跳过出错的记录，改为打印原因。

#### [22] 新建 `tests/test_wfdb_units.py`

- **位置**：无 → 第 1–41 行
- **原因**：覆盖 CPSC 头文件格式、逐导联增益与基线、无效校准和形状错误。

#### [23] `README.md` — 更新跨数据集结果的说明

- **改动前 / 改动后**（`git diff -U0`）：

~~~~diff
diff --git a/README.md b/README.md
index 61b5fed..8362eed 100644
--- a/README.md
+++ b/README.md
@@ -40 +40 @@ PTB-XL test set (fold 10). Recall is macro-averaged at a fixed threshold of 0.5.
-- **Cross-dataset results are under review.** `transfer_eval.py` reads raw CPSC2018 values without converting them to millivolts, so its scores are not listed here until it is fixed and rerun.
+- **Cross-dataset results are under review.** The original evaluation read raw CPSC2018 values without converting them to millivolts. `transfer_eval.py` now converts them, but the scores are not listed here until the evaluation has been rerun.
~~~~

- **原因**：换算已修复，但结果尚未重跑。

**[20]–[23] 的验证**：`tests/test_wfdb_units.py` 6 项通过；用真实记录 A0001 跑通 `load_cpsc_record`，
换算后幅值为修复前的 1/1000。
**未做 / 未验证**：未重跑迁移评估，论文表中的 CPSC2018 数字仍来自修复前的代码；
`tests/test_utils.py` 未在本机运行（缺 `wfdb`）。

### 版本控制操作

1. 在 `main` 上提交 `README.md` 和 `CHANGELOG.md`，提交信息为 `Rewrite README with thesis results and usage`
2. 推送到 `origin/main`
3. 在 `main` 上提交 [20]–[23]，提交信息为 `Convert CPSC2018 signals to mV in transfer evaluation`，并推送到 `origin/main`

---

## 已知问题 / 待办

排查过程中发现但**尚未改动**的问题。

- **⚠️ 已有实验结果与当前代码不一致（范围已扩大）**：
  `code/output/*/results/model_stats.csv` 里的全部结果都产自改动前的代码。
  涉及两处改动：
  - [15][16][17] 把 `cfc_ncp` / `ltc_ncp` / `ctrnn` 的选优指标由 val_loss 改为 val_auc；
  - [18] 把四个消融模型的 Dropout 由 0.4 改回 0.3。

  也就是说**七个模型全部需要重跑**才能让结果与代码对应，其中 LTC-NCP
  单任务约 23 小时。在重跑之前，论文表 5.2 / 5.4 的数字仍对应旧代码
  （val_loss 选优 + Dropout 0.4）。

- **与 fastai 基线的协议不对称**：`fastai_model.py` 仅在 `early_stopping` 参数
  非 None 时才注册 `SaveModelCallback`，而三个 run 脚本里的 fastai 配置**从未设置
  该参数**（`grep -c early_stopping` 三个文件均为 0），上游 `fastai_configs.py` 的
  `conf_fastai_xresnet1d101` 也是空 `dict()`。因此所有 CNN/RNN 基线走的是
  `learn.save(self.name)` 保存**末轮权重**，没有任何验证集选优；而 LNN 系列是
  按 val_auc 取最优轮。在验证集上挑最优轮相比取末轮有优势，这一不对称对 LNN 有利，
  应在论文中明确说明，或给基线补上相同的选优协议后重跑。

- **CT-RNN 是唯一仍可能提前停止的模型**：[17] 已把它的早停监控量改为 val_auc，
  但 `patience = 10` 保留，其余模型均跑满 50 轮。入 git 之后的日志里它从未触发过
  （78 个日志中 12 次 `Early stopping` 全部来自 05-04~06 尚未入 git 的 `cfc_ncp` 代码），
  但隐患仍在。

- **三个消融变体仍有死变量**：`cfc_ncp_no_stft` / `no_attn` / `no_mask` 里
  `patience` 与 `no_improve` 有定义、有累加，但没有判断分支，是无用代码，可删。

- **`_macro_auc` 现有 7 份重复拷贝**：四个消融变体 + [15][16][17] 新增的三份。
  沿用了代码库既有风格（未引入共享模块，因为 `utils/utils.py` 会连带拉入 `wfdb`
  等重依赖），但后续可考虑抽一个轻量的 `models/_metrics.py`。

- **`best_state` 可能为 None 的边界情况**：若所有 epoch 的 `val_auc` 都是 `nan`
  （验证集每一列都只含单一类别），`load_state_dict(best_state)` 会崩。
  真实 PTB-XL 数据上不会发生，四个消融变体原本就有同样的写法，未作改动。

- **`ecg_env` 环境缺失**：本机只有 conda `base`，缺 `wfdb` 等依赖，
  测试与实验脚本均无法运行。重建：`conda env create -f ecg_env.yml`。

- **`code/models/cfc_ncp_model.py` 的 STFT 全部被注释掉**：700 行中仅 161 行是活代码，
  第 273–700 行（含整个 STFT 分支）均已注释。其网络结构与
  `cfc_ncp_no_stft_model.py` 完全一致（同样的 Conv1d 12→32 stride4、32→64 stride5、
  CfC、fc + attn_fc），参数量也相同（superdiagnostic 下均为 294,950）。
  **论文中报告的 CfC-NCP 主模型是 `cfc_ncp_full`（356,390 参数），不是 `cfc_ncp`**，
  在 `model_stats.csv` 里容易混淆。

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
  论文 §5.7 自述 "single training run"，但 E1/E2/E3 实际各有 3 次运行，
  可直接改报 mean±std。缺口主要在 E0 和 `ltc_ncp`。

- **CWD 约定不统一**：`.py` 侧已通过 `__file__` 锚定消除，
  但 `run_superdiagnostic/subdiagnostic/rhythm.py` 仍用 `OUTPUTFOLDER = "./output/"`
  （依赖从 `code/` 启动），notebook 也仍依赖 CWD。

- **三个 run 脚本高度重复**：`run_superdiagnostic.py`（657 行）、
  `run_subdiagnostic.py`（658 行）、`run_rhythm.py`（656 行）绝大部分内容相同，
  仅任务名与配置不同，可抽公共模块。

---

## 附录：git 提交历史（2026-05-12 ~ 2026-06-09）

本次会话之前的 34 次提交，供时间线参考。论文提交日为 2026-06-08。

- **2026-06-09** `e10b6d6` 重构代码结构，提升可读性与可维护性
- **2026-05-29** `cef48ed` 更新实验结果 ／ `72dad43` 重跑 ltc_ncp，新增消融实验（E0–E3）
- **2026-05-26** `02b27ec` 更新训练结果 ／ `ceb4111` 优化 subdiagnostic 的 cfc
- **2026-05-24** `9f5b402` 为每个任务建立独立文件夹，固定各模型配色
- **2026-05-21** `6659cad` 学习率 0.1→0.001 ／ `4d1f900` 更新训练结果 ／
  `15d7eed` dropout 0.3→0.4 ／ `e7e8025` bug 修复 ／ `089f20a` 新增 lr/loss/auc 曲线图
- **2026-05-20** `df255b0` 为每个模型绑定固定颜色
- **2026-05-19** `c3df4d0` 更新 ／ `2f74b33` 更新训练结果
- **2026-05-16** `e6150c8` 更新训练 ／ `28a448f` 损失函数加入类别权重 ／ `f82cc62` 更新训练
- **2026-05-15** `4c37d8e` CI 忽略 test_baseline.py ／ `4cfcced` `f458e0b` 更新训练 ／
  `99b2471` 修复文件夹创建 bug ／ `59de33f` 新增 subdiagnostic 实验 ／
  `5a7c29d` 更新 run_rhythm ／ `209a6f5` 新增 rhythm 实验 ／
  `6e2f4e4` 新增 recall 图 ／ `fc0407c` wiring 图
- **2026-05-14** `be5e0cc` bug 修复 ／ `8c52b1c` 目录整理 2 ／ `bfcd3a5` 目录整理 ／
  `6dd4952` 更新训练结果
- **2026-05-13** `3fbbad4` 更新文件路径与训练结果
- **2026-05-12** `77bde00` 修改文件地址 ／ `a54c060` 修改 README ／
  `388b802` 初始提交（不含数据集）
