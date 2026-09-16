# CLAUDE.md

本文件是给在本仓库工作的 Claude Code 会话的项目约定。

## 强制规则：每次改动都要同步 CHANGELOG.md

**每做完一次文件改动，必须立刻把它记入根目录的 [`CHANGELOG.md`](CHANGELOG.md)。**
不等用户提醒，也不要攒到会话结束一次性补。

记录粒度是**单次文件修改**，不是 git 提交流水账：

| 字段 | 内容 |
|---|---|
| 文件 | 完整路径 |
| 位置 | 改动前后的行号范围 |
| 改动前 | 原代码 |
| 改动后 | 新代码 |
| 原因 | 为什么改 |

约定细则以 `CHANGELOG.md` 开头的「维护约定」一节为准。要点：

- 条目挂在 `## 会话 YYYY-MM-DD` 下，编号连续不跳号。
- 改动前/后的代码**必须取自 `git show -U0` / `git diff` 的真实 diff**，不要凭记忆复述。
  写完反向核对引用的代码与行号是否与工作树一致。
- 文件的移动、删除、新建同样算一次修改。
- git 操作（commit / 分支 / push）单列在「版本控制操作」小节，不与文件修改混写。
- 如实记录「未做 / 未验证」——测试没跑通、没推送成功，都要写，不要略过。

## 仓库要点

**输出目录只有一个**：`code/output/`。根目录**没有** `output/`（2026-09-16 已合并）。

```
code/output/
├── exp_superdiagnostic/   exp_subdiagnostic/   exp_rhythm/   # 论文用
├── ablation/E0_full  E1_no_stft  E2_no_attn  E3_no_mask
└── legacy/                # 5 月早期实验存档，含 exp0 的预训练权重
```

**CWD 约定**：`run_superdiagnostic.py` / `run_subdiagnostic.py` / `run_rhythm.py`
用 `OUTPUTFOLDER = "./output/"`，**必须从 `code/` 目录启动**。
其余 `.py` 已改为 `__file__` 锚定，从任何目录启动都一致。

**路径末尾的 `/` 不能省**：`SCP_Experiment` 和 `utils` 全程用字符串拼接；
且 `utils.load_dataset()` 靠 `path.split('/')[-2] == 'ptbxl'` 判断数据集类型。

**命名陷阱**：`code/models/cfc_ncp_model.py` 里的 STFT 分支已被整段注释掉，
它的结构等同于 `cfc_ncp_no_stft_model.py`。
**论文报告的 CfC-NCP 主模型是 `cfc_ncp_full`（356,390 参数），不是 `cfc_ncp`。**

**环境**：`conda env create -f ecg_env.yml`（env 名 `ecg_env`）。
未激活时 `import wfdb` 会失败，测试与实验脚本都跑不起来。

## 引用来源

本仓库的框架与基础代码修改自 [helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking)，
遵循 GPL-3.0。改动上游文件时请在 CHANGELOG 中注明。
