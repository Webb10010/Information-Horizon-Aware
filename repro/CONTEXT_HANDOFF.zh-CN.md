# Information-Horizon 复现与后续研究：新对话交接

更新：2026-11-27。此文档供新对话直接读取。开始工作前，先检查文件、服务器状态和已有结果；不要假定服务器 GPU 一直在线。

## 1. 用户目标与交流偏好

- 用户已阅读论文 *When Token Pruning is Worse than Random: Understanding Visual Token Information in VLLMs*，希望深入理解方法，复现关键结果，并寻找可发表的创新点。
- 已确定的创新方向：**无标签、逐样本在线预测深层剪枝的层位，并动态决定深层保留的视觉 token 数量**。可研究任务信号或 attention head 的任务特征，但目前只是研究设想，尚无实现或性能证据。
- 用户希望在服务器上运行模型；本地只保存代码、配置、文档和小型评分证据，不下载模型权重或大型数据。
- 回复请用中文，明确区分论文结论、当前复现实验和未经验证的研究假设。用户此前主要看论文，没有细读代码与原始数据，解释时先讲指标和实验设计，再讲结论。

## 2. 论文与方法要点

- 用户提供的 PDF：`/Users/webb/Documents/学习/论文/多模态推理/推理论文/WhenToken Pruning is Worse than Random- Understanding Visual Token  Information in VLLMs.pdf`。
- 论文定义视觉 token 信息为：在指定解码层只保留目标视觉 token 时，正确答案首 token 概率，与删除全部视觉 token 时该概率之差。该分析需要标签，主要用于离线研究，不能直接当成无标签在线预测器。
- 论文发现视觉 token 信息随层数加深逐渐趋同并接近零；相应的“信息地平线”受任务视觉复杂度和模型能力影响。LLaVA-1.5-7B 上，MME 约第 16 层、TextVQA 约第 24 层；更强模型的地平线可能更深。
- 实用剪枝方案为浅层使用 DART/DivPrune 等方法，深层再随机剪枝。论文没有给出逐样本、无标签在线决定剪枝层位和保留数的方法。

## 3. 代码、环境和结果位置

| 内容 | 位置 |
|---|---|
| 本地仓库 | `/Users/webb/Documents/学习/毕业工作/专利/code/work/Information-Horizon` |
| 上游提交 | `75909b2936a13d7214e83514f0bc0cb9cc91139e` |
| 本地运行说明 | `repro/README.zh-CN.md` |
| 本地结果汇总 | `repro/RESULTS.zh-CN.md` |
| 本地评分证据 | `repro/evidence/scores_20261127.tar.gz`、`repro/evidence/mme_dart_legacy_avg192_seed0.score.log`、`repro/evidence/SHA256SUMS` |
| 服务器仓库 | `/root/autodl-tmp/information-horizon/code/upstream` |
| 服务器原始结果 | `/root/autodl-tmp/information-horizon/results`，各条件含 `answers.jsonl`、`run.log`、`score.log` 和 MME 逐题文件 |
| 服务器权重、数据、环境 | `/root/autodl-tmp/information-horizon/{models,data,env}` |
| 服务器登录 | `ssh -p 30837 root@connect.cqa1.seetacloud.com` |

**不要把服务器密码写入仓库或交接文档。** 新对话需要登录时，用户可通过自己的安全渠道提供凭据。服务器曾配 RTX 4090 24 GB；GPU 是否仍可用需要重新检查。Python 环境为 PyTorch 2.1.2+cu121、Transformers 4.37.2、FlashAttention 2.5.9.post1。

本地工作区有未提交改动：`.gitignore`、`llava/model/language_model/modeling_llama_self.py`、整个 `repro/`。不要重置或覆盖。之前没有得到提交 Git commit 的明确要求。

## 4. 已完成实验及正确读法

MME 有 2,374 题，表中是 14 个子任务相加的**总分**，不是百分比；TextVQA 有 5,000 题，表中是**准确率**。Full 表示不剪枝。论文的 192/64 是跨 32 层平均的名义视觉 token 预算，不代表每层恰好保留该数量；LLaVA 输入一张图为 576 个视觉 token。

### 完整模型

| 条件 | 本次 | 论文 |
|---|---:|---:|
| MME Full | 1860.824 | 1862 |
| TextVQA Full | 58.25% | 58.3% |

完整模型对齐，说明权重、数据、提示与评分链路基本可靠。

### MME 名义平均 192 token

| 条件 | 本次 | 论文 | 解读 |
|---|---:|---:|---|
| 原始语义单层 DART | **1834.307** | 1833 | 已对齐；使用 `dart_original` |
| DART+Random | 种子 0/1/2：1806.462/1805.544/1796.295；均值 **1802.767** | 1816 | 趋势接近，低于原始 DART |
| DART+VTW | 1817.413 | 1807 | 单种子 |

重要：**不要声称 DART+Random 在该预算的 MME 上优于单独 DART**。本次与论文表格均显示单独 DART 的 MME 分数更高。混合方案的价值需要结合效率和其他任务评估，目前完整效率测量还未做。

### MME 名义平均 64 token

| 条件 | 本次 | 论文 |
|---|---:|---:|
| 原始语义单层 DART | 1526.699 | 1529 |
| DART+Random | 1665.366 | 1670 |
| DART+VTW | 1656.435 | 1664 |

64 档原始 DART 已补跑，逐题核对覆盖了全部 2,374 题。三组均使用种子 0。DART+Random 比原始 DART 高 138.668 分。旧列表路径得分 1543.825，仅作为历史记录保留。

### TextVQA 剪枝基线

| 方法 | 192 档本次 / 论文 | 64 档本次 / 论文 |
|---|---:|---:|
| 原始语义单层 DART | 56.94% / 57.0% | 50.33% / 50.4% |
| DART+Random | 56.38% / 56.8% | 53.13% / 53.4% |
| DART+VTW | 56.33% / 56.4% | 53.35% / 53.3% |

全部为种子 0，已逐组核对覆盖 5,000 题。64 档的 DART+Random 高于原始 DART 2.80 个百分点，低于 DART+VTW 0.22 个百分点。两套数据集的这三种剪枝基线已补齐，评分日志和校验和已归档。

### 同层现象与信息地平线

- MME 第 16 层都保留 60 个视觉 token：DART 1878.732；Random 三种子分别 1893.365、1886.321、1893.463，均值 1891.050。三个随机种子均高于 DART，支持论文“深层随机选择有竞争力”的核心现象。该同层比较走复现代码的列表分支，解读时注明实现语义。
- MME 在第 14/15/16/20 层删除全部视觉 token：1860.155 / 1840.596 / 1880.428 / 1854.004；Full 为 1860.824。第 16 层结果支持任务级信息地平线，但曲线有波动。
- TextVQA 在第 24 层删除全部视觉 token：57.80%；Full 为 58.25%。TextVQA 的 DART+Random 192 为 56.38%，论文为 56.8%。
- MME 第 14 层全删视觉 token 后总分几乎不变，但 2,374 题中 112 题回答变化，其中 54 题由对变错、57 题由错变对。说明总体分数会掩盖样本差异；这只是逐样本研究的动机，尚未证明动态预测优于固定策略。

## 5. 已定位的关键实现问题

此前 MME 192 单独 DART 得 **1753.983**，与论文 1833 差约 79 分。审计发现它走的是混合剪枝的列表路径：剪枝后将 RoPE 位置编号压缩为连续序列。原始 DART 单层实现保留未剪 token 的原位置编号。两者 token 选择相近，但位置编码不同，会改变模型输出。恢复原始 DART 单层语义后重跑得到 **1834.307**；旧 1753.983 **不能再作为论文 DART baseline**。

当前 `llava/model/language_model/modeling_llama_self.py` 通过 `REPRO_LEGACY_DART=1` 恢复单层路径；`repro/run_eval.sh` 的 `dart_original` 启用它。另有未剪枝 `K=None` 修复、解码位置按实际 KV cache 长度计算的修复，以及 `REPRO_SWEEP_METHOD` 同层对照开关。具体 diff 需要保留。

`save_num=167` 的原始 DART 实际通常保留约 164 个视觉 token，32 层平均约 189.75；pivot 邻域选择存在重叠，不能只按名义预算评估。`save_num=29` 的旧路径实际约 28 个，平均约 62.25；64 档原始路径需重新测实际保留数。

## 6. 接下来的优先顺序

1. **统一实际预算：**当前基线已经覆盖两套数据集、三种剪枝方法和两档名义预算。新增方法先记录实际逐层视觉 token 数，已有单种子随机结果在需要检验稳定性时补种子 1 和 2。
2. **记录实际预算与效率：**每层实际视觉 token 数、FLOPs、KV cache、CUDA 时间、端到端时延、TTFT、解码时延、峰值显存。4090 与论文 A6000 的绝对毫秒值不直接比较，报告同一 4090 上的相对变化。比较创新方法时固定实际平均预算。
3. **验证逐样本可改进空间：**在独立开发集扫描候选剪枝层 `L∈{8,12,16,20,24}` 和保留数 `K∈{32,64,192}`，计算离线 Oracle 上限及相对固定策略的收益。Oracle 可用标签做上限分析；真正在线预测器推理时不能使用标签。避免用测试集挑参数后再在同一测试集报告收益。
4. **实现无标签预测器：**利用剪枝前可得、计算开销可控的内部信号预测 `L,K`；与 Full、固定层固定预算、任务级固定策略及 Oracle 比较准确率与净加速。必须评估预测器本身的开销。
5. **扩展评测：**至少补 ScienceQA、POPE；若要宣称完整复现论文，再考虑其余 LLaVA benchmark、Qwen2.5-VL 与其他剪枝方法。

## 7. 运行入口与检查

服务器上：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/information-horizon/env
cd /root/autodl-tmp/information-horizon/code/upstream
bash repro/check_assets.sh
python repro/report_results.py /root/autodl-tmp/information-horizon/results
```

本地代码修改后需同步到服务器，确认两边关键文件哈希一致。已有检查方式：`bash -n repro/*.sh`、`python -m py_compile repro/*.py llava/model/language_model/modeling_llama_self.py`、`git diff --check`。不要在有旧实验的目录中覆盖原始结果。

## 8. 新对话的建议起始语

> 请先阅读 `/Users/webb/Documents/学习/毕业工作/专利/code/work/Information-Horizon/repro/CONTEXT_HANDOFF.zh-CN.md`，并核对 `repro/RESULTS.zh-CN.md`、`repro/run_eval.sh` 与当前服务器状态。LLaVA-1.5-7B 在 MME 和 TextVQA 上的 DART 系列基线已齐。我的目标是研究无标签逐样本预测深层剪枝层位和保留数量。请基于现有基线设计逐样本 Oracle 与效率实验。保留已有代码和结果，不下载大文件到本地。
