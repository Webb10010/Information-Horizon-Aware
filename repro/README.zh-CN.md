# Information-Horizon：LLaVA-1.5-7B 最小复现

此目录是对作者仓库的独立复现入口。原仓库固定在提交 `75909b2936a13d7214e83514f0bc0cb9cc91139e`。本地仅保存代码，不保存权重或评测图像；服务器目录为 `/root/autodl-tmp/information-horizon`。

作者当前公开仓库的 README 仅给出 LLaVA 实验入口；这里先准备论文的 LLaVA-1.5-7B 复现。论文中的 Qwen2.5-VL-7B 结果尚未在本目录复现，也未下载其 7B 权重。

2026-11-27 的 4090 实跑结果、论文数值差和研究边界记录在 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)。

为复现图 1 的“同层 DART 对比随机”，在 `modeling_llama_self.py` 中增加了**仅由 `REPRO_SWEEP_METHOD` 激活**的选择分支。默认不设置此变量时，作者原有的浅层 DART、深层随机逻辑保持原样。运行记录须保留这一改动的 diff。

作者公开仓库把整数层号分支用于计算视觉 token 信息；当前用于混合剪枝的列表路径会在剪枝后压缩位置编号，不等价于原始 DART 的单层语义。`REPRO_LEGACY_DART=1` 恢复原始 DART 的 token 选择和原始位置编号。复现 Table 2 的单独 DART 行时必须使用 `dart_original`；`dart` 只用于本仓库两阶段列表路径的历史结果和局部对照。

4090 实跑时还发现并修复了两个运行错误：未剪枝基线原来会在 `forward` 中引用未定义的 `K`；DART 实际保留数量可能与请求数量相差几个 token，解码阶段按请求数量推算 RoPE 位置会导致 CUDA 索引越界。现在未剪枝时设 `K=None`，剪枝后的解码位置按该层实际 KV cache 长度计算。这两项是运行修复，不属于论文方法本身；比较论文数字时需保留相应 diff。

## 当前准备状态

- LLaVA-1.5-7B 权重：服务器 `models/llava-v1.5-7b`，来源 ModelScope `huangjianuo/llava-v1.5-7b` 镜像；另备 CLIP 视觉编码器 `models/clip-vit-large-patch14-336`。服务器离线加载路径由 `prepare_model_paths.py` 写入权重目录的配置，需在 GPU 启动后做加载验证。
- MME：数据独立放在服务器 `data/MME`，通过符号链接接入作者仓库。问题文件与 LLaVA 官方 `eval.zip` 中的文件 SHA-256 完全一致：`9f67707cb72d2a71df955d0dce84337f2f22eafe2ed473ca3e148c187ac360c5`。图片与问答压缩包来自 ModelScope `OpenGVLab/InternVL` 仓库中的 `MME_Benchmark_release_version.zip`，SHA-256 为 `e9bf2f535d4f12975765f73f7cb49895c87bb16bbf84a14fbc6603f969d2ab05`；解压后执行 `python repro/prepare_mme_layout.py /root/autodl-tmp/information-horizon/data/MME`，使图像路径与 LLaVA 问题文件匹配。
- TextVQA：官方验证集标注 `TextVQA_0.5.1_val.json`、包含 OCR 提示的 LLaVA 问题文件，以及官方 `train_val_images.zip` 中的图像已放在服务器 `data/textvqa`。问题文件 SHA-256 为 `9f60db6fb89e369263ed676dc26b48d00d4a462e73f0930c09d23394e9dcf3a3`。本地代码目录没有这些数据。
- CUDA 环境：服务器 `env/` 已安装 Python 3.10、PyTorch 2.1.2+cu121、Transformers 4.37.2、FlashAttention 2.5.9.post1；无卡模式下已通过导入检查，尚未执行 GPU 加载。FlashAttention 在无卡模式下以 `TORCH_CUDA_ARCH_LIST=8.9` 编译，面向 RTX 4090；如果后来使用其他架构 GPU，应在该 GPU 可用时重装 FlashAttention。拿到 GPU 后执行 `source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/information-horizon/env`，先运行 `bash repro/check_assets.sh`，再跑未剪枝基线。如果环境需要重建，可运行 `bash repro/setup_env.sh`。

## 有卡后的运行顺序

在作者仓库根目录，先检查 `repro/config.env` 路径，再执行：

```bash
bash repro/check_assets.sh
bash repro/run_eval.sh mme baseline 192 0
bash repro/run_eval.sh mme dart_original 192 0
bash repro/run_eval.sh mme dart_random 192 0
bash repro/run_eval.sh mme dart_vtw 192 0
# 核心现象：在同一层保留 60 个视觉 token
bash repro/run_eval.sh mme sweep_dart 60 0 16
bash repro/run_eval.sh mme sweep_random 60 0 16
# 直接检验 information horizon：在第 K 层删除全部视觉 token
bash repro/run_eval.sh mme sweep_vtw 60 0 16
```

`baseline` 的预算数字仅用于统一命名，它不进行剪枝。上述脚本不覆盖已有答案。TextVQA 数据就绪后，将 `mme` 改为 `textvqa`。随机剪枝至少测试种子 `0,1,2`；两种预算分别为逐层平均约 192 和 64 个视觉 token。

所有结果可用 `python repro/report_results.py /root/autodl-tmp/information-horizon/results` 从 `score.log` 汇总。`compare_answers.py` 可比较两个 `answers.jsonl` 的回答变化；`compare_mme_correctness.py` 可比较两个已完成 MME 条件的逐题对错变化。`run_resume_20261127.sh` 和 `run_horizon_20261127.sh` 是本次实跑的续跑脚本，包含服务器绝对路径，复用前应按新环境修改。

注意名义预算与实际预算可能不同：当前 DART 的 `save_num=167` 实际保留 164 个视觉 token，单阶段平均约 189.75 而非 192；`save_num=29` 实际保留 28 个，平均约 62.25 而非 64。同层比较的 `save_num=60` 实际保留 60 个。报告性能时同时注明配置值和实际值。

MME 192 的原始 DART 补跑结果为 1834.307，论文为 1833。此前的 1753.983 来自列表路径，不作为论文单独 DART 的复现结果。

MME 预测后由 `run_eval.sh` 调用 `repro/mme_eval/` 下的转换与评分脚本。两份脚本从同一工作区的 AdaptInfer 代码副本拷贝，源头为 LLaVA/MME 评测流程；在论文正式对比中，还应核对它们与所采用的官方评测版本一致。作者全量脚本中的固定路径 `/Information-Horizon` 不适用于当前服务器。

## 复现口径

- 原模型目标：MME 1862、TextVQA 58.3%。先对齐完整模型，再讨论剪枝结果。
- 所有方法使用相同数据、提示模板、评测脚本、权重与平均 token 预算。
- 记录 commit、GPU 型号、依赖版本、种子、原始答案、准确率与实际延迟。
- 作者的信息计算脚本 `scripts/v1_5/cal_info/mme.sh` 默认以 `SIZE=2` 的网格窗口计算，并遍历 31 层，成本很高；在弄清窗口粒度前不要将其输出称为严格的单 token 信息量。

