# 模型权重来源与核验

- 模型：LLaVA-1.5-7B；作者评测脚本中的模型路径为 `/llava-v1.5-7b/`。
- 本次服务器权重来源：ModelScope 镜像 `huangjianuo/llava-v1.5-7b`，下载于 2026-11-26；保存在 `/root/autodl-tmp/information-horizon/models/llava-v1.5-7b`。
- 主要文件：`pytorch_model-00001-of-00002.bin`（9,976,634,558 字节）、`pytorch_model-00002-of-00002.bin`（3,542,276,251 字节）、`mm_projector.bin`、配置与 tokenizer 文件。
- 已完成静态文件大小检查；无卡模式下尚未加载模型，也未与 Hugging Face 官方原始权重逐文件比对哈希。拿到 GPU 后先核对未剪枝 MME 1862、TextVQA 58.3%，再进行剪枝对比。
- 视觉编码器：`openai-mirror/clip-vit-large-patch14-336` 的 ModelScope 镜像，保存在服务器 `models/clip-vit-large-patch14-336`。LLaVA 原始 `config.json` 引用 `openai/clip-vit-large-patch14-336`；服务器无法直连 Hugging Face，因此执行 `repro/prepare_model_paths.py` 将这一项改为本地目录，并留存 `config.original.json`。
- 两套权重的 SHA-256 清单分别保存在 `llava_sha256.txt` 和 `clip_sha256.txt`。新实例上已用前者对两个 LLaVA 分片、投影器及原始配置执行 `sha256sum -c`，全部通过；后者记录当前 CLIP 镜像文件的校验值。

