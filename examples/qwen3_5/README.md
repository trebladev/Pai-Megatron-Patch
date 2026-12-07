# Qwen3.5 Dense 文本训练

4B 和 27B 使用同一入口，层数、GDN 头数、词表大小、RoPE 和 embedding 共享设置来自 HF 的 `config.json`。训练范围为语言主干与 LM head。视觉、MTP、独立样本 packing 和 context parallel 不在此入口的支持范围内。

从仓库根目录运行。使用仓库锁定的 Megatron-LM-250908、与 PyTorch 匹配的 Transformer Engine、einops 和 FLA。验证环境使用 PyTorch 2.7.1+cu128 与 fla-core/flash-linear-attention 0.3.2。缺少 causal-conv1d 时会使用 PyTorch depthwise convolution。设置 `MODEL` 为本地官方 checkpoint 目录，包含 config、tokenizer 和 safetensors。

```bash
git submodule update --init backends/megatron/Megatron-LM-250908
export PYTHONPATH="$PWD:$PWD/backends/megatron/Megatron-LM-250908:${PYTHONPATH:-}"
export MODEL=/path/to/Qwen3.5-4B
torchrun --standalone --nproc-per-node=1 examples/qwen3_5/pretrain.py \
  --qwen35-config "$MODEL" --qwen35-hf-weights "$MODEL" \
  --dataset MMAP --train-mode pretrain --data-path /path/to/text_document \
  --split 98,2,0 --seq-length 128 --max-padding-length 128 \
  --micro-batch-size 1 --global-batch-size 1 --train-iters 5 --lr 1e-5 \
  --bf16 --no-gradient-accumulation-fusion --no-rope-fusion \
  --attention-backend unfused --no-masked-softmax-fusion \
  --save /path/to/mcore --save-interval 5 --ckpt-format torch_dist
```

从随机初始化训练时省略 `--qwen35-hf-weights`。恢复训练时将该选项替换为 `--load /path/to/mcore`。索引数据须使用目标 tokenizer 编码。验证正式入口时可以将 `--data-path /path/to/text_document` 替换为 `--mock-data`。

## 数值验证

在支持 Qwen3.5 的 Transformers 环境生成参考值（验证使用 5.19.0），再在训练环境运行第二条命令。两个命令使用相同的 32 个 token。显存统计包含 BF16 模型、激活、梯度和一次无动量 SGD 更新。27B 的完整单卡 Adam 训练需要额外的优化器状态和主权重显存。

```bash
python examples/qwen3_5/reference_logits.py "$MODEL" /tmp/reference.pt
torchrun --standalone --nproc-per-node=1 examples/qwen3_5/smoke_test.py \
  "$MODEL" --weights "$MODEL" --reference /tmp/reference.pt
```

## 从训练 checkpoint 导出 HF 文本模型

使用一个能容纳模型权重的 GPU，传入具体 iteration 目录与新的输出路径。导出产物可通过支持 Qwen3.5 的 Transformers 的 `AutoModelForCausalLM.from_pretrained` 加载。对于本地可信的 Megatron 训练 checkpoint，PyTorch 2.6+ 与该版本 Megatron 的组合需要允许读取其 pickle 训练元数据。

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=true torchrun --standalone --nproc-per-node=1 \
  examples/qwen3_5/export_hf.py "$MODEL" /path/to/mcore/iter_0000005 /path/to/hf-text
```
