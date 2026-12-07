# mini-infer

在 8 核 CPU 上研究 Qwen2.5-0.5B 的 GPTQ 量化与 C++ 推理优化。

当前阶段先建立可复现的 PyTorch 基线，后续不依赖 Python 运行时完成模型前向。

## 环境

```bash
python3 -m venv .venv
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

当前网络下 Hugging Face 官方站不可达，下载脚本默认使用 `hf-mirror.com`。模型 ID、
revision 和文件内容与官方仓库一致；也可以显式传入 `--endpoint https://huggingface.co`。

```bash
.venv/bin/python scripts/download_model.py
```

## 基线 benchmark

脚本直接调用模型前向，不使用 `generate()`，因此 TTFT（首 token 延迟）、prefill 和
decode 吞吐可以分开观察。默认将进程绑定到 8 个物理核对应的 8 个逻辑 CPU。

```bash
mkdir -p benchmark-results
.venv/bin/python benchmarks/benchmark_qwen.py --dtype bfloat16 \
  --output benchmark-results/qwen05-bf16.json
.venv/bin/python benchmarks/benchmark_qwen.py --dtype float32 \
  --output benchmark-results/qwen05-fp32.json
```

## 2026-12-06 基线

环境：AMD Ryzen 7 H 255（8 核 16 线程）、7.4 GiB RAM、WSL2、8 线程绑定到
`0,2,4,6,8,10,12,14`。输入为 128 token，生成 64 token，3 次试验取中位数。

| 指标 | BF16 | FP32 |
| --- | ---: | ---: |
| TTFT | 0.496 s | 1.391 s |
| Prefill | 258.3 token/s | 92.0 token/s |
| Decode | 4.98 token/s | 3.44 token/s |
| Decode p50 | 193.7 ms/token | 283.9 ms/token |
| 峰值 RSS | 1.40 GiB | 3.19 GiB |

benchmark 使用重复文本构造固定长度输入，只用于性能和数值路径对照，不能用来评价
模型回答质量。

## 最小 C++ 推理引擎

`build/mini_infer` 是不依赖 Transformers 和 libtorch 的 CPU 推理程序。Python
脚本只使用 `tokenizers` 完成文本和 token id 的转换，模型前向、KV cache 和 greedy
decode 全部由 C++ 执行。

当前实现刻意保持简单：

- 直接 mmap 单文件 BF16 safetensors，不复制整份权重。
- `gptq_quantize_noop()` 原样保留权重，接口已经留作后续 int4 替换点。
- `linear_naive()` 使用朴素三重循环计算矩阵乘法，只按输出元素做 OpenMP 并行。
- 实现 RMSNorm、Qwen2 RoPE、GQA、因果 attention、SwiGLU MLP 和逐 token KV cache。
- activation 和 attention 使用 FP32；权重保持 BF16，在每个 dot product 中转换。
- 暂不做 batched prefill、采样、sliding-window attention 或 BF16 rounding。

构建和算子自测：

```bash
make -j8
make test
```

从文本运行：

```bash
.venv/bin/python scripts/run_cpp.py \
  --prompt "你好，用一句话介绍你自己。" \
  --max-new-tokens 8 \
  --threads 8
```

脚本会按 Qwen chat template 加入 special tokens，调用 C++ 可执行文件，再解码生成
结果。也可以直接传 token ids：

```bash
./build/mini_infer \
  --prompt-ids 151644,8948,198 \
  --max-new-tokens 4 \
  --max-seq-len 64 \
  --threads 8
```

2026-12-07 的首次正确性对照使用 30 token prompt：

| 检查项 | 结果 |
| --- | --- |
| 首 token top-5 | 与 PyTorch BF16 完全一致 |
| 首 token logits 最大绝对误差 | 0.409 |
| 首 token logits 平均绝对误差 | 0.061 |
| 连续 greedy decode 6 token | 与 PyTorch 完全一致 |

这不是量化质量结论。no-op 量化只是让算子和 KV cache 路径先跑通，下一阶段替换
`QuantizedWeight` 的存储和 `linear_naive()` 后，再重新建立输出一致率、困惑度和
性能基线。

## 实施顺序

1. 固化 Python 基线：FP32/BF16、prompt 128/512、decode 64 token，记录中位数和 p90。
2. 建立质量基线：固定 prompts、top-1/top-5 token 一致率、文本样例和困惑度。
3. 实现 C++ BF16/FP32 正确性版本：safetensors、Tokenizer、Qwen2 图、KV cache。
4. 优化 FP32/BF16：Roofline 分析、oneDNN/OpenBLAS、融合 RMSNorm/RoPE/SwiGLU。
5. Python 离线 GPTQ：校准集、逐层 Hessian、4-bit pack、scale/zero-point 导出。
6. C++ GPTQ：先做通用反量化 GEMM，再做 AVX2 和 AVX-512 VNNI fused GEMV。
7. 分离 decode 与 prefill kernel，加入线程池、内存分配器、profiling 和回归门槛。

每一步都以 Python 基线为数值参照，不把“能生成文字”当成正确性证明。
