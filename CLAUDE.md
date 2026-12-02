# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

An educational Python project that implements a Transformer-based LLM code generation demo system from scratch. It simulates every step of a large language model — tokenization, embedding, Transformer encoder-decoder inference, autoregressive code generation, post-processing, and KV caching. All code is in Chinese-documented with Chinese comments.

## Commands

```bash
# Install dependencies
pip install torch numpy matplotlib seaborn

# Run the interactive demo (6 modes: basic, sampling, cache, multi-sample, visualization, interactive)
python scripts/main.py

# Run all tests (8 module tests + math verification)
python scripts/tests/test_all.py

# Verify math foundation documentation
python scripts/tests/verify_math.py

# Minimal API usage
python -c "from scripts.pipeline import CodeGenerationPipeline; p = CodeGenerationPipeline(preset='small'); print(p.generate('public class Hello')['processed_code'])"
```

Tests use raw `try/except` assertions (no pytest/unittest framework) and output pass/fail for each module.

## Architecture

The system is modular with clear separation of concerns, following this data flow:

```
User prompt → GenerationCache (check) → SimpleTokenizer (encode)
  → TransformerModel (encoder-decoder w/ KV cache) → Temperature sampling
  → SimplePostProcessor (format + imports) → GenerationCache (store) → output
```

### Module Map

| Layer | File | Responsibility |
|-------|------|----------------|
| **Entry** | `scripts/main.py` | Interactive CLI with 6 demo modes |
| **Pipeline** | `scripts/pipeline.py` | End-to-end orchestration: cache → tokenize → generate → post-process → cache update |
| **Tokenizer** | `scripts/core/tokenizer.py` | Regex-based Java code tokenizer; builds vocab with caching |
| **Attention** | `scripts/core/attention.py` | Multi-head attention (Q/K/V projections, scaled dot-product, masking) + sinusoidal positional encoding |
| **Transformer** | `scripts/core/transformer.py` | Full encoder-decoder with step-by-step inference, KV cache integration |
| **Generator** | `scripts/generation/code_generator.py` | Autoregressive generation (temperature, top-k, top-p sampling) + post-processor (bracket matching, formatting) |
| **Result Cache** | `scripts/optimization/cache.py` | OrderedDict/LRU-based cache with exact (MD5) and semantic matching |
| **KV Cache** | `scripts/optimization/kv_cache.py` | Pre-allocated cache tensors for O(n) decoder inference |
| **Config** | `scripts/config/presets.py` | Three presets (`tiny`/`small`/`medium`) via `get_preset_config()` |
| **Logger** | `scripts/utils/logger.py` | `DualOutputLogger` — mirrors stdout to timestamped log files in `scripts/logs/` |
| **Visualizer** | `scripts/utils/visualizer.py` | Matplotlib/seaborn plots for attention weights, generation traces, probability distributions |
| **Training** | `scripts/optional/training/trainer.py` | Optional training loop: CrossEntropyLoss, AdamW, warmup-linear scheduler, checkpointing |

### Preset System

Three configurations hiding all underlying parameters:

| Preset | Vocab | d_model | Heads | Encoder/Decoder Layers | Cache | ~Parameters |
|--------|-------|---------|-------|----------------------|-------|-------------|
| tiny | 500 | 64 | 4 | 1/1 | 20 | 50K |
| small | 1000 | 128 | 8 | 2/2 | 50 | 200K |
| medium | 2000 | 256 | 8 | 4/4 | 100 | 800K |

### Key Design Patterns

- **Preset-first configuration**: Users pick a preset string; internals are abstracted via `get_preset_config()`.
- **Step-by-step inference**: `TransformerModel` exposes a `step()` method for one decoder token at a time, enabling KV cache injection between steps.
- **Cache-aspect oriented**: Generation is always routed through `GenerationCache` (LRU) which delegates to the model on miss and stores results on hit. Semantic matching uses token-level overlap, not just exact string match.
- **Device-agnostic**: Pipeline accepts `device='cuda'` for GPU acceleration.
- **Logging context manager**: `logging_context()` wraps any block with simultaneous console + file logging; log files are date-stamped in `scripts/logs/`.

### Key Conventions

- All docstrings and comments are in **Chinese** — this is a teaching project for Chinese-speaking learners.
- No build system required — run directly with `python`. No `venv` in VCS.
- No CI/CD or linter configuration present.
- Testing uses simple scripts (no pytest/unittest framework).
- Code is single-file-per-concept — each module is self-contained and readable as a standalone reference.

## 验证分层（声称完成前必须执行）

- 改核心模块（`transformer.py` / `attention.py` / `tokenizer.py` / `generator.py` / `pipeline.py` 等）→ 必须运行 `python scripts/tests/test_all.py` 且全部通过；改动涉及数学推导（attention / positional encoding / loss）时另跑 `python scripts/tests/verify_math.py`。
- 改文档、注释、README → 免测，通读检查即可。
- 无法运行验证（如本机未装 torch、无 CUDA 环境）→ 明确声明「未验证」及原因，不得声称通过。
- 测试失败时如实报告；禁止通过删测试、改断言让测试「变绿」。

## 改动范围控制

- 只改当前任务相关文件；发现无关问题（bug、坏味道、过期依赖）只提醒，不动手。
- 不做任务未要求的顺手重构：重命名、移动文件、升级依赖一律先问。
- 提交前自查 `git diff`：与任务无关的改动必须能说明理由，说不出就还原。

## 单文件单概念（本项目核心约定）

- 新功能 = 新建独立模块文件，保持「一个文件讲清一个概念、可独立阅读」；不往现有模块里塞新职责。
- 仅当改动是对该文件已有概念的修正/完善时才原地修改；跨概念复用通过 import，不复制粘贴逻辑。
- 新增模块后须同步更新 CLAUDE.md 的 Module Map 表。

## 产物与大文件红线

- `checkpoints/*.pt`、`__pycache__/`、`scripts/logs/` 等产物已被 .gitignore 忽略，勿用 `-f` 强行加入；确需分享某个 checkpoint 时先征得用户确认。
- 新增任何 >10MB 的文件前先说明用途并经确认。

## Git 提交约定

- 沿用仓库既有风格（见 `git log`）：subject = 主题 + 冒号，正文按功能点编号；不使用 Conventional Commits 前缀。
- 仅在用户明确要求时提交；「提交」不含 push，推送需用户另行明确指示。
- 破坏性操作（reset --hard、force push、删分支）必须先经用户确认。

## 适用范围与优先级

- 本文件与用户全局规范（~/.config/opencode/AGENTS.md）叠加生效；冲突时倾向遵循本文件（更靠近代码）。
- 用户对话中的明确指示优先级最高。
