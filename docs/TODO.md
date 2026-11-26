# 待办事项清单（TODO）

> 来源：`docs/OPTIMIZATION_PLAN.md`「后期待做清单」+「已知测试盲区」
> 状态：全部**未开始**，暂缓实施，后期再做。
> 优先级按实施成本从低到高排列。

---

## 一、快速可补（1 天内量级）

| # | 任务 | 说明 | 建议起点 | 状态 |
|---|------|------|---------|------|
| T1 | API 加载 LoRA 插件 | `serve_openai_api.py` 加 `--lora_path`，启动时 `apply_lora + load_lora`，一个底座挂多个行为插件 | `scripts/core/lora.py` 已有现成函数，纯接线 | ⬜ 未开始 |
| T2 | INT8 动态量化 | 推理提速 + 体积减半，`torch.ao.quantization.quantize_dynamic` 一行核心 | 新建 `scripts/optimization/quantize.py` | ⬜ 未开始 |
| T3 | Streamlit 聊天 WebUI | 把 SFT 模型包成可交互对话界面，演示效果最直观 | 新建 `scripts/webui.py`，复用 `chat_template` + `generate_step` | ⬜ 未开始 |

---

## 二、中等成本（对齐 minimind 完整实现）

| # | 任务 | 现状差距 | 做法 | 状态 |
|---|------|---------|------|------|
| T4 | Beam Search 解码 | 只有 temperature/top-k/top-p 贪心与采样 | `code_generator.py` 加 beam 维度展开 | ⬜ 未开始 |
| T5 | YaRN/NTK 长度外推 | RoPE 有，但超过预生成长度即失效 | RoPE 频率缩放公式 | ⬜ 未开始 |
| T6 | MQA / MLA | 只有 GQA | MQA=1 个 KV 头的 GQA 特例，改动极小；MLA 较复杂 | ⬜ 未开始 |
| T7 | PagedAttention 式缓存 | 教学版预分配连续张量 | 分页块管理，参考 vLLM 论文 | ⬜ 未开始 |

---

## 三、大工程（当初明确排除，暂不实施）

| # | 任务 | 排除原因 | 状态 |
|---|------|---------|------|
| T8 | MoE（混合专家） | 路由+专家并行，demo 规模收益小 | ⬜ 排除 |
| T9 | GRPO / PPO 强化学习对齐 | DPO 已覆盖对齐主线；PPO 需 4 模型在线，重且不稳 | ⬜ 排除 |
| T10 | Agent / 工具调用 | 超出"LLM 本体教学"范围 | ⬜ 排除 |
| T11 | 知识蒸馏 | 需要教师模型 | ⬜ 排除 |
| T12 | 多机分布式训练 | 保持零依赖单机可跑 | ⬜ 排除 |
| T13 | vLLM / ollama / llama.cpp 部署导出 | 引入外部重依赖，破坏零依赖原则 | ⬜ 排除 |
| T14 | 真实规模指令数据 | demo 仅 400 条重复语料，真实效果需更大更多样的 SFT/DPO 数据 | ⬜ 排除 |

---

## 四、已知测试盲区（动相关代码前建议先补验证）

| # | 盲区 | 风险 | 补验证做法 | 状态 |
|---|------|------|-----------|------|
| T15 | `serve_openai_api.py` 的 `--chat_template` 多轮链路只做了语法检查，未起服务实测 | API 返回的 prompt 格式可能错，多轮历史可能没进模板 | 起服务后用 curl/requests 发带历史的 messages 实测；顺带补 `messages_to_prompt` 单元测试 | ⬜ 未开始 |
| T16 | GQA / SwiGLU / SDPA / DPO / LoRA 验证均为一次性脚本，未固化进 `test_all.py` | 改 `attention.py`/`transformer.py` 时回归只能兜住"SDPA 权重为 None"，架构回归靠人工记忆 | 把下列断言固化为测试：GQA n_kv_heads=nhead 等价 MHA、SDPA 与手写输出差 <1e-5、LoRA merge 前后输出一致、DPO margin 训练后 >0 | ⬜ 未开始 |
| T17 | bug 修复（调度器 clamp、PE 跳过加载）只验证了正确路径，无负路径回归用例 | 将来重构可能悄悄退化回老 bug | 用例：调度器步数超 total_steps 2 倍后 lr 仍 >= min_lr；checkpoint 的 pe 形状不一致时加载不报错 | ⬜ 未开始 |
| T18 | SFT/LoRA demo 生成质量弱（输出 `.println("invalid")` 类片段） | 数据问题非代码 bug：SFT 语料仅 400 条重复样本 | 换更大更多样的指令数据重训；代码侧无需修改 | ⬜ 未开始 |

---

## 五、已完成阶段（供回顾）

P1–P10 已全部完成并提交：

- P1 KV Cache 集成 / Top-K·Top-P 采样 / RMSNorm / RoPE
- P2 DecoderOnlyTransformer + 权重绑定 + 双架构 Pipeline
- P3 Pipeline.load_checkpoint / save_model + Trainer 双架构分发
- P4 OpenAI 兼容 API（流式 SSE）+ HF 格式模型转换
- P5 SemanticCache（n-gram 向量 + 余弦相似度）双级缓存
- P6 BPE 分词器
- P7 真实数据管线 + 预训练闭环
- P8 SFT 指令微调 + Chat Template + 真多轮 API
- P9 LoRA 微调（apply / load / merge）
- P10 架构补强（GQA / SwiGLU / SDPA）+ DPO 对齐训练

---

> 文档位置：`docs/TODO.md`  
> 参考文档：`docs/OPTIMIZATION_PLAN.md`