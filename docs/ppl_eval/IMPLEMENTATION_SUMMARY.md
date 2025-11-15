# eval_ppl.py 实现总结

## 完成的工作

我已经完成了 `eval_ppl.py` 的全面实现，将其从一个框架转变为一个完整的、可用的 PPL 评测脚本。

## 主要改进

### 1. 添加了 PPL 计算函数
- **`query_sglang_ppl()`** - 通过 SGLang API 计算 PPL
  - 获取 prompt token 长度
  - 调用 API 获取 logprobs
  - 计算困惑度值
  
- **`query_hf_ppl()`** - 使用 HuggingFace 计算 PPL
  - 加载模型和 tokenizer
  - 计算完整 prompt 的损失
  - 返回困惑度值
  
- **`query_vllm_ppl()`** - 使用 vLLM 计算 PPL
  - 使用 vLLM 的 generate 接口
  - 提取 logprobs
  - 计算困惑度值

### 2. 添加了生成式推理函数
- **`query_hf()`** 和 **`query_hf_batch()`** - HuggingFace 推理
- **`query_vllm()`** 和 **`query_vllm_batch()`** - vLLM 推理

### 3. 完善了核心评测函数
- **`eval_ppl_single()`** - 计算单个数据项的 PPL
  - 构建 prompt
  - 对每个选项计算 PPL
  - 选择 PPL 最小的选项
  - 与真实答案比较
  
- **`eval_ppl()`** - 主评测循环
  - 遍历所有数据
  - 调用 eval_ppl_single
  - 输出结果到文件

### 4. 增强了主函数
- 添加 `--eval_mode` 参数支持 PPL 和生成式两种模式
- 为 PPL 模式实现了完整的后端初始化
  - HuggingFace 后端
  - vLLM 后端
  - SGLang 后端
- 修复了配置引用（PPL_TASK_CONFIG vs TASK_CONFIG）
- 实现了条件执行逻辑

### 5. 配置系统
- **`PPL_TASK_CONFIG`** - PPL 评测任务配置
  - 包含 3 个 deepresearch 任务
  - 每个任务定义了 template、prompt_fields、option_strategy_key、answer_key、judge_logic
  
- **`TASK_CONFIG`** - 生成式预测任务配置
  - 包含多个任务配置
  - 支持不同的提取函数和判断逻辑

## 文件结构

```
eval_ppl.py (1280 行)
├── 导入和全局配置 (行 1-35)
├── 工具函数 (行 37-165)
│   ├── escape_without_chinese()
│   ├── generate_comb()
│   ├── load_prompt_template()
│   └── truncate_prompt()
├── 推理函数 (行 169-378)
│   ├── query_hf() / query_hf_batch()
│   ├── query_vllm() / query_vllm_batch()
│   └── query_sglang() / query_sglang_single() / query_sglang_batch()
├── PPL 计算函数 (行 381-519)
│   ├── query_sglang_ppl()
│   ├── query_hf_ppl()
│   └── query_vllm_ppl()
├── 答案提取函数 (行 520-545)
├── 任务配置 (行 547-728)
│   ├── PPL_TASK_CONFIG
│   └── TASK_CONFIG
├── 评测函数 (行 730-913)
│   ├── get_pred()
│   ├── eval_ppl_single()
│   ├── eval_ppl()
│   └── get_pred_batch()
└── 主函数 (行 1045-1280)
```

## 使用方式

### PPL 评测
```bash
python code/eval_ppl.py \
  --dataset deepresearch \
  --task openend_plan_en \
  --model /path/to/model \
  --backend hf \
  --eval_mode ppl
```

### 生成式预测
```bash
python code/eval_ppl.py \
  --dataset deepresearch \
  --task openend_plan_en \
  --model /path/to/model \
  --backend hf \
  --eval_mode pred
```

## 关键特性

✅ 支持三种后端（HF、vLLM、SGLang）
✅ 支持两种评测模式（PPL、生成式）
✅ 完整的错误处理和日志输出
✅ 支持批量处理和单样本处理
✅ 缓存机制避免重复处理
✅ 灵活的任务配置系统
✅ 支持 Prompt 随机化

## 下一步

用户可以：
1. 根据需要修改 PPL_TASK_CONFIG 中的任务配置
2. 添加新的任务配置
3. 自定义答案提取函数
4. 调整推理参数（temperature、max_tokens 等）

