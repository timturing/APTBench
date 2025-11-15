# eval_ppl.py 使用指南

## 概述

`eval_ppl.py` 是一个完整的 PPL（困惑度）评测框架，支持多种后端和评测模式。

## 主要功能

### 1. PPL 评测模式 (`--eval_mode ppl`)
- 计算每个选项的困惑度（PPL）
- 选择 PPL 最小的选项作为预测
- 支持三种后端：HuggingFace、vLLM、SGLang

### 2. 生成式预测模式 (`--eval_mode pred`)
- 生成式预测（与 predict.py 类似）
- 支持单样本和批量处理

## 核心组件

### PPL 计算函数
- `query_sglang_ppl()` - 通过 SGLang API 计算 PPL
- `query_hf_ppl()` - 使用 HuggingFace 计算 PPL
- `query_vllm_ppl()` - 使用 vLLM 计算 PPL

### 评测函数
- `eval_ppl_single()` - 计算单个数据项的 PPL
- `eval_ppl()` - 主评测循环

### 配置
- `PPL_TASK_CONFIG` - PPL 评测任务配置
- `TASK_CONFIG` - 生成式预测任务配置

## 使用示例

### PPL 评测（SGLang 后端）
```bash
python code/eval_ppl.py \
  --dataset deepresearch \
  --task openend_plan_en \
  --model http://localhost:30000 \
  --backend sglang \
  --eval_mode ppl
```

### PPL 评测（HuggingFace 后端）
```bash
python code/eval_ppl.py \
  --dataset deepresearch \
  --task openend_plan_en \
  --model /path/to/model \
  --backend hf \
  --eval_mode ppl
```

### 生成式预测（批量模式）
```bash
python code/eval_ppl.py \
  --dataset deepresearch \
  --task openend_plan_en \
  --model /path/to/model \
  --backend hf \
  --eval_mode pred \
  --batch_size 32
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset` | deepresearch | 数据集名称 |
| `--task` | openend_plan_en | 任务名称 |
| `--model` | Qwen3-1.7B-Base | 模型名称或路径 |
| `--backend` | sglang | 推理后端：hf/vllm/sglang |
| `--eval_mode` | ppl | 评测模式：ppl/pred |
| `--batch_size` | None | 批量大小 |
| `--tensor_parallel_size` | 2 | vLLM 张量并行大小 |
| `--no_use_batch` | False | 禁用批量处理 |
| `--eval` | False | 是否计算最终分数 |

## 输出格式

### PPL 模式输出
```json
{
  "uuid": "...",
  "pred": "A",
  "ppls": [0.5, 0.8, 1.2],
  "pred_options": ["A", "B", "C"],
  "judge": true,
  "answer": "A",
  ...
}
```

### 生成式模式输出
```json
{
  "uuid": "...",
  "output": "generated text",
  "pred": "extracted answer",
  "judge": true,
  ...
}
```

## 配置任务

要添加新的 PPL 评测任务，在 `PPL_TASK_CONFIG` 中添加：

```python
PPL_TASK_CONFIG = {
    ("dataset_name", "task_name"): {
        "template": "Your prompt template with {placeholder}",
        "prompt_fields": {"placeholder": "data_key"},
        "option_strategy_key": "options",
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    }
}
```

