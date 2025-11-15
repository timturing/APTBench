# eval_ppl.py 快速开始指南

## 文件完成情况

✅ **eval_ppl.py** - 完整实现（1279 行，23 个函数）

## 核心功能

### 1. PPL 评测模式
计算每个选项的困惑度，选择 PPL 最小的选项作为预测。

**支持的后端：**
- HuggingFace Transformers
- vLLM
- SGLang API

### 2. 生成式预测模式
生成式预测，与 predict.py 类似。

## 快速命令

### 使用 SGLang 进行 PPL 评测
```bash
python code/eval_ppl.py \
  --dataset deepresearch \
  --task openend_plan_en \
  --model http://localhost:30000 \
  --backend sglang \
  --eval_mode ppl
```

### 使用 HuggingFace 进行 PPL 评测
```bash
python code/eval_ppl.py \
  --dataset deepresearch \
  --task openend_plan_en \
  --model /path/to/model \
  --backend hf \
  --eval_mode ppl
```

### 使用 vLLM 进行 PPL 评测
```bash
python code/eval_ppl.py \
  --dataset deepresearch \
  --task openend_plan_en \
  --model /path/to/model \
  --backend vllm \
  --eval_mode ppl \
  --tensor_parallel_size 2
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

## 主要参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `--eval_mode` | 评测模式 | `ppl` 或 `pred` |
| `--backend` | 推理后端 | `hf`, `vllm`, `sglang` |
| `--dataset` | 数据集 | `deepresearch`, `env_setup` |
| `--task` | 任务 | `openend_plan_en`, `plan_zh` |
| `--model` | 模型路径或 URL | `/path/to/model` 或 `http://...` |
| `--batch_size` | 批量大小 | `32`, `64` |
| `--eval` | 计算最终分数 | 添加此标志 |

## 输出文件

结果保存在 `results/` 或 `results-randomized/` 目录下：
- 文件名格式：`{dataset}_{task}_{model_name}.jsonl`
- 每行是一个 JSON 对象，包含预测结果和评分

## 支持的任务

### PPL 评测任务
- `('deepresearch', 'openend_plan_en')`
- `('deepresearch', 'openend_citation_en')`
- `('deepresearch', 'openend_citation_zh')`

### 生成式预测任务
- `('env_setup', 'plan')`
- `('env_setup', 'action')`
- `('env_setup', 'error')`
- `('deepresearch', 'plan_zh')`
- `('deepresearch', 'plan_en')`
- `('deepresearch', 'summ_ans_zh')`
- `('deepresearch', 'summ_ans_en')`
- `('deepresearch', 'openend_plan_en')`
- `('deepresearch', 'openend_citation_en')`
- `('deepresearch', 'openend_citation_zh')`
- `('issue_fix', 'plan')`
- `('issue_fix', 'action')`
- `('issue_fix', 'error')`

## 添加新任务

在 `PPL_TASK_CONFIG` 中添加新任务：

```python
PPL_TASK_CONFIG = {
    ("dataset", "task"): {
        "template": "Your template with {placeholder}",
        "prompt_fields": {"placeholder": "data_key"},
        "option_strategy_key": "options",
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    }
}
```

## 常见问题

**Q: 如何使用本地模型？**
A: 使用 `--backend hf` 并指定本地模型路径：
```bash
python code/eval_ppl.py --model /path/to/model --backend hf --eval_mode ppl
```

**Q: 如何加速评测？**
A: 使用批量处理和多 GPU：
```bash
python code/eval_ppl.py --batch_size 64 --tensor_parallel_size 4
```

**Q: 如何继续之前的评测？**
A: 脚本会自动检查已处理的数据，只处理新数据。

