# PPL 评测配置总结

## 任务统计

- **总任务数**: 17
- **支持 PPL 评测**: 13 个任务（有 `choices` 或 `option_strategy` 字段）
- **仅支持生成式预测**: 4 个任务（无选项字段）

## 支持 PPL 评测的任务 (13 个)

### deepresearch (7 个)
1. **openend_plan_en** - 使用 `option_strategy` 字段
2. **openend_citation_en** - 使用 `choices` 字段（字符串格式）
3. **openend_citation_zh** - 使用 `choices` 字段（字符串格式）
4. **openend_quality_en** - 使用 `choices` 字段（字符串格式）
5. **openend_quality_zh** - 使用 `choices` 字段（字符串格式）
6. **plan_en** - 使用 `choices` 字段（字符串格式）
7. **plan_zh** - 使用 `choices` 字段（字符串格式）

### env_setup (2 个)
8. **plan** - 使用 `choices` 字段（字符串格式）
9. **error** - 使用 `choices` 字段（字符串格式）

### issue_fix (4 个)
10. **plan** - 使用 `choices` 字段（字符串格式）
11. **locate** - 使用 `choices` 字段（字符串格式）
12. **fix_patch** - 使用 `choices` 字段（字符串格式）
13. **test_patch** - 使用 `choices` 字段（字符串格式）

## 仅支持生成式预测的任务 (4 个)

这些任务没有 `choices` 或 `option_strategy` 字段，因此不支持 PPL 评测：

1. **deepresearch/summ_ans_en** - 生成式任务，答案是自由文本
2. **deepresearch/summ_ans_zh** - 生成式任务，答案是自由文本
3. **env_setup/action** - 生成式任务，无答案字段
4. **issue_fix/tool_call** - 生成式任务，答案是自由文本

## 选项格式

### 格式 1: option_strategy (字典格式)
- 任务: `deepresearch/openend_plan_en`
- 结构: `{"A": {"text": "...", "strategy": "..."}, "B": {...}, ...}`
- 提取方式: 直接访问字典

### 格式 2: choices (字符串格式)
- 任务: 其他 12 个支持 PPL 的任务
- 结构: `"(A) text\n(B) text\n(C) text\n..."`
- 提取方式: 使用正则表达式 `\(([A-Z])\)\s+(.*?)(?=\n\([A-Z]\)|$)`

## PPL_TASK_CONFIG 配置

每个支持 PPL 的任务都在 `PPL_TASK_CONFIG` 中配置了：
- `template`: 使用的 prompt 模板
- `prompt_fields`: 需要替换的占位符映射
- `option_strategy_key` 或 `choices_key`: 选项来源字段
- `answer_key`: 正确答案字段
- `judge_logic`: 判断对错的逻辑函数

