#!/bin/bash
# -*- coding: utf-8 -*-
# vLLM API PPL 评测脚本 - 支持所有任务
# 用法: bash test_tasks_vllm_api_ppl.sh <model_url> [dataset] [task] [batch_size] [max_workers]
# 示例: bash test_tasks_vllm_api_ppl.sh http://127.0.0.1:6758/v1
#       bash test_tasks_vllm_api_ppl.sh http://127.0.0.1:6758/v1 deepresearch openend_citation_en 10 4

cd /mnt/yulan_pretrain/pretrain-linear-moe/evaluation/APTBench/code

model_url=$1
dataset=${2:-""}
task=${3:-""}
batch_size=${4:-10}
max_workers=${5:-4}

if [ -z "$model_url" ]; then
    echo "错误: 请提供模型URL"
    echo "用法: bash test_tasks_vllm_api_ppl.sh <model_url> [dataset] [task] [batch_size] [max_workers]"
    echo "示例: bash test_tasks_vllm_api_ppl.sh http://127.0.0.1:6758/v1"
    echo "      bash test_tasks_vllm_api_ppl.sh http://127.0.0.1:6758/v1 deepresearch openend_citation_en 10 4"
    exit 1
fi

# 定义所有datasets
all_datasets=("env_setup" "deepresearch" "issue_fix")

# 定义所有任务
declare -A all_tasks
all_tasks["env_setup"]="action"
all_tasks["deepresearch"]="openend_plan_en openend_plan_zh openend_citation_en openend_citation_zh summ_ans_en summ_ans_zh"
all_tasks["issue_fix"]="tool_call code_fix"

# 如果指定了dataset和task，只处理这个任务；否则处理所有任务
if [ -n "$dataset" ] && [ -n "$task" ]; then
    datasets=("$dataset")
    declare -A generative_tasks
    generative_tasks["$dataset"]="$task"
else
    datasets=("${all_datasets[@]}")
    declare -A generative_tasks
    generative_tasks["env_setup"]="${all_tasks[env_setup]}"
    generative_tasks["deepresearch"]="${all_tasks[deepresearch]}"
    generative_tasks["issue_fix"]="${all_tasks[issue_fix]}"
fi

echo "=========================================="
echo "开始 vLLM API PPL 评测"
echo "模型URL: $model_url"
echo "Batch Size: $batch_size"
echo "Max Workers: $max_workers"
echo "=========================================="

# 创建结果目录
mkdir -p results_ppl/env_setup
mkdir -p results_ppl/deepresearch
mkdir -p results_ppl/issue_fix

# 第一阶段：执行PPL评测
for dataset in "${datasets[@]}"; do
    tasks_str="${generative_tasks[$dataset]}"
    if [ -z "$tasks_str" ]; then
        echo "跳过 $dataset: 没有生成任务"
        continue
    fi
    
    # 将字符串转换为数组
    read -ra tasks <<< "$tasks_str"
    
    for task in "${tasks[@]}"; do
        echo "正在进行PPL评测 dataset: $dataset, task: $task"
        python predict_ppl.py \
            --dataset $dataset \
            --task $task \
            --model $model_url \
            --backend vllm-api \
            --eval_mode ppl \
            --batch_size $batch_size \
            --max_workers $max_workers \
            --save_dir results_ppl
    done
done

# 第二阶段：计算结果统计
echo ""
echo "=========================================="
echo "计算PPL结果统计"
echo "=========================================="

for dataset in "${datasets[@]}"; do
    tasks_str="${generative_tasks[$dataset]}"
    if [ -z "$tasks_str" ]; then
        continue
    fi

    read -ra tasks <<< "$tasks_str"

    for task in "${tasks[@]}"; do
        echo "处理结果 $dataset/$task"
        result_dir="results_ppl/$dataset/$task"
        if [ -d "$result_dir" ]; then
            cd "$result_dir"
            # 使用绝对路径调用 get_results.py，结果保存到当前目录
            python /mnt/yulan_pretrain/pretrain-linear-moe/evaluation/APTBench/code/results/$dataset/get_results.py -f .
            echo -e "----------${dataset}-${task} PPL results:---------"
            if [ -f "total_result.txt" ]; then
                cat total_result.txt
            fi
            cd /mnt/yulan_pretrain/pretrain-linear-moe/evaluation/APTBench/code
        else
            echo "警告: 结果目录不存在 $result_dir"
        fi
    done
done

echo ""
echo "=========================================="
echo "生成PPL汇总报告"
echo "=========================================="

# 生成PPL格式的CSV报告，保存到results_ppl目录
python /mnt/yulan_pretrain/pretrain-linear-moe/evaluation/APTBench/code/advanced_results_converter.py \
    --input_dir results_ppl \
    --output_dir results_ppl \
    --formats pivot \
    --ppl_mode

echo ""
echo "✓ 所有PPL评测任务处理完毕"
echo "结果保存在: results_ppl/"

