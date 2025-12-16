#!/usr/bin/env python3
"""
APTBench结果转换器 - 增强版
支持多种输出格式和统计分析
"""

import argparse
import csv
import glob
import json
import os
import re
import statistics
import subprocess
from collections import defaultdict

RANDOMIZE_PROMPT = os.getenv("RANDOMIZE_PROMPT", "0") == "1"


def parse_result_file(file_path):
    """解析单个total_result.txt文件

    支持两种格式:
    1. 准确率格式: "Qwen3-0.6B.jsonl: 19.95%"
    2. PPL格式: "Qwen3-0.6B.jsonl: 2.345" (无百分号)
    """
    results = []
    is_ppl = False

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and ':' in line:
                    # 先尝试解析准确率格式 (带%)
                    match = re.match(r'(.+?)\.jsonl:\s*(.+?)%', line)
                    if match:
                        model_name = match.group(1)
                        value = float(match.group(2))
                        results.append((model_name, value, 'accuracy'))
                    else:
                        # 尝试解析PPL格式 (无%)
                        match = re.match(r'(.+?)\.jsonl:\s*([0-9.]+)$', line)
                        if match:
                            model_name = match.group(1)
                            value = float(match.group(2))
                            results.append((model_name, value, 'ppl'))
                            is_ppl = True
    except Exception as e:
        print(f"警告: 无法解析文件 {file_path}: {e}")

    return results, is_ppl


def collect_all_results(results_dir):
    """收集所有结果文件"""
    all_results = []

    # 查找所有total_result.txt文件
    pattern = os.path.join(results_dir, "**/total_result.txt")
    result_files = glob.glob(pattern, recursive=True)

    for file_path in result_files:
        # 从路径中提取dataset和task信息
        rel_path = os.path.relpath(file_path, results_dir)
        path_parts = rel_path.split(os.sep)

        if len(path_parts) >= 3:
            dataset = path_parts[0]
            task = path_parts[1]

            # 解析结果文件
            results, is_ppl = parse_result_file(file_path)

            for model_name, value, metric_type in results:
                result_dict = {
                    'dataset': dataset,
                    'task': task,
                    'model': model_name,
                    'file_path': file_path,
                    'metric_type': metric_type
                }

                if metric_type == 'accuracy':
                    result_dict['accuracy'] = value
                else:  # ppl
                    result_dict['ppl'] = value

                all_results.append(result_dict)

    return all_results


def save_standard_csv(results, output_file):
    """保存标准CSV格式（支持准确率和PPL）"""
    if not results:
        print("没有找到任何结果数据")
        return

    # 按dataset, task, model排序
    results.sort(key=lambda x: (x['dataset'], x['task'], x['model']))

    # 检测是否有PPL数据
    has_ppl = any(r.get('metric_type') == 'ppl' for r in results)
    has_accuracy = any(r.get('metric_type') == 'accuracy' for r in results)

    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        if has_ppl and not has_accuracy:
            fieldnames = ['dataset', 'task', 'model', 'ppl']
        elif has_accuracy and not has_ppl:
            fieldnames = ['dataset', 'task', 'model', 'accuracy']
        else:
            fieldnames = ['dataset', 'task', 'model', 'accuracy', 'ppl']

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {k: v for k, v in result.items() if k in fieldnames}
            writer.writerow(row)

    print(f"标准CSV已保存到: {output_file}")


def save_pivot_csv(results, output_file):
    """保存透视表格式的CSV（模型作为列）

    对于PPL数据，输出平均PPL而不是准确率
    """
    if not results:
        return

    # 获取所有唯一的模型名称
    models = sorted(set(result['model'] for result in results))

    # 检测是否为PPL数据
    is_ppl = any(r.get('metric_type') == 'ppl' for r in results)

    # 创建透视表数据结构
    pivot_data = {}
    for result in results:
        key = (result['dataset'], result['task'])
        if key not in pivot_data:
            pivot_data[key] = {}

        if is_ppl:
            pivot_data[key][result['model']] = result.get('ppl')
        else:
            pivot_data[key][result['model']] = result.get('accuracy')

    # 计算每个dataset的平均值
    dataset_averages = {}
    for dataset in set(result['dataset'] for result in results):
        dataset_averages[dataset] = {}
        for model in models:
            model_scores = [
                pivot_data[(d, t)][model] for (d, t) in pivot_data.keys()
                if d == dataset and model in pivot_data[(
                    d, t)] and pivot_data[(d, t)][model] is not None
            ]
            if model_scores:
                dataset_averages[dataset][model] = sum(model_scores) / len(
                    model_scores)
            else:
                dataset_averages[dataset][model] = ''

    # 计算总平均值
    total_averages = {}
    for model in models:
        if is_ppl:
            all_scores = [
                result.get('ppl') for result in results
                if result['model'] == model and result.get('ppl') is not None
            ]
        else:
            all_scores = [
                result.get('accuracy') for result in results if
                result['model'] == model and result.get('accuracy') is not None
            ]
        if all_scores:
            total_averages[model] = sum(all_scores) / len(all_scores)
        else:
            total_averages[model] = ''

    # 写入CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['dataset', 'task'] + models
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()

        # 写入各个任务的结果
        current_dataset = None
        for (dataset, task), model_results in sorted(pivot_data.items()):
            # 如果是新的dataset，先写入该dataset的平均值
            if current_dataset != dataset:
                if current_dataset is not None:
                    # 写入空行分隔
                    writer.writerow({field: '' for field in fieldnames})

                # 写入dataset平均值
                avg_row = {'dataset': f"{dataset} (Average)", 'task': ''}
                for model in models:
                    avg_row[
                        model] = f"{dataset_averages[dataset][model]:.2f}" if dataset_averages[
                            dataset][model] != '' else ''
                writer.writerow(avg_row)

                # 写入空行
                writer.writerow({field: '' for field in fieldnames})
                current_dataset = dataset

            # 写入具体任务结果
            row = {'dataset': dataset, 'task': task}
            for model in models:
                value = model_results.get(model, '')
                row[model] = f"{value:.2f}" if value != '' else ''
            writer.writerow(row)

        # 写入总平均值
        writer.writerow({field: '' for field in fieldnames})
        writer.writerow({field: '' for field in fieldnames})
        total_row = {'dataset': 'TOTAL AVERAGE', 'task': ''}
        for model in models:
            total_row[
                model] = f"{total_averages[model]:.2f}" if total_averages[
                    model] != '' else ''
        writer.writerow(total_row)

    print(f"透视表CSV已保存到: {output_file}")


def save_json(results, output_file):
    """保存JSON格式（支持准确率和PPL）"""
    # 转换为更结构化的格式
    structured_data = defaultdict(lambda: defaultdict(dict))

    # 检测是否为PPL数据
    is_ppl = any(r.get('metric_type') == 'ppl' for r in results)

    for result in results:
        if is_ppl:
            structured_data[result['dataset']][result['task']][
                result['model']] = result.get('ppl')
        else:
            structured_data[result['dataset']][result['task']][
                result['model']] = result.get('accuracy')

    # 转换为普通字典以便JSON序列化
    json_data = {
        'metadata': {
            'total_records': len(results),
            'datasets': sorted(set(r['dataset'] for r in results)),
            'tasks': sorted(set(r['task'] for r in results)),
            'models': sorted(set(r['model'] for r in results))
        },
        'results': dict(structured_data)
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    print(f"JSON已保存到: {output_file}")


def generate_statistics(results):
    """生成统计信息"""
    stats = {
        'overall': {},
        'by_dataset': defaultdict(dict),
        'by_model': defaultdict(dict),
        'by_task': defaultdict(dict)
    }

    # 判断是 accuracy 还是 ppl 数据
    metric_key = 'ppl' if results and 'ppl' in results[0] else 'accuracy'

    # 整体统计
    values = [r[metric_key] for r in results if metric_key in r]
    if not values:
        return stats

    stats['overall'] = {
        'count': len(values),
        'mean': statistics.mean(values),
        'median': statistics.median(values),
        'min': min(values),
        'max': max(values),
        'std': statistics.stdev(values) if len(values) > 1 else 0
    }

    # 按数据集统计
    for dataset in set(r['dataset'] for r in results):
        dataset_results = [
            r[metric_key] for r in results
            if r['dataset'] == dataset and metric_key in r
        ]
        if dataset_results:
            stats['by_dataset'][dataset] = {
                'count': len(dataset_results),
                'mean': statistics.mean(dataset_results),
                'median': statistics.median(dataset_results),
                'min': min(dataset_results),
                'max': max(dataset_results)
            }

    # 按模型统计
    for model in set(r['model'] for r in results):
        model_results = [
            r[metric_key] for r in results
            if r['model'] == model and metric_key in r
        ]
        if model_results:
            stats['by_model'][model] = {
                'count': len(model_results),
                'mean': statistics.mean(model_results),
                'median': statistics.median(model_results),
                'min': min(model_results),
                'max': max(model_results)
            }

    # 按任务统计
    for task in set(r['task'] for r in results):
        task_results = [
            r[metric_key] for r in results
            if r['task'] == task and metric_key in r
        ]
        if task_results:
            stats['by_task'][task] = {
                'count': len(task_results),
                'mean': statistics.mean(task_results),
                'median': statistics.median(task_results),
                'min': min(task_results),
                'max': max(task_results)
            }

    return stats


def save_statistics(stats, output_file):
    """保存统计信息"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"统计信息已保存到: {output_file}")


def parse_pivot_csv_for_feishu(all_results):
    """解析pivot CSV文件，提取数据转换为飞书上传格式

    格式: {model: {dataset_key: value}}
    其中dataset_key可以是:
    - dataset_name (对于平均值行)
    - dataset_name_task_name (对于具体任务)
    - "TOTAL AVERAGE" (对于总平均值)
    """
    all_models = set(result['model'] for result in all_results)
    all_tasks = set()
    feishu_data = defaultdict(dict)

    for result in all_results:
        task_key = f"{result['dataset']}_{result['task']}"
        all_tasks.add(task_key)
        feishu_data[result['model']][task_key] = round(result['accuracy'], 2)

    for model in all_models:
        msgs = []
        for task in all_tasks:
            if feishu_data.get(model, {}).get(task, None) is None:
                msgs.append(
                    f"\033[91mWarning: does not have data for task {task}\033[0m"
                )
        if len(msgs) > 0:
            print(f"{'=====' * 10}\n{model}\n{'\n'.join(msgs)}", flush=True)
    return feishu_data


def upload_to_feishu(all_results):
    """上传结果到飞书表格（仅在UPLOAD_TO_FEISHU=1时执行）"""
    if os.getenv("UPLOAD_TO_FEISHU", "0") != "1":
        return

    print("正在准备上传数据到飞书...")

    feishu_data = parse_pivot_csv_for_feishu(all_results)

    if not feishu_data:
        print("❌ 无法解析pivot CSV数据，跳过飞书上传")
        return

    # 检查是否有数据
    has_data = False
    for model_data in feishu_data.values():
        if model_data:
            has_data = True
            break

    if not has_data:
        print("❌ 没有可上传的数据，跳过飞书上传")
        return

    upload_script_path = "/mnt/yulan_pretrain/pretrain-linear-moe/evaluation/opencompass/yulan_scripts/upload_to_feishu.py"

    if not os.path.exists(upload_script_path):
        print(f"警告: 飞书上传脚本不存在: {upload_script_path}")
        return

    try:
        feishu_json = json.dumps(feishu_data, ensure_ascii=False)
        print(f"上传数据: {feishu_json}")
        result = subprocess.run(["python", upload_script_path, feishu_json],
                                capture_output=True,
                                text=True,
                                timeout=60)

        if result.returncode == 0:
            print("✅ 成功上传到飞书")
            if result.stdout:
                print(result.stdout)
        else:
            print(f"❌ 上传到飞书失败 (返回码: {result.returncode})")
            if result.stderr:
                print(f"错误信息: {result.stderr}")
            if result.stdout:
                print(f"输出信息: {result.stdout}")

    except subprocess.TimeoutExpired:
        print("❌ 上传到飞书超时")
    except Exception as e:
        print(f"❌ 上传到飞书时发生错误: {e}")


def print_summary(results, stats):
    """打印摘要信息"""
    print("\n" + "=" * 60)
    print("📊 APTBench 评估结果摘要")
    print("=" * 60)

    print("\n📈 整体统计:")
    print(f"  总记录数: {stats['overall']['count']}")
    print(f"  平均准确率: {stats['overall']['mean']:.2f}%")
    print(f"  中位数准确率: {stats['overall']['median']:.2f}%")
    print(f"  最高准确率: {stats['overall']['max']:.2f}%")
    print(f"  最低准确率: {stats['overall']['min']:.2f}%")
    print(f"  标准差: {stats['overall']['std']:.2f}%")

    print("\n🎯 数据集统计:")
    for dataset, stat in stats['by_dataset'].items():
        print(
            f"  {dataset}: 平均 {stat['mean']:.2f}% (范围: {stat['min']:.2f}%-{stat['max']:.2f}%)"
        )

    print("\n🤖 模型统计:")
    for model, stat in stats['by_model'].items():
        print(
            f"  {model}: 平均 {stat['mean']:.2f}% (范围: {stat['min']:.2f}%-{stat['max']:.2f}%)"
        )

    print("\n📋 任务统计 (前10个):")
    sorted_tasks = sorted(stats['by_task'].items(),
                          key=lambda x: x[1]['mean'],
                          reverse=True)
    for task, stat in sorted_tasks[:10]:
        print(f"  {task}: 平均 {stat['mean']:.2f}%")


def main(main_args=None):
    parser = argparse.ArgumentParser(description='APTBench结果转换器')
    parser.add_argument('--results-dir',
                        '--input-dir',
                        default=None,
                        help='结果目录路径')
    parser.add_argument('--output-dir', default=None, help='输出目录路径（默认为结果目录）')
    parser.add_argument('--output-prefix', default=None, help='输出文件前缀')
    parser.add_argument('--formats',
                        nargs='+',
                        default=['pivot'],
                        choices=['csv', 'pivot', 'json', 'stats', 'none'],
                        help='输出格式')
    parser.add_argument('--update', action='store_true', help='更新结果文件')
    parser.add_argument('--ppl-mode',
                        action='store_true',
                        help='PPL模式：输出PPL统计而非准确率')

    args = parser.parse_args(main_args)

    # 设置路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.results_dir is None:
        if RANDOMIZE_PROMPT:
            args.results_dir = "results-randomized"
        else:
            args.results_dir = "results"

    # 设置输出目录
    if args.output_dir is None:
        args.output_dir = args.results_dir

    if args.output_prefix is None:
        args.output_prefix = f"{args.output_dir}/evaluation_results"

    results_dir = os.path.join(script_dir, args.results_dir)
    output_dir = os.path.join(script_dir, args.output_dir)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    print(f"results_dir: {results_dir}")
    print(f"output_dir: {output_dir}")
    if args.ppl_mode:
        print("模式: PPL评测")

    if not os.path.exists(results_dir):
        print(f"错误: 结果目录不存在: {results_dir}")
        return

    if args.update:
        print("更新结果文件")
        from get_results import deepresearch_main, env_setup_main, issue_fix_main

        all_results = []

        # deep research
        for task in [
                "plan_en", "plan_zh", "summ_ans_en", "summ_ans_zh",
                "openend_plan_en", "openend_citation_en",
                "openend_citation_zh", "openend_quality_en",
                "openend_quality_zh"
        ]:
            path = os.path.join(results_dir, "deepresearch", task)
            results = deepresearch_main(path)
            for model_name, accuracy in results.items():
                if accuracy is None:
                    continue
                all_results.append({
                    'dataset': "deepresearch",
                    'task': task,
                    'model': model_name,
                    'accuracy': accuracy,
                })

        # issue fix
        for task in ["locate", "fix_patch", "plan", "tool_call", "test_patch"]:
            path = os.path.join(results_dir, "issue_fix", task)
            results = issue_fix_main(path)
            for model_name, accuracy in results.items():
                if accuracy is None:
                    continue
                all_results.append({
                    'dataset': "issue_fix",
                    'task': task,
                    'model': model_name,
                    'accuracy': accuracy,
                })

        # env setup
        for task in ["plan", "action", "error"]:
            path = os.path.join(results_dir, "env_setup", task)
            results = env_setup_main(path)
            for model_name, accuracy in results.items():
                if accuracy is None:
                    continue
                all_results.append({
                    'dataset': "env_setup",
                    'task': task,
                    'model': model_name,
                    'accuracy': accuracy,
                })

    else:
        print("🔍 正在收集结果文件...")
        all_results = collect_all_results(results_dir)

        if not all_results:
            print("❌ 没有找到任何结果文件")
            return

    # 生成统计信息
    stats = generate_statistics(all_results)

    # 打印摘要
    print_summary(all_results, stats)

    # 保存不同格式的文件
    if 'csv' in args.formats:
        output_csv = f'{args.output_prefix}.csv'
        save_standard_csv(all_results, output_csv)

    pivot_csv = None
    if 'pivot' in args.formats:
        pivot_csv = f'{args.output_prefix}_pivot.csv'
        save_pivot_csv(all_results, pivot_csv)
        # 上传到飞书（仅在设置了环境变量时，且非PPL模式）
        if not args.ppl_mode:
            upload_to_feishu(all_results)

    if 'json' in args.formats:
        json_file = f'{args.output_prefix}.json'
        save_json(all_results, json_file)

    if 'stats' in args.formats:
        stats_file = f'{args.output_prefix}_stats.json'
        save_statistics(stats, stats_file)

    print(f"\n✅ 转换完成！共处理 {len(all_results)} 条记录")
    print(f"📁 输出文件保存在: {output_dir}")


if __name__ == "__main__":
    main()
