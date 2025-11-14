import argparse
import itertools
import json
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from functools import partial

import torch
from openai import OpenAI
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

# --- 全局配置 ---

# SGLang API 服务器地址
URL = "http://127.0.0.1:6758/v1"
RANDOMIZE_PROMPT = bool(os.getenv("RANDOMIZE_PROMPT", "0") == "1")
SEED = 42
random.seed(SEED)


# 加载模型路径映射
try:
    model_map = json.loads(open('config/model2path.json', encoding='utf-8').read())
except FileNotFoundError:
    print("警告: 'config/model2path.json' 未找到。请确保模型名称是正确的Hugging Face路径或本地路径。")
    model_map = {}


def escape_without_chinese(s: str) -> str:
    escaped = s.encode('unicode_escape').decode('utf-8')
    return re.sub(r'\\u[0-9a-fA-F]{4}',
                  lambda m: bytes(m.group(0), 'utf-8').decode('unicode_escape'),
                  escaped)


def generate_comb(part_rand):
    ranges = [range(count) for count in part_rand]
    return [list(comb) for comb in itertools.product(*ranges)]

# --- 加载所有Prompt模板 ---
def load_prompt_template(path):
    if RANDOMIZE_PROMPT:
        # print(f"+++++++++++++++ {path} +++++++++++++++++")
        json_path = path.replace('.txt', '/template.json')
        txt_path = path.replace('.txt', '/template.txt')
        templates = []
        try:
            json_template = json.load(open(json_path, encoding="utf-8"))
            txt_template = open(txt_path, encoding='utf-8').read()

            # get combinations
            rand = [len(part) for part in json_template]
            comp = generate_comb(rand)

            # generate templates
            for comb in comp:

                # 判定当前组合是否合法: 不能同时有 __escape__ 为 True 和 False 的选项
                escapes = [
                    json_template[part_idx][choice_idx]['__escape__']
                    for part_idx, choice_idx in enumerate(comb)
                    if '__escape__' in json_template[part_idx][choice_idx]
                ]
                if True in escapes and False in escapes:
                    continue

                # 判断当前组合是否合法：不能同时有两种 tag
                tags = [
                    json_template[part_idx][choice_idx]['__tag__']
                    for part_idx, choice_idx in enumerate(comb)
                    if '__tag__' in json_template[part_idx][choice_idx]
                ]
                if len(set(tags)) >= 2:
                    continue

                # 生成模板变量
                vars = {}
                do_escape_in_final = False
                for part_idx, choice_idx in enumerate(comb):
                    choice = json_template[part_idx][choice_idx]
                    escape = choice.get('__escape__', False)
                    if escape:
                        do_escape_in_final = True
                        choice = {
                            k: (
                                "\n".join(escape_without_chinese(vp) for vp in v)
                                if isinstance(v, list) else escape_without_chinese(v)
                            )
                            for k, v in choice.items()
                            if not k.startswith("__")
                        }
                    else:
                        choice = {
                            k: v
                            for k, v in choice.items()
                            if not k.startswith("__")
                        }
                    vars.update(choice)

                # generate metadata
                template = copy(txt_template)
                for k, v in vars.items():
                    if isinstance(v, str):
                        template = template.replace(k, v)
                # print(template)
                # print("++++++++++++++++++++++++++++++++")
                templates.append((template, do_escape_in_final))

            return templates
        except Exception as e:
            print(f"错误: {e.__class__.__name__} {e}")
            exit(1)
    else:
        try:
            return open(path, encoding='utf-8').read()
        except FileNotFoundError:
            print(f"错误: Prompt模板文件 '{path}' 未找到。程序将退出。")
            exit(1)

# swe: env_setup
template_3shot_env_setup_plan = load_prompt_template('prompts/env_setup_plan_3shot.txt')
template_3shot_env_setup_action = load_prompt_template('prompts/env_setup_action_3shot.txt')
template_3shot_env_setup_error = load_prompt_template('prompts/env_setup_error_3shot.txt')

# swe: issue_fix
template_3shot_issue_fix_fix_patch = load_prompt_template('prompts/issue_fix_fix_patch_3shot.txt')
template_3shot_issue_fix_locate = load_prompt_template('prompts/issue_fix_locate_3shot.txt')
template_3shot_issue_fix_plan = load_prompt_template('prompts/issue_fix_plan_3shot.txt')
template_3shot_issue_fix_tool_call = load_prompt_template('prompts/issue_fix_tool_call_3shot.txt')
template_3shot_issue_fix_test_patch = load_prompt_template('prompts/issue_fix_test_patch_3shot.txt')

# deepresearch: close-end
template_3shot_deepresearch_plan_zh = load_prompt_template('prompts/deepresearch_plan_zh_3shot.txt')
template_3shot_deepresearch_plan_en = load_prompt_template('prompts/deepresearch_plan_en_3shot.txt')
template_3shot_deepresearch_summ_ans_zh = load_prompt_template('prompts/deepresearch_summ_ans_zh_3shot.txt')
template_3shot_deepresearch_summ_ans_en = load_prompt_template('prompts/deepresearch_summ_ans_en_3shot.txt')

# deepresearch: open-end
template_3shot_deepresearch_openend_plan_en = load_prompt_template('prompts/deepresearch_openend_plan_en_3shot.txt')
template_3shot_deepresearch_openend_citation_en = load_prompt_template('prompts/deepresearch_openend_citation_en_3shot.txt')
template_3shot_deepresearch_openend_citation_zh = load_prompt_template('prompts/deepresearch_openend_citation_zh_3shot.txt')
template_2shot_deepresearch_openend_quality_en = load_prompt_template('prompts/deepresearch_openend_quality_en_2shot.txt')
template_2shot_deepresearch_openend_quality_zh = load_prompt_template('prompts/deepresearch_openend_quality_zh_2shot.txt')


def truncate_prompt(prompt, tokenizer, max_len=None):
    """如果prompt过长，则进行截断"""
    if max_len is None:
        max_len = 30000  # 默认保守值，为生成留出空间

    input_ids = tokenizer.encode(prompt)
    if len(input_ids) > max_len:
        print(f"警告: Prompt长度 {len(input_ids)} 超过最大长度 {max_len}，正在截断...")
        input_ids = input_ids[:max_len//2] + input_ids[-max_len//2:]
        truncated_prompt = tokenizer.decode(input_ids, skip_special_tokens=True)
        print(f"截断后长度: {len(tokenizer.encode(truncated_prompt))} tokens")
        return truncated_prompt
    return prompt


def query_hf(prompt, model_objects, temperature, max_new_tokens):
    """使用Hugging Face Transformers进行推理"""
    try:
        model = model_objects['model']
        tokenizer = model_objects['tokenizer']

        # 动态计算最大prompt长度，为生成预留空间
        model_max_len = getattr(model_objects.get('model'), 'max_model_len', 32768)
        reserved_tokens = 5000  # 为生成预留空间
        max_prompt_len = model_max_len - reserved_tokens
        prompt = truncate_prompt(prompt, tokenizer, max_prompt_len)
        inputs = tokenizer.encode(prompt, return_tensors="pt").to(model.device)

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }

        if temperature == 0:
            generation_kwargs["do_sample"] = False
        else:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["do_sample"] = True

        with torch.no_grad():
            outputs = model.generate(inputs, **generation_kwargs)

        generated_tokens = outputs[0][inputs.shape[1]:]
        return tokenizer.decode(generated_tokens, skip_special_tokens=True)
    except Exception as e:
        print(f"Hugging Face推理出错: {e}")
        return None


def query_hf_batch(prompts, model_objects, temperature, max_new_tokens):
    """使用Hugging Face Transformers进行批量推理"""
    try:
        model = model_objects['model']
        tokenizer = model_objects['tokenizer']

        # 动态计算最大prompt长度，为生成预留空间
        model_max_len = getattr(model_objects.get('model'), 'max_model_len', 32768)
        reserved_tokens = 5000  # 为生成预留空间
        max_prompt_len = model_max_len - reserved_tokens

        # 批量截断prompts
        truncated_prompts = [truncate_prompt(p, tokenizer, max_prompt_len) for p in prompts]

        # 批量编码
        inputs = tokenizer(truncated_prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }

        if temperature == 0:
            generation_kwargs["do_sample"] = False
        else:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["do_sample"] = True

        with torch.no_grad():
            outputs = model.generate(**inputs, **generation_kwargs)

        # 解码每个样本的生成部分
        results = []
        # 获取每个样本的实际输入长度（排除padding）
        input_lengths = inputs['attention_mask'].sum(dim=1).tolist()
        for i, output in enumerate(outputs):
            # 只取生成的部分（从实际输入长度开始）
            generated_tokens = output[input_lengths[i]:]
            results.append(tokenizer.decode(generated_tokens, skip_special_tokens=True))

        return results
    except Exception as e:
        print(f"Hugging Face批量推理出错: {e}")
        return [None] * len(prompts)


def query_vllm(prompt, model_objects, temperature, max_new_tokens):
    """使用vLLM进行推理"""
    try:
        model = model_objects['model']
        tokenizer = model_objects['tokenizer']

        # 动态计算最大prompt长度，为生成预留空间
        model_max_len = getattr(model_objects.get('model'), 'max_model_len', 32768)
        reserved_tokens = 5000  # 为生成预留空间
        max_prompt_len = model_max_len - reserved_tokens
        prompt = truncate_prompt(prompt, tokenizer, max_prompt_len)

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=0.95,
            top_k=20,
            max_tokens=max_new_tokens
        )

        with torch.no_grad():
            outputs = model.generate(prompt, sampling_params)

        return outputs[0].outputs[0].text
    except Exception as e:
        print(f"vLLM推理出错: {e}")
        return None


def query_vllm_batch(prompts, model_objects, temperature, max_new_tokens):
    """使用vLLM进行批量推理"""
    try:
        model = model_objects['model']
        tokenizer = model_objects['tokenizer']

        # 动态计算最大prompt长度，为生成预留空间
        model_max_len = getattr(model_objects.get('model'), 'max_model_len', 32768)
        reserved_tokens = 5000  # 为生成预留空间
        max_prompt_len = model_max_len - reserved_tokens

        # 批量截断prompts
        truncated_prompts = [truncate_prompt(p, tokenizer, max_prompt_len) for p in prompts]

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=0.95,
            top_k=20,
            max_tokens=max_new_tokens
        )

        with torch.no_grad():
            outputs = model.generate(truncated_prompts, sampling_params)

        # 提取每个样本的生成文本
        results = [output.outputs[0].text for output in outputs]
        return results
    except Exception as e:
        print(f"vLLM批量推理出错: {e}")
        return [None] * len(prompts)


def query_sglang(prompt, model_objects, temperature, max_new_tokens):
    """通过API使用SGLang进行推理"""
    client = OpenAI(**model_objects['client'])
    model_name = model_objects['model_name']
    tokenizer = model_objects['tokenizer']
    max_model_len = model_objects['max_model_len']

    prompt = truncate_prompt(prompt, tokenizer, max_model_len - 1000)

    tries = 0
    while tries < 5:
        tries += 1
        try:
            completion = client.completions.create(
                model=model_name,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_new_tokens,
            )
            return completion.choices[0].text
        except KeyboardInterrupt as e:
            raise e
        except Exception as e:
            print(f"发生错误: \"{e}\"        正在重试...")
            time.sleep(1)
    else:
        print("已达到最大重试次数，推理失败。")
        return ''


def query_sglang_single(prompt, model_objects, temperature, max_new_tokens):
    """单个SGLang API请求的辅助函数，用于多线程"""
    client = OpenAI(**model_objects['client'])
    model_name = model_objects['model_name']
    tokenizer = model_objects['tokenizer']
    max_model_len = model_objects['max_model_len']

    prompt = truncate_prompt(prompt, tokenizer, max_model_len - 1000)

    tries = 0
    while tries < 5:
        tries += 1
        try:
            print(f"Sending prompt to SGLang: `{escape_without_chinese(prompt[:30])}...`")
            completion = client.completions.create(
                model=model_name,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_new_tokens,
            )
            return completion.choices[0].text
        except Exception as e:
            if tries < 5:
                time.sleep(1)
            else:
                print(f"发生错误: \"{e}\" 已达到最大重试次数，推理失败。")
                return ''
    return ''


def query_sglang_batch(prompts, model_objects, temperature, max_new_tokens, max_workers=10):
    """通过API使用SGLang进行批量推理（多线程并发）"""
    results = [None] * len(prompts)

    process_single = partial(query_sglang_single, model_objects=model_objects, temperature=temperature, max_new_tokens=max_new_tokens)

    # 使用线程池并发处理
    with ProcessPoolExecutor(max_workers=max_workers) as executor, tqdm(total=len(prompts), desc=f"Processing SGLang batch ({max_workers} workers)") as pbar:
        future_to_idx = {executor.submit(process_single, prompt): idx
                        for idx, prompt in enumerate(prompts)}

        for future in as_completed(future_to_idx):
            result = future.result()
            idx = future_to_idx[future]
            pbar.update(1)
            results[idx] = result

    return results


def extract_answer(response):
    response = response.replace('*', '')
    match = re.search(r'\b([A-Za-z])[\)\n]', response)
    return match.group(1) if match else None


def extract_answer_action(response):
    pattern = "\n"
    if pattern in response:
        return response.split(pattern)[0].split("`")[0].split(';')[0]
    return response


def extract_answer_summ_ans(response):
    for pattern in ["]", "}"]:
        if pattern in response:
            return response.split(pattern)[0]
    return None


def extract_answer_cite(response):
    pattern = ")"
    if pattern in response:
        return response.split(pattern)[0]
    return None


# --- 任务配置字典 ---
# 结构:
# (dataset, task): {
#     "template": 使用的模板,
#     "prompt_fields": { "占位符": "数据项key" },
#     "max_new_tokens": 最大生成token数,
#     "extraction_func": 答案提取函数,
#     "answer_key": 正确答案在数据项中的key,
#     "judge_logic": (预测值, 答案) -> bool, 用于判断对错的逻辑
# }
TASK_CONFIG = {
    ('env_setup', 'plan'): {
        "template": template_3shot_env_setup_plan,
        "prompt_fields": {"$REPO_INFO$": "repo_info", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('env_setup', 'action'): {
        "template": template_3shot_env_setup_action,
        "prompt_fields": {"$EXE_PLAN$": "execution_plan", "$EXE_CMDS$": "executed_cmds"},
        "max_new_tokens": 30,
        "extraction_func": extract_answer_action,
        "answer_key": "target_cmd",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('env_setup', 'error'): {
        "template": template_3shot_env_setup_error,
        "prompt_fields": {"$SETUP$": "setup_instruct", "$ISSUE_TITLE$": "issue_title", "$ISSUE_BODY$": "issue_body", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('deepresearch', 'plan_zh'): {
        "template": template_3shot_deepresearch_plan_zh,
        "prompt_fields": {"$QUERY$": "query", "$TRAJ$": "trajectory", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('deepresearch', 'plan_en'): {
        "template": template_3shot_deepresearch_plan_en,
        "prompt_fields": {"$QUERY$": "query", "$TRAJ$": "trajectory", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('deepresearch', 'summ_ans_zh'): {
        "template": template_3shot_deepresearch_summ_ans_zh,
        "prompt_fields": {"$QUERY$": "query", "$TRAJ$": "trajectory"},
        "max_new_tokens": 30,
        "extraction_func": extract_answer_summ_ans,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('deepresearch', 'summ_ans_en'): {
        "template": template_3shot_deepresearch_summ_ans_en,
        "prompt_fields": {"$QUERY$": "query", "$TRAJ$": "trajectory"},
        "max_new_tokens": 30,
        "extraction_func": extract_answer_summ_ans,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('deepresearch', 'openend_plan_en'): {
        "template": template_3shot_deepresearch_openend_plan_en,
        "prompt_fields": {"$QUERY$": "question", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('deepresearch', 'openend_citation_en'): {
        "template": template_3shot_deepresearch_openend_citation_en,
        "prompt_fields": {"$ARTICLE$": "article", "$CHOICES$": "choices", "$WEB_PAGE$": "url_content"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer_cite,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: set(ans) == (set(pred.split(',')) if pred else set())
    },
    ('deepresearch', 'openend_citation_zh'): {
        "template": template_3shot_deepresearch_openend_citation_zh,
        "prompt_fields": {"$ARTICLE$": "article", "$CHOICES$": "choices", "$WEB_PAGE$": "url_content"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer_cite,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: set(ans) == (set(pred.split(',')) if pred else set())
    },
    ('deepresearch', 'openend_quality_en'): {
        "template": template_2shot_deepresearch_openend_quality_en,
        "prompt_fields": {"$QUERY$": "query", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('deepresearch', 'openend_quality_zh'): {
        "template": template_2shot_deepresearch_openend_quality_zh,
        "prompt_fields": {"$QUERY$": "query", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('issue_fix', 'fix_patch'): {
        "template": template_3shot_issue_fix_fix_patch,
        "prompt_fields": {"$ISSUE$": "issue_statement", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('issue_fix', 'locate'): {
        "template": template_3shot_issue_fix_locate,
        "prompt_fields": {"$ISSUE$": "issue_statement", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('issue_fix', 'plan'): {
        "template": template_3shot_issue_fix_plan,
        "prompt_fields": {"$TRAJ$": "trajs", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('issue_fix', 'tool_call'): {
        "template": template_3shot_issue_fix_tool_call,
        "prompt_fields": {"$TRAJ$": "trajs"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer_action,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    },
    ('issue_fix', 'test_patch'): {
        "template": template_3shot_issue_fix_test_patch,
        "prompt_fields": {"$PROBLEM$": "problem_statement", "$CHOICES$": "choices"},
        "max_new_tokens": 10,
        "extraction_func": extract_answer,
        "answer_key": "answer",
        "judge_logic": lambda pred, ans: pred == ans
    }
}


def get_pred(data, query_func, model_objects, args, fout):
    """
    通用预测函数，根据TASK_CONFIG执行预测。

    Args:
        data (list): 待预测的数据列表。
        query_func (function): 用于推理的函数 (e.g., query_hf, query_vllm)。
        model_objects (dict): 包含模型、tokenizer等推理所需对象的字典。
        args (argparse.Namespace): 命令行参数。
        fout (file object): 输出文件对象。
    """
    task_key = (args.dataset, args.task)
    if task_key not in TASK_CONFIG:
        print(f"错误: 任务配置 for {(args.dataset, args.task)} 未在TASK_CONFIG中定义。")
        return

    config = TASK_CONFIG[task_key]

    for idx, item in enumerate(tqdm(data, desc=f"Processing {args.dataset}/{args.task}")):
        try:
            do_escape_in_final = False
            # 1. 构建Prompt
            prompt = config['template']
            if RANDOMIZE_PROMPT:
                prompt, do_escape_in_final = random.choice(prompt)
            assert isinstance(prompt, str)
            for placeholder, data_key in config['prompt_fields'].items():
                if data_key in item:
                    text = item[data_key].strip()
                    if do_escape_in_final:
                        text = escape_without_chinese(text)
                    prompt = prompt.replace(placeholder, text)
                else:
                    print(f"警告: 数据项 {item.get('uuid', 'N/A')} 中缺少key '{data_key}'")

            # 2. 调用指定的推理函数
            output = query_func(
                prompt=prompt,
                model_objects=model_objects,
                temperature=0,
                max_new_tokens=config['max_new_tokens']
            )

            if not output:
                print(f"警告: 数据项 {item.get('uuid', 'N/A')} 推理返回空结果，跳过")
                continue

            output = output.strip()

            # 3. 提取预测结果
            pred = config['extraction_func'](output)
            if pred is not None:
                pred = pred.strip()

            # 4. 判断并写入结果
            item['output'] = output
            item['pred'] = pred
            answer = item[config['answer_key']]
            item['judge'] = config['judge_logic'](pred, answer)

            fout.write(json.dumps(item, ensure_ascii=False) + '\n')
            fout.flush()

        except Exception as e:
            print(f"处理数据项 {item.get('uuid', 'N/A')} 时出错: {e}")
            print("跳过该项，继续处理下一个...")
            # 写入错误记录，确保不丢失数据
            item['output'] = f"ERROR: {str(e)}"
            item['pred'] = None
            item['judge'] = False
            fout.write(json.dumps(item, ensure_ascii=False) + '\n')
            fout.flush()
            continue


def get_pred_batch(data, query_func_batch, model_objects, args, fout):
    """
    批量预测函数，根据TASK_CONFIG执行批量预测。

    Args:
        data (list): 待预测的数据列表。
        query_func_batch (function): 用于批量推理的函数 (e.g., query_hf_batch, query_vllm_batch, query_sglang_batch)。
        model_objects (dict): 包含模型、tokenizer等推理所需对象的字典。
        args (argparse.Namespace): 命令行参数，需要包含batch_size。
        fout (file object): 输出文件对象。
    """
    task_key = (args.dataset, args.task)
    if task_key not in TASK_CONFIG:
        print(f"错误: 任务配置 for {(args.dataset, args.task)} 未在TASK_CONFIG中定义。")
        return

    config = TASK_CONFIG[task_key]
    batch_size = getattr(args, 'batch_size', 8)

    # 将数据分成batch
    total_batches = (len(data) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        print(f"Processing {args.dataset}/{args.task} batch {batch_idx} of {total_batches}")
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(data))
        batch_data = data[start_idx:end_idx]

        try:
            # 1. 批量构建Prompts
            prompts = []
            valid_items = []
            for item in batch_data:
                try:
                    do_escape_in_final = False
                    prompt = config['template']
                    if RANDOMIZE_PROMPT:
                        prompt, do_escape_in_final = random.choice(prompt)
                    for placeholder, data_key in config['prompt_fields'].items():
                        if data_key in item:
                            text = item[data_key].strip()
                            if do_escape_in_final:
                                text = escape_without_chinese(text)
                            prompt = prompt.replace(placeholder, text)
                        else:
                            print(f"警告: 数据项 {item.get('uuid', 'N/A')} 中缺少key '{data_key}'")
                            prompt = None
                            break
                    if prompt is not None:
                        prompts.append(prompt)
                        item['prompt'] = prompt
                        valid_items.append(item)
                except Exception as e:
                    print(f"构建prompt时出错 (uuid: {item.get('uuid', 'N/A')}): {e}")
                    # 写入错误记录
                    item['output'] = f"ERROR: {str(e)}"
                    item['pred'] = None
                    item['judge'] = False
                    fout.write(json.dumps(item, ensure_ascii=False) + '\n')
                    fout.flush()

            if not prompts:
                continue

            # 2. 批量调用推理函数
            # 对于sglang，传递max_workers参数
            if 'sglang' in query_func_batch.__name__:
                max_workers = getattr(args, 'max_workers', 10)
                outputs = query_func_batch(
                    prompts=prompts,
                    model_objects=model_objects,
                    temperature=0,
                    max_new_tokens=config['max_new_tokens'],
                    max_workers=max_workers
                )
            else:
                outputs = query_func_batch(
                    prompts=prompts,
                    model_objects=model_objects,
                    temperature=0,
                    max_new_tokens=config['max_new_tokens']
                )

            # 3. 批量处理结果
            for item, output in zip(valid_items, outputs):
                try:
                    if not output:
                        print(f"警告: 数据项 {item.get('uuid', 'N/A')} 推理返回空结果")
                        item['output'] = ''
                        item['pred'] = None
                        item['judge'] = False
                    else:
                        output = output.strip()

                        # 提取预测结果
                        pred = config['extraction_func'](output)
                        if pred is not None:
                            pred = pred.strip()

                        # 判断并写入结果
                        item['output'] = output
                        item['pred'] = pred
                        answer = item[config['answer_key']]
                        item['judge'] = config['judge_logic'](pred, answer)

                    fout.write(json.dumps(item, ensure_ascii=False) + '\n')
                    fout.flush()

                except Exception as e:
                    print(f"处理数据项 {item.get('uuid', 'N/A')} 的结果时出错: {e}")
                    item['output'] = f"ERROR: {str(e)}"
                    item['pred'] = None
                    item['judge'] = False
                    fout.write(json.dumps(item, ensure_ascii=False) + '\n')
                    fout.flush()

        except Exception as e:
            print(f"处理batch {batch_idx} 时出错: {e}")
            # 为batch中的每个item写入错误记录
            for item in batch_data:
                item['output'] = f"ERROR: {str(e)}"
                item['pred'] = None
                item['judge'] = False
                fout.write(json.dumps(item, ensure_ascii=False) + '\n')
                fout.flush()
            continue


def main(main_args = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", "-s", type=str, default=None, help="保存结果的目录")
    parser.add_argument("--dataset", "-d", type=str, default="env_setup", help="数据集名称")
    parser.add_argument("--task", "-t", type=str, default="plan", help="任务名称")
    parser.add_argument("--model", "-m", type=str, default="Qwen3-1.7B-Base", help="模型名称或路径")
    parser.add_argument("--backend", "-b", type=str, default="hf", choices=["hf", "vllm", "sglang"], help="选择推理后端: hf, vllm, sglang")
    parser.add_argument("--tensor_parallel_size", type=int, default=2, help="vLLM的张量并行大小")
    parser.add_argument("--batch_size", type=int, default=None, help="批量处理的大小（用于hf和vllm）")
    parser.add_argument("--max_workers", type=int, default=32, help="SGLang API的最大并发线程数")
    parser.add_argument("--no_use_batch", action="store_true", help="是否不使用批量处理模式")
    parser.add_argument("--eval", action="store_true", help="是否进行评估")
    args = parser.parse_args(main_args)
    if args.save_dir is None:
        args.save_dir = "results-randomized" if RANDOMIZE_PROMPT else "results"
    print("save_dir", args.save_dir)

    if args.backend == "sglang":
        URL = args.model
        client = OpenAI(base_url=URL, api_key="None")
        _model = list(client.models.list())[0]
        args.model = _model.id
        max_model_len = _model.max_model_len
        if args.batch_size is None:
            args.batch_size = 500
    else:
        if args.batch_size is None:
            args.batch_size = 64

    print(args)

    # 创建输出目录
    output_dir = os.path.join(args.save_dir, args.dataset, args.task)
    os.makedirs(output_dir, exist_ok=True)

    model_name_suffix = "-".join(args.model.split("/")[-2:])
    print(model_name_suffix)
    out_file = os.path.join(output_dir, f"{model_name_suffix}.jsonl")

    # 加载数据
    data_file_path = f'../data/{args.dataset}/{args.task}/input_data.jsonl'
    try:
        with open(data_file_path, 'r', encoding='utf-8') as f:
            data_all = [json.loads(line) for line in f]
    except FileNotFoundError:
        print(f"错误: 数据文件 '{data_file_path}' 未找到。请检查路径。")
        return

    # 缓存处理，避免重复预测
    has_data = {}
    if os.path.exists(out_file):
        with open(out_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if not r['output']:
                        continue
                    has_data[r["uuid"]] = True
                except (json.JSONDecodeError, KeyError):
                    continue # 忽略格式不正确的行

    data_to_process = [item for item in data_all if item.get("uuid") not in has_data]

    if data_to_process:

        # --- 根据后端初始化模型和分词器 ---
        model_path = model_map.get(args.model, args.model)

        print(f"正在从 '{model_path}' 加载Tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        model_objects = {'tokenizer': tokenizer}
        query_func = None
        query_func_batch = None

        print(f"使用后端: {args.backend}")
        if args.backend == 'hf':
            print("正在加载模型到Hugging Face Transformers...")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                attn_implementation="flash_attention_2",
                trust_remote_code=True
            )
            model_objects['model'] = model
            query_func = query_hf
            query_func_batch = query_hf_batch
        elif args.backend == 'vllm':
            print("正在加载模型到vLLM...")

            # 动态获取模型的最大序列长度和架构参数
            try:
                import json as json_module
                config_path = os.path.join(model_path, 'config.json')
                with open(config_path, 'r') as f:
                    model_config = json_module.load(f)
                max_position_embeddings = model_config.get('max_position_embeddings', 32768)
                num_attention_heads = model_config.get('num_attention_heads', 32)
                vocab_size = model_config.get('vocab_size', 32000)
                print(f"模型最大位置编码长度: {max_position_embeddings}")
                print(f"注意力头数: {num_attention_heads}")
                print(f"词汇表大小: {vocab_size}")
            except Exception as e:
                print(f"无法读取模型配置，使用默认值: {e}")
                max_position_embeddings = 32768
                num_attention_heads = 32
                vocab_size = 32000

            # 动态调整tensor_parallel_size以确保兼容性
            original_tp_size = args.tensor_parallel_size
            compatible_tp_size = original_tp_size

            # 找到一个兼容的tensor_parallel_size
            for tp_size in [original_tp_size, original_tp_size // 2, original_tp_size // 3, original_tp_size // 4, 2, 1]:
                if tp_size <= 0:
                    continue
                # 检查注意力头数和词汇表大小是否都能被tp_size整除
                heads_divisible = num_attention_heads % tp_size == 0
                vocab_divisible = vocab_size % tp_size == 0
                print(f"检查 tp_size={tp_size}: heads({num_attention_heads})%{tp_size}={num_attention_heads % tp_size}, vocab({vocab_size})%{tp_size}={vocab_size % tp_size}")
                if heads_divisible and vocab_divisible:
                    compatible_tp_size = tp_size
                    break

            if compatible_tp_size != original_tp_size:
                print(f"警告: 原始tensor_parallel_size={original_tp_size}与模型不兼容")
                print(f"自动调整为tensor_parallel_size={compatible_tp_size}")

            model = LLM(
                model=model_path,
                tensor_parallel_size=compatible_tp_size,
                gpu_memory_utilization=0.3,  # 降低GPU内存利用率
                trust_remote_code=True,
                max_model_len=max_position_embeddings
            )
            model_objects['model'] = model
            query_func = query_vllm
            query_func_batch = query_vllm_batch
        elif args.backend == 'sglang':
            print(f"正在初始化SGLang API客户端，目标URL: {URL}")
            model_objects['client'] = {'base_url': URL, 'api_key': 'None'}
            model_objects['model_name'] = args.model # SGLang API使用模型名
            model_objects['max_model_len'] = max_model_len
            query_func = query_sglang
            query_func_batch = query_sglang_batch
        else:
            raise ValueError(f"无效的后端: {args.backend}")

        # --- 执行预测 ---
        with open(out_file, 'a', encoding='utf-8') as fout:
            if not args.no_use_batch:
                print(f"使用批量处理模式，batch_size={args.batch_size}")
                if args.backend == 'sglang':
                    print(f"SGLang使用多线程并发，max_workers={args.max_workers}")
                get_pred_batch(data_to_process, query_func_batch, model_objects, args, fout)
            else:
                print("使用单样本处理模式")
                get_pred(data_to_process, query_func, model_objects, args, fout)
        print(f"预测完成，结果已保存到: {out_file}")
    else:
        print(f"{out_file} 所有数据都已处理过，没有新的数据需要预测。")

    if args.eval:
        print("开始计算分数")
        if args.dataset == "env_setup":
            from get_results.env_setup import main as env_setup_main
            r = env_setup_main(folder_path=output_dir, write=False)
        elif args.dataset == "deepresearch":
            from get_results.deepresearch import main as deepresearch_main
            r = deepresearch_main(folder_path=output_dir, write=False)
        elif args.dataset == "issue_fix":
            from get_results.issue_fix import main as issue_fix_main
            r = issue_fix_main(folder_path=output_dir, write=False)
        print(r)
        print(model_name_suffix, r.get(model_name_suffix, None))

if __name__ == "__main__":
    main()
