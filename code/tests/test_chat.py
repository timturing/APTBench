import json
import multiprocessing as mp
from functools import partial

import numpy as np
import openai
import requests

port = 26829


def process_item(item, port, model):
    """处理单个数据项"""
    option_strategy = item["option_strategy"]
    target_idx = list(option_strategy).index(item["answer"])

    # 为每个进程创建独立的客户端
    client = openai.OpenAI(base_url="http://0.0.0.0:{}/v1".format(port), api_key="None")

    token_length = requests.post(
        "http://0.0.0.0:{}/tokenize".format(port),
        json={"prompt": item["prompt"]}
    ).json()
    print(f"[Process {mp.current_process().pid}] Token count: {token_length['count']}")

    ppls = []
    for ch, d in option_strategy.items():
        prompt = item["prompt"] + ch + ")\n" + d["text"]

        response = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=1,
            temperature=0.0,
            logprobs=True,
            extra_body=dict(
                prompt_logprobs=1
            )
        )

        comp_logprobs = response.choices[0].prompt_logprobs[token_length["count"]:]
        comp_logprobs = [float(next(iter(x.values()))['logprob']) for x in comp_logprobs]
        ppl = np.exp(np.mean(comp_logprobs))
        ppls.append(ppl)
        print(f"[Process {mp.current_process().pid}] {ch} PPL: {ppl}")

    accuracy = 1 if ppls[target_idx] <= min(ppls) else 0
    print(f"[Process {mp.current_process().pid}] Ground Truth PPL: {ppls[target_idx]}, Accuracy: {accuracy}, Min PPL: {min(ppls)}")

    return {
        "ground_truth_ppl": ppls[target_idx],
        "accuracy": accuracy
    }


def main():
    with open("/mnt/yulan_pretrain/pretrain-linear-moe/evaluation/APTBench/code/results-randomized/deepresearch/openend_plan_en/Distilled-gdn-s4096-mix10b-token9.2b-CPT-comb2b-2.6b-lr-2e-5-7e-7-bs-1-gbs-256-seqlen-16384-rope-490000-hf.jsonl") as f:
        data = []
        for line in f:
            data.append(json.loads(line))

    # 获取模型名称（在主进程中）
    client = openai.OpenAI(base_url="http://0.0.0.0:{}/v1".format(port), api_key="None")
    model = list(client.models.list())[0].id

    # 使用多进程处理
    num_processes = 32
    print(f"Using {num_processes} processes")

    # 创建处理函数，固定port和model参数
    process_func = partial(process_item, port=port, model=model)

    # 使用进程池并行处理
    with mp.Pool(processes=num_processes) as pool:
        results = pool.map(process_func, data)

    # 收集结果
    ground_truth_ppls = [r["ground_truth_ppl"] for r in results]
    acc = [r["accuracy"] for r in results]

    print("Average Ground Truth PPL:", np.mean(ground_truth_ppls))
    print("Average Accuracy:", np.mean(acc))


if __name__ == "__main__":
    main()
