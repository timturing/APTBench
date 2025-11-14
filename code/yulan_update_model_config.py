import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ["DATASET_START"] = "E"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="/mnt/yulan_pretrain/gaoyanzipeng/models/distill")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    # walk 所有的 config.json
    result_dict = {}
    for config_path in Path(args.dir).rglob("model.safetensors"):
        model_dir = config_path.parent
        model_name = model_dir.parent.name + "-" + model_dir.name
        result_dict[model_name] = {
            "模型路径": model_dir.as_posix(),
        }
    print(result_dict)

    with open("/mnt/yulan_pretrain/pretrain-linear-moe/evaluation/APTBench/code/config/model2path.json", "r") as f:
        model2path = json.load(f)
    for model_name, model_path in result_dict.items():
        if model_name in model2path:
            if model2path[model_name] != model_path["模型路径"]:
                print(f"model {model_name} path mismatch: {model2path[model_name]} != {model_path['模型路径']}")
                if not args.overwrite:
                    continue
            model2path[model_name] = model_path["模型路径"]
        else:
            model2path[model_name] = model_path["模型路径"]

    with open("/mnt/yulan_pretrain/pretrain-linear-moe/evaluation/APTBench/code/config/model2path.json", "w") as f:
        json.dump(model2path, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()