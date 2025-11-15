import os
import sys

os.environ['UPLOAD_TO_FEISHU'] = '1'
path = os.path.dirname(os.path.abspath(__file__))
os.chdir(path)
os.environ['PYTHONPATH'] = f"{path}:" + os.environ.get('PYTHONPATH', "")

from advanced_results_converter import main as upload_main
from predict import main as predict_main

if __name__ == "__main__":
    model = sys.argv[1]
    if not model.startswith("http"):
        model = "http://0.0.0.0:" + model + "/v1"
    print(model)

    DATASET = "deepresearch"
    for task in ["plan_en", "plan_zh", "summ_ans_en", "summ_ans_zh", "openend_plan_en", "openend_citation_en", "openend_citation_zh", "openend_quality_en", "openend_quality_zh"]:
        predict_main(["-t", task, "-d", DATASET, "-m", model, "-b", "sglang"])

    DATASET = "env_setup"
    for task in ["plan", "action", "error"]:
        predict_main(["-t", task, "-d", DATASET, "-m", model, "-b", "sglang"])

    DATASET = "issue_fix"
    for task in ["locate", "fix_patch", "plan", "tool_call", "test_patch"]:
        predict_main(["-t", task, "-d", DATASET, "-m", model, "-b", "sglang"])

    upload_main(["--formats", "pivot", "--update"])
