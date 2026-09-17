from inference_pipeline.orchestrator import Pipeline
import sys
from inference_pipeline.serialization import ResponseInformation
from feature_extraction.helpers.constants import SPLITS_DIR, GEMMA2_RESULTS_DIR, QWEN3_RESULTS_DIR, MISTRAL_RESULTS_DIR
import pandas as pd

def main():
    if len(sys.argv) != 6:
        print("Invalid arguments. Usage: python run_experiments.py [initialize, resume, join] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return

    if sys.argv[1] not in ["initialize", "resume", "join"]:
        print("Invalid arguments. Usage: python run_experiments.py [initialize, resume, join] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return

    if sys.argv[2] != "--model":
        print("Invalid arguments. Usage: python run_experiments.py [initialize, resume, join] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return

    if sys.argv[3] not in ["gemma2", "qwen3", "mistral"]:
        print("Invalid arguments. Usage: python run_experiments.py [initialize, resume, join] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return

    if sys.argv[4] != "--split":
        print("Invalid arguments. Usage: python run_experiments.py [initialize, resume, join] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return

    if sys.argv[5] not in ["0", "1", "2", "3", "4"]:
        print("Invalid arguments. Usage: python run_experiments.py [initialize, resume, join] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return

    MODEL_IDS = {
        "gemma2": "google/gemma-2-2b-it",
        "qwen3": "Qwen/Qwen3-4B-Instruct-2507",
        "mistral": "mistralai/Mistral-7B-Instruct-v0.2"
    }
    MODEL_DIRS = {
        "gemma2": GEMMA2_RESULTS_DIR,
        "qwen3": QWEN3_RESULTS_DIR,
        "mistral": MISTRAL_RESULTS_DIR
    }

    command = sys.argv[1]

    model = MODEL_IDS[sys.argv[3]]
    model_dir = MODEL_DIRS[sys.argv[3]]

    split = sys.argv[5]

    checkpoint_output = f"{model_dir}/split_{split}/checkpoint.json"
    responses_dir = f"{model_dir}/split_{split}/responses"

    if command == "initialize":
        train_csv = f"{SPLITS_DIR}/{split}/experiment_train.csv"
        test_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"

        train_df = pd.read_csv(train_csv).drop(columns=["piece"])
        test_df = pd.read_csv(test_csv).drop(columns=["piece", "difficulty"])

        prompts_output = f"{model_dir}/split_{split}/prompts.jsonl"
        prefixes_output = f"{model_dir}/split_{split}/prefixes.json"

        pipeline = Pipeline(model=model)
        pipeline.initialize_checkpoint(
            train=train_df,
            test=test_df,
            prompts_output=prompts_output,
            responses_path=responses_dir,
            prefixes_output=prefixes_output,
            checkpoint_output=checkpoint_output
        )
    elif command == "resume":
        pipeline = Pipeline(model=model)
        pipeline.resume_checkpoint(checkpoint_path=checkpoint_output)
    else:
        joined_responses = f"{model_dir}/split_{split}/joined_responses.jsonl"
        ResponseInformation.join_files(directory=responses_dir, output=joined_responses)

if __name__ == "__main__":
    main()