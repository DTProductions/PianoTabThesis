from research.inference_pipeline.orchestrator import Pipeline
from research.inference_pipeline.serialization import ResponseInformation
from research.inference_pipeline.constants import GEMMA2_RESULTS_DIR, QWEN3_RESULTS_DIR, MISTRAL_RESULTS_DIR
import argparse
from piano_tab.dataset.PianoTabDataset import PianoTabDataset
from research.config.project_constants import PROJECT_ROOT

DATASET = PianoTabDataset(PROJECT_ROOT / "dataset")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["initialize", "resume", "join"], required=True)
    parser.add_argument("--model", choices=["gemma2", "qwen3", "mistral"], required=False)
    parser.add_argument("--fold", type=int, choices=range(DATASET.folds), required=False)
    return parser.parse_args()

def main():
    args = parse_args()

    MODEL_IDS = {
        "gemma2": "google/gemma-2-2b-it",
        "qwen3": "Qwen/Qwen3-4B-Instruct-2507",
        "mistral": "mistralai/Mistral-7B-Instruct-v0.2"
    }
    
    MODEL_DIRS = {
        "gemma2": str(GEMMA2_RESULTS_DIR),
        "qwen3": str(QWEN3_RESULTS_DIR),
        "mistral": str(MISTRAL_RESULTS_DIR)
    }

    model = MODEL_IDS[args.model]
    model_dir = MODEL_DIRS[args.model]

    checkpoint_output = f"{model_dir}/fold_{args.fold}/checkpoint.json"
    responses_dir = f"{model_dir}/fold_{args.fold}/responses"

    if args.command == "initialize":
        train_df = DATASET.get_train_split(fold=args.fold, quantized=False).drop(columns=["piece"])
        test_df = DATASET.get_test_split(fold=args.fold, quantized=False).drop(columns=["piece", "difficulty"])

        prompts_output = f"{model_dir}/fold_{args.fold}/prompts.jsonl"
        prefixes_output = f"{model_dir}/fold_{args.fold}/prefixes.json"

        pipeline = Pipeline(model=model)
        pipeline.initialize_checkpoint(
            train=train_df,
            test=test_df,
            prompts_output=prompts_output,
            responses_path=responses_dir,
            prefixes_output=prefixes_output,
            checkpoint_output=checkpoint_output
        )
    elif args.command == "resume":
        pipeline = Pipeline(model=model)
        pipeline.resume_checkpoint(checkpoint_path=checkpoint_output)
    else:
        joined_responses = f"{model_dir}/fold_{args.fold}/joined_responses.jsonl"
        ResponseInformation.join_files(directory=responses_dir, output=joined_responses)

if __name__ == "__main__":
    main()