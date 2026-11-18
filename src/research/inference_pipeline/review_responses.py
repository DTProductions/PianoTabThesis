from research.inference_pipeline.serialization import ResponseInformation
import subprocess
from pathlib import Path
from research.inference_pipeline.constants import GEMMA2_RESULTS_DIR, QWEN3_RESULTS_DIR, MISTRAL_RESULTS_DIR
import argparse

def review_heuristic_failures(joined_responses: str | Path, output: str | Path) -> None:
    '''Starts a prompt-based manual response review process to extract the predictions from the responses.

    Requires a bash terminal to run properly. Use Git Bash if executing on Windows.

    Args:
        joined_responses: The file whose responses need verification.
        output: The file where the reviewed responses will be saved to.
    '''
    output = Path(output)
    responses = ResponseInformation.load_all(joined_responses)
    if output.exists():
        processed_ids = {response.prompt_information.id for response in ResponseInformation.load_all(output)}
    else:
        processed_ids = set()

    string_number_mappings = {}
    for response in responses:
        if response.prompt_information.id in processed_ids:
            continue

        if response.predicted_number == None:
            if response.response in string_number_mappings:
                response.predicted_number = string_number_mappings[response.response]
            else:
                subprocess.run(["clear"])
                print(f"response: {response.response}")

                while True:
                    try:
                        user_input = input("Type the number ('n' if no number is present): ")
                        if user_input == "n":
                            number_input = None
                        else:
                            number_input = float(user_input)
                        break
                    except ValueError:
                        print("Please enter a valid number or 'n'.")

                response.predicted_number = number_input
                string_number_mappings[response.response] = number_input

        # Append response to output file
        response.save(output)
        processed_ids.add(response.prompt_information.id)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gemma2", "qwen3", "mistral"], required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True,)
    return parser.parse_args()

def main():
    args = parse_args()

    MODEL_DIRS = {
        "gemma2": GEMMA2_RESULTS_DIR,
        "qwen3": QWEN3_RESULTS_DIR,
        "mistral": MISTRAL_RESULTS_DIR
    }

    reviewed_responses = MODEL_DIRS[args.model] / f"fold_{args.fold}" / "reviewed_responses.jsonl"
    joined_responses = MODEL_DIRS[args.model] / f"fold_{args.fold}" / "joined_responses.jsonl"
    
    print("Starting manual review...")
    input("Press enter to start")
    review_heuristic_failures(joined_responses, reviewed_responses)

if __name__ == "__main__":
    main()