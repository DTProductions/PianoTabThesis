import pandas as pd
from inference_pipeline.serialization import ResponseInformation, generate_query
import subprocess
import sys
from pathlib import Path
import math
from feature_extraction.helpers.constants import SPLITS_DIR, GEMMA2_RESULTS_DIR, QWEN3_RESULTS_DIR, MISTRAL_RESULTS_DIR
import matplotlib.pyplot as plt


def review_heuristic_failures(joined_responses: str, output: str):
    responses = ResponseInformation.load_all(joined_responses)
    if Path(output).exists():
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

def calculate_metrics(reviewed_responses: str, test_df: pd.DataFrame) -> dict:
    '''Calculates the metrics for a specific experiment.
    
    Args:
        reviewed_responses: Jsonl file with responses.
        test_df: Dataframe loaded with all test data, including all rows and columns.
    '''
    responses = ResponseInformation.load_all(reviewed_responses)
    print(f"{len(responses)} responses loaded")

    unique_predictions = set()
    invalid_count = 0
    squared_differences = []

    expected = []
    predicted = []
    for response in responses:
        single_record_df = test_df.iloc[[response.prompt_information.id]]
        expected_difficulty = single_record_df["difficulty"].iloc[0]

        dropped_df = single_record_df.drop(columns=["difficulty", "piece"])
        # Used to ensure that pandas' indexing is correct
        if generate_query(dropped_df) != response.prompt_information.generated_prompt.query:
            print("Wrong index")
            return

        # predicted_number may still be None if the LLM fails to output a number
        if response.predicted_number == None:
            invalid_count += 1
        else:
            unique_predictions.add(response.predicted_number)
            squared_differences.append((expected_difficulty - response.predicted_number)**2)

            expected.append(expected_difficulty)
            predicted.append(response.predicted_number)

    if not squared_differences:
        raise ValueError("No valid predictions available for metric calculation.")

    mse = sum(squared_differences) / len(squared_differences)

    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "unique_predictions": unique_predictions,
        "invalid_count": invalid_count,
        "expected": expected,
        "predicted": predicted
    }

def generate_actual_vs_predicted_plot(expected: list[float], predicted: list[float], model: str) -> None:
    plt.scatter(expected, predicted)

    plt.xlim(0, 10)
    plt.ylim(0, 10)
    plt.plot([0, 10], [0, 10], linestyle="--")

    plt.xlabel("Dificuldade real")
    plt.ylabel("Dificuldade predita")
    plt.title(f"Dificuldade Real vs. Dificuldade Predita ({model})")

    plt.show()

def generate_split_distribution_graph(expected: list[float]) -> None:
    counts = [expected.count(i) for i in range(11)]

    plt.bar(range(11), counts)

    plt.xlabel("Dificuldade")
    plt.ylabel("Quantidade de músicas")
    plt.title(f"Distribuição do Split de Treinamento")

    plt.xticks(range(11))
    plt.show()

def main():
    if sys.argv[1] not in ["review", "metrics"]:
        print("Invalid arguments. Usage: python evaluation.py [review, metrics] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return
    
    if sys.argv[2] != "--model":
        print("Invalid arguments. Usage: python evaluation.py [review, metrics] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return
    
    if sys.argv[3] not in ["gemma2", "qwen3", "mistral"]:
        print("Invalid arguments. Usage: python evaluation.py [review, metrics] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return

    if sys.argv[4] != "--split":
        print("Invalid arguments. Usage: python evaluation.py [review, metrics] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return

    if sys.argv[5] not in ["0", "1", "2", "3", "4"]:
        print("Invalid arguments. Usage: python evaluation.py [review, metrics] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]")
        return

    MODEL_DIRS = {
        "gemma2": GEMMA2_RESULTS_DIR,
        "qwen3": QWEN3_RESULTS_DIR,
        "mistral": MISTRAL_RESULTS_DIR
    }

    MODEL_NAMES = {
        "gemma2": "gemma-2-2b-it",
        "qwen3": "Qwen3-4B-Instruct-2507",
        "mistral": "Mistral-7B-Instruct-v0.2"
    }

    command = sys.argv[1]
    model_dir = MODEL_DIRS[sys.argv[3]]
    model_name = MODEL_NAMES[sys.argv[3]]
    split = sys.argv[5]

    reviewed_responses = f"{model_dir}/split_{split}/reviewed_responses.jsonl"
    if command == "review":
        print("Starting manual review...")
        input("Press enter to start")

        joined_responses = f"{model_dir}/split_{split}/joined_responses.jsonl"
        review_heuristic_failures(joined_responses, reviewed_responses)
    else:
        print("Calculating metrics...")

        test_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"
        test_df = pd.read_csv(test_csv)

        metrics = calculate_metrics(reviewed_responses, test_df)
        print(f"MSE: {round(metrics["mse"], 4)}")
        print(f"RMSE: {round(metrics["rmse"], 4)}")
        print(f"Unique predictions count: {len(metrics["unique_predictions"])}")
        print(f"Invalid numbers: {metrics["invalid_count"]}")
        generate_actual_vs_predicted_plot(expected=metrics["expected"], predicted=metrics["predicted"], model=model_name)
        generate_split_distribution_graph(expected=metrics["expected"])

if __name__ == "__main__":
    main()