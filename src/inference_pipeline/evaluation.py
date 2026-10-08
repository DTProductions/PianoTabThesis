import pandas as pd
from inference_pipeline.serialization import ResponseInformation, generate_query
import subprocess
import sys
from pathlib import Path
import math
from feature_extraction.helpers.constants import SPLITS_DIR, GEMMA2_RESULTS_DIR, QWEN3_RESULTS_DIR, MISTRAL_RESULTS_DIR
from scipy.stats import spearmanr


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

class MetricsEvaluator:
    def __init__(self, predictions: list[tuple[float | None, float]]):
        '''
        Args:
            predictions: list of tuples in the format (prediction, expected)
        '''
        self.predictions = predictions

    @classmethod
    def from_reviewed_responses(cls, test_csv: str, reviewed_responses: str) -> "MetricsEvaluator":
        test_df = pd.read_csv(test_csv)
        responses = ResponseInformation.load_all(reviewed_responses)
        print(f"{len(responses)} responses loaded")

        predictions = []
        for response in responses:
            single_record_df = test_df.iloc[[response.prompt_information.id]]
            expected_difficulty = single_record_df["difficulty"].iloc[0]

            dropped_df = single_record_df.drop(columns=["difficulty", "piece"])
            # Used to ensure that pandas' indexing is correct
            if generate_query(dropped_df) != response.prompt_information.generated_prompt.query:
                raise ValueError("Generated query does not match the expected query. Wrong indexing detected")
            
            predictions.append((response.predicted_number, expected_difficulty))

        return cls(predictions)

    @classmethod
    def from_mean(cls, test_csv: str, train_csv: str) -> "MetricsEvaluator":
        test_df = pd.read_csv(test_csv)
        train_df = pd.read_csv(train_csv)

        mean_difficulty = train_df["difficulty"].mean()

        predictions = [(mean_difficulty, expected) for expected in test_df["difficulty"]]
        return cls(predictions)
    
    @classmethod
    def from_most_frequent_grade(cls, test_csv: str, train_csv: str) -> "MetricsEvaluator":
        test_df = pd.read_csv(test_csv)
        train_df = pd.read_csv(train_csv)

        most_frequent_level = train_df["difficulty"].mode()[0]

        predictions = [(most_frequent_level, expected) for expected in test_df["difficulty"]]
        return cls(predictions)

    def mse(self) -> float:
        squared_differences = []
        for prediction, expected_difficulty in self.predictions:
            if prediction != None:
                squared_differences.append((expected_difficulty - prediction)**2)

        mse = sum(squared_differences) / len(squared_differences)
        return mse

    def mae(self) -> float:
        absolute_differences = []
        for prediction, expected_difficulty in self.predictions:
            if prediction != None:
                absolute_differences.append(abs(expected_difficulty - prediction))

        mae = sum(absolute_differences) / len(absolute_differences)
        return mae

    def accuracy_within_1(self) -> float:
        within_1 = 0
        total = 0
        for prediction, expected_difficulty in self.predictions:
            if prediction != None:
                if abs(expected_difficulty - prediction) <= 1:
                    within_1 += 1
                total += 1

        accuracy = within_1 / total
        return accuracy

    def spearmanr(self) -> float:
        predictions = []
        expected = []
        for prediction, expected_difficulty in self.predictions:
            if prediction is not None:
                predictions.append(prediction)
                expected.append(expected_difficulty)

        return spearmanr(predictions, expected).statistic

    def unique_predictions(self) -> set[float]:
        unique_predictions = set()
        for prediction, _ in self.predictions:
            if prediction != None:
                unique_predictions.add(prediction)

        return unique_predictions

    def invalid_responses(self) -> int:
        invalid_count = 0
        for prediction, _ in self.predictions:
            if prediction == None:
                invalid_count += 1

        return invalid_count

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

    command = sys.argv[1]
    model_dir = MODEL_DIRS[sys.argv[3]]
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
                
        evaluator = MetricsEvaluator.from_reviewed_responses(test_csv, reviewed_responses)
        print("---------------LLM metrics------------")
        mse = evaluator.mse()
        rmse = math.sqrt(mse)
        mae = evaluator.mae()
        acc1 = evaluator.accuracy_within_1()
        spearmanr = evaluator.spearmanr()
        unique_predictions = evaluator.unique_predictions()
        invalid_predictions = evaluator.invalid_responses()

        print(f"MSE: {round(mse, 4)}")
        print(f"RMSE: {round(rmse, 4)}")
        print(f"MAE: {round(mae, 4)}")
        print(f"spearmanr: {round(spearmanr, 4)}")
        print(f"ACC1: {round(acc1, 4)}")
        print(f"Unique predictions count: {len(unique_predictions)}")
        print(f"Invalid numbers: {invalid_predictions}")

if __name__ == "__main__":
    main()