import matplotlib.pyplot as plt
import argparse
from feature_extraction.helpers.constants import PROJECT_ROOT, SPLITS_DIR, GEMMA2_RESULTS_DIR, QWEN3_RESULTS_DIR, MISTRAL_RESULTS_DIR, AUTOGLUON_RESULTS_DIR
import pandas as pd
from inference_pipeline.serialization import ResponseInformation, generate_query
from collections import Counter

def linear_interpolation(x1: float, y1: float, x2: float, y2: float, x: float) -> float:
    return y1 + ((x - x1) * (y2 - y1)) / (x2 - x1)

def generate_actual_vs_predicted_plot(expected: list[float], predicted: list[float], model: str, lang: str) -> None:
    counts = Counter(zip(expected, predicted))

    min_count = min(counts.values())
    max_count = max(counts.values())

    sizes = []
    x_coords = []
    y_coords = []
    for point in counts:
        x_coords.append(point[0])
        y_coords.append(point[1])
        size = linear_interpolation(min_count, 10, max_count, 500, counts[point])
        sizes.append(size)

    plt.scatter(x_coords, y_coords, s=sizes, color="steelblue", alpha=1)

    max_difficulty = max(max(expected), max(predicted))

    plt.xlim(0, max_difficulty)
    plt.ylim(0, max_difficulty)
    plt.plot([0, max_difficulty], [0, max_difficulty], linestyle="--")

    if lang == "pt":
        plt.xlabel("Dificuldade Real")
        plt.ylabel("Dificuldade Predita")
        plt.title(f"Dificuldade Real vs. Dificuldade Predita ({model})")
    elif lang == "en":
        plt.xlabel("Actual Difficulty")
        plt.ylabel("Predicted Difficulty")
        plt.title(f"Actual vs. Predicted Difficulty ({model})")

    plt.show()

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["gemma2", "qwen3", "mistral", "autogluon"],
        required=True
    )

    parser.add_argument(
        "--preset",
        choices=["medium", "high", "good", "best", "extreme"],
        required=False
    )

    parser.add_argument(
        "--lang",
        choices=["pt", "en"],
        required=True
    )

    parser.add_argument(
        "--split",
        type=int,
        choices=range(5),
        required=False,
    )

    parser.add_argument(
        "--within-1",
        action="store_true",
    )

    return parser.parse_args()

def expected_predicted_responses(responses: list[ResponseInformation], test_df: pd.DataFrame) -> tuple[list[float], list[float]]:
    '''Loads all predictions from LLM responses and matches them to their respective expected values.

    Invalid predictions are ignored.

    Args:
        responses: the LLM responses whose predictions are matched to their respective expected values.
        test_df: Dataframe loaded with all test data, including all rows and columns.
    
    Returns:
        a tuple in the format (predicted, expected)
    '''
    expected = []
    predicted = []
    for response in responses:
        if response.predicted_number != None:
            single_record_df = test_df.iloc[[response.prompt_information.id]]
            expected_difficulty = single_record_df["difficulty"].iloc[0]

            dropped_df = single_record_df.drop(columns=["difficulty", "piece"])
            # Used to ensure that pandas' indexing is correct
            if generate_query(dropped_df) != response.prompt_information.generated_prompt.query:
                print("Wrong index")
                return

            expected.append(expected_difficulty)
            predicted.append(response.predicted_number)

    return (predicted, expected)

def load_actual_and_predicted_across_splits(model: str, within_one=False) -> tuple[list[float], list[float]]:
    '''Load predictions and expected difficulty values across all five splits.

    Invalid predictions are ignored.

    Args:
        model: the model's name.
        within_one: If set to True, only predictions at most 1 level away will be loaded.

    Returns:
        A tuple containing (predicted, expected).
    '''
    all_predicted = []
    all_expected = []

    for split in range(5):
        reviewed_responses = f"{model}/split_{split}/reviewed_responses.jsonl"
        responses = ResponseInformation.load_all(reviewed_responses)

        test_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"
        test_df = pd.read_csv(test_csv)

        if within_one:
            split_predicted, split_expected = expected_predicted_responses(responses, test_df)

            filtered_predicted = []
            filted_expected = []

            for predicted, expected in zip(split_predicted, split_expected):
                if abs(predicted - expected) <= 1:
                    filtered_predicted.append(predicted)
                    filted_expected.append(expected)

            all_predicted.extend(filtered_predicted)
            all_expected.extend(filted_expected)
        else:
            split_predicted, split_expected = expected_predicted_responses(responses, test_df)

            all_predicted.extend(split_predicted)
            all_expected.extend(split_expected)

    return (all_predicted, all_expected)

def load_autogluon_predictions(preset: str) -> tuple[list[float], list[float]]:
    '''Loads non quantized autogluon (expected, predicted) pairs for a specific preset across all folds.'''

    all_predicted = []
    all_expected = []

    for fold in range(5):
        predictions_df = pd.read_csv(f"{AUTOGLUON_RESULTS_DIR}/split_{fold}/{preset}/predictions.csv")

        predicted = predictions_df["predicted"].tolist()
        expected = predictions_df["expected"].tolist()

        all_predicted.extend(predicted)
        all_expected.extend(expected)

    return (all_predicted, all_expected)

def main():
    args = parse_args()

    if args.model == "autogluon":
        if args.split is not None:
            predictions_df = pd.read_csv(f"{AUTOGLUON_RESULTS_DIR}/split_{args.split}/{args.preset}/predictions.csv")
            predicted = predictions_df["predicted"].tolist()
            expected = predictions_df["expected"].tolist()
        else:
            predicted, expected = load_autogluon_predictions(args.preset)

        generate_actual_vs_predicted_plot(expected, predicted, "AutoGluon", args.lang)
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

    if args.split is not None:
        print(f"Loading Responses from split {args.split}")
        test_csv = f"{SPLITS_DIR}/{args.split}/experiment_test.csv"
        test_df = pd.read_csv(test_csv)

        reviewed_responses = f"{MODEL_DIRS[args.model]}/split_{args.split}/reviewed_responses.jsonl"
        responses = ResponseInformation.load_all(reviewed_responses)

        predicted, expected = expected_predicted_responses(responses, test_df)
    else:
        print("Loading all splits")
        predicted, expected = load_actual_and_predicted_across_splits(MODEL_DIRS[args.model], within_one=args.within_1)

    generate_actual_vs_predicted_plot(expected, predicted, MODEL_NAMES[args.model], args.lang)

if __name__ == "__main__":
    main()
