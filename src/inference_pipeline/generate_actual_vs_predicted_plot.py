import matplotlib.pyplot as plt
import argparse
from feature_extraction.helpers.constants import PROJECT_ROOT, SPLITS_DIR, GEMMA2_RESULTS_DIR, QWEN3_RESULTS_DIR, MISTRAL_RESULTS_DIR
import pandas as pd
from inference_pipeline.serialization import ResponseInformation, generate_query

def generate_actual_vs_predicted_plot(expected: list[float], predicted: list[float], model: str, lang: str) -> None:
    plt.scatter(expected, predicted)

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
        "--lang",
        choices=["pt", "en"],
        required=True
    )

    parser.add_argument(
        "--split",
        type=int,
        choices=range(5),
        required=True,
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

def main():
    args = parse_args()

    if args.model == "autogluon":
        predictions_df = pd.read_csv(str(PROJECT_ROOT / f"benchmark/splits/{args.split}/non_quantized_extreme_TabDPT_r1_BAG_L1_predictions.csv"))

        predicted = predictions_df["predicted"].tolist()
        expected = predictions_df["expected"].tolist()

        generate_actual_vs_predicted_plot(expected, predicted, "Autogluon", args.lang)
        return

    test_csv = f"{SPLITS_DIR}/{args.split}/experiment_test.csv"
    test_df = pd.read_csv(test_csv)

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

    reviewed_responses = f"{MODEL_DIRS[args.model]}/split_{args.split}/reviewed_responses.jsonl"
    responses = ResponseInformation.load_all(reviewed_responses)

    predicted, expected = expected_predicted_responses(responses, test_df)
    generate_actual_vs_predicted_plot(expected, predicted, MODEL_NAMES[args.model], args.lang)

if __name__ == "__main__":
    main()
