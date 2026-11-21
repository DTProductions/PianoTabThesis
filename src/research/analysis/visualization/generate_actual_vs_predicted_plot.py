import matplotlib.pyplot as plt
import argparse
from collections import Counter
from research.analysis.integration.results_provider import ResultsProvider
from pathlib import Path
from research.analysis.visualization.constants import GRAPHICS_DIR

RESULTS_PROVIDER = ResultsProvider()

def linear_interpolation(x1: float, y1: float, x2: float, y2: float, x: float) -> float:
    return y1 + ((x - x1) * (y2 - y1)) / (x2 - x1)

def generate_actual_vs_predicted_plot(expected: list[float], predicted: list[float], model: str, lang: str, save_path: Path) -> None:
    counts = Counter(zip(expected, predicted))

    min_count = min(counts.values())
    max_count = max(counts.values())

    sizes = []
    x_coords = []
    y_coords = []
    for point in counts:
        x_coords.append(point[0])
        y_coords.append(point[1])
        if min_count == max_count:
            size = 10
        else:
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

    plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")

def expected_predicted_responses(llm: str, fold: int) -> tuple[list[float], list[float]]:
    '''Loads all predictions from LLM responses and matches them to their respective expected values.

    Invalid predictions are ignored.

    Args:
        llm: the LLM whose predictions are matched to their respective expected values.
        fold: The speficic fold to extract from.
    
    Returns:
        a tuple in the format (predicted, expected)
    '''
    predictions = RESULTS_PROVIDER.get_llm_predictions(llm=llm, fold=fold)
    predictions = [
        (predicted, expected)
        for predicted, expected
        in predictions
        if predicted is not None
    ]

    all_predicted = []
    all_expected = []
    for predicted, expected in predictions:
        all_predicted.append(predicted)
        all_expected.append(expected)

    return (all_predicted, all_expected)

def load_actual_and_predicted_across_folds(model: str, within_one=False) -> tuple[list[float], list[float]]:
    '''Load predictions and expected difficulty values across all five folds.

    Invalid predictions are ignored.

    Args:
        model: the model's name.
        within_one: If set to True, only predictions at most 1 level away will be loaded.

    Returns:
        A tuple containing (predicted, expected).
    '''
    all_predicted = []
    all_expected = []

    for fold in range(RESULTS_PROVIDER.dataset.folds):
        if within_one:
            fold_predicted, fold_expected = expected_predicted_responses(llm=model, fold=fold)

            filtered_predicted = []
            filted_expected = []

            for predicted, expected in zip(fold_predicted, fold_expected):
                if abs(predicted - expected) <= 1:
                    filtered_predicted.append(predicted)
                    filted_expected.append(expected)

            all_predicted.extend(filtered_predicted)
            all_expected.extend(filted_expected)
        else:
            fold_predicted, fold_expected = expected_predicted_responses(llm=model, fold=fold)

            all_predicted.extend(fold_predicted)
            all_expected.extend(fold_expected)

    return (all_predicted, all_expected)

def load_autogluon_predictions(preset: str, fold: int) -> tuple[list[float], list[float]]:
    '''Loads non quantized autogluon (predicted, expected) pairs for a specific preset and fold.'''
    all_predicted = []
    all_expected = []

    predictions = RESULTS_PROVIDER.get_autogluon_predictions(fold=fold, preset=preset, quantized=False)
    for predicted, expected in predictions:
        all_predicted.append(predicted)
        all_expected.append(expected)

    return (all_predicted, all_expected)

def load_autogluon_predictions_across_folds(preset: str) -> tuple[list[float], list[float]]:
    '''Loads non quantized autogluon (predicted, expected) pairs for a specific preset across all folds.'''

    all_predicted = []
    all_expected = []

    for fold in range(RESULTS_PROVIDER.dataset.folds):
        fold_predicted, fold_expected = load_autogluon_predictions(preset=preset, fold=fold)

        all_predicted.extend(fold_predicted)
        all_expected.extend(fold_expected)

    return (all_predicted, all_expected)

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
        "--fold",
        type=int,
        choices=range(RESULTS_PROVIDER.dataset.folds),
        required=False,
    )

    parser.add_argument(
        "--within-1",
        action="store_true",
    )

    return parser.parse_args()

def main():
    args = parse_args()

    if args.model == "autogluon":
        if args.fold is not None:
            predicted, expected = load_autogluon_predictions(preset=args.preset, fold=args.fold)
            save_path = GRAPHICS_DIR / "actual_vs_predicted" / f"actual_vs_predicted_autogluon_{args.preset}_fold_{args.fold}.pdf"
        else:
            predicted, expected = load_autogluon_predictions_across_folds(args.preset)
            save_path = GRAPHICS_DIR / "actual_vs_predicted" / f"actual_vs_predicted_autogluon_{args.preset}_all_folds.pdf"

        generate_actual_vs_predicted_plot(expected, predicted, "AutoGluon", args.lang, save_path)
        return

    MODEL_NAMES = {
        "gemma2": "gemma-2-2b-it",
        "qwen3": "Qwen3-4B-Instruct-2507",
        "mistral": "Mistral-7B-Instruct-v0.2"
    }

    if args.fold is not None:
        print(f"Loading Responses from fold {args.fold}")
        predicted, expected = expected_predicted_responses(llm=args.model, fold=args.fold)
        save_path = GRAPHICS_DIR / "actual_vs_predicted" / f"actual_vs_predicted_{MODEL_NAMES[args.model]}_fold_{args.fold}.pdf"
    else:
        print("Loading all folds")
        predicted, expected = load_actual_and_predicted_across_folds(args.model, within_one=args.within_1)
        save_path = GRAPHICS_DIR / "actual_vs_predicted" / f"actual_vs_predicted_{MODEL_NAMES[args.model]}_all_folds.pdf"

    generate_actual_vs_predicted_plot(expected, predicted, MODEL_NAMES[args.model], args.lang, save_path)

if __name__ == "__main__":
    main()
