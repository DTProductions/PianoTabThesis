import argparse
from feature_extraction.helpers.constants import SPLITS_DIR, GEMMA2_RESULTS_DIR, QWEN3_RESULTS_DIR, MISTRAL_RESULTS_DIR, AUTOGLUON_RESULTS_DIR, AUTOGLUON_QUANTIZED_RESULTS_DIR
from evaluation.evaluators import MetricsEvaluator
from evaluation.metrics import CrossValidationMetrics, SplitMetrics
import pandas as pd
from typing import Literal

PREDICTOR_DIRS = {
    "gemma2": GEMMA2_RESULTS_DIR,
    "qwen3": QWEN3_RESULTS_DIR,
    "mistral": MISTRAL_RESULTS_DIR,
    "autogluon": AUTOGLUON_RESULTS_DIR,
    "autogluon_quantized": AUTOGLUON_QUANTIZED_RESULTS_DIR
}

def print_cross_validation_metrics(metrics: CrossValidationMetrics, predictor: str) -> None:
    print(f"------------Cross Validation Metrics ({predictor})------------")
    print(f"MSE: {round(metrics.mse.mean, 2)} | Deviation: {round(metrics.mse.deviation, 2)}")
    print(f"RMSE: {round(metrics.rmse.mean, 2)} | Deviation: {round(metrics.rmse.deviation, 2)}")
    print(f"MAE: {round(metrics.mae.mean, 2)} | Deviation: {round(metrics.mae.deviation, 2)}")
    print(f"spearmanr: {round(metrics.spearmanr.mean, 2)} | Deviation: {round(metrics.spearmanr.deviation, 2)}")
    print(f"ACC1: {round(metrics.acc1.mean, 4)} | Deviation: {round(metrics.acc1.deviation, 4)}")
    print(f"Unique Predictions Count: {round(metrics.unique.mean, 2)} | Deviation: {round(metrics.unique.deviation, 2)}")
    print(f"Invalid Responses Count: {round(metrics.invalid.mean, 2)} | Deviation: {round(metrics.invalid.deviation, 2)}")

def print_split_metrics(metrics: SplitMetrics, predictor: str) -> None:
    print(f"------------Single Split Metrics ({predictor})------------")
    print(f"MSE: {round(metrics.mse, 2)}")
    print(f"RMSE: {round(metrics.rmse, 2)}")
    print(f"MAE: {round(metrics.mae, 2)}")
    print(f"spearmanr: {round(metrics.spearmanr, 2)}")
    print(f"ACC1: {round(metrics.acc1, 4)}")
    print(f"Unique Predictions Count: {round(metrics.unique, 2)}")
    print(f"Invalid Responses Count: {round(metrics.invalid, 2)}")

def cross_validate(evaluators: list[MetricsEvaluator]) -> CrossValidationMetrics:
    all_metrics = []

    for evaluator in evaluators:
        split_metrics = SplitMetrics.from_evaluator(evaluator)
        all_metrics.append(split_metrics)

    cross_validation = CrossValidationMetrics.from_splits(all_metrics)
    return cross_validation

def baseline_cross_validation(predictor: Literal["mean_predictor", "mode_predictor"]) -> None:
    evaluators = []
    if predictor == "mean_predictor":
        for split in range(5):
            test_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"
            train_csv = f"{SPLITS_DIR}/{split}/experiment_train.csv"

            mean_evaluator = MetricsEvaluator.from_mean(test_csv, train_csv)
            evaluators.append(mean_evaluator)
    elif predictor == "mode_predictor":
        for split in range(5):
            test_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"
            train_csv = f"{SPLITS_DIR}/{split}/experiment_train.csv"

            mode_evaluator = MetricsEvaluator.from_most_frequent_grade(test_csv, train_csv)
            evaluators.append(mode_evaluator)

    results = cross_validate(evaluators)
    print_cross_validation_metrics(results, predictor)

def llm_cross_validation(predictor: Literal["gemma2", "qwen3", "mistral"]) -> None:
    evaluators = []
    for split in range(5):
        test_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"
        reviewed_responses = f"{PREDICTOR_DIRS[predictor]}/split_{split}/reviewed_responses.jsonl"

        evaluator = MetricsEvaluator.from_reviewed_responses(test_csv, reviewed_responses)
        evaluators.append(evaluator)

    results = cross_validate(evaluators)
    print_cross_validation_metrics(results, predictor)

def autogluon_cross_validation(predictor: Literal["autogluon", "autogluon_quantized"], preset: Literal["medium", "good", "high", "best", "extreme"]) -> None:
    autogluon_evaluators = []
    for split in range(5):
        predictions_df = pd.read_csv(f"{PREDICTOR_DIRS[predictor]}/split_{split}/{preset}/predictions.csv")
        predictions = list(zip(predictions_df["predicted"].tolist(), predictions_df["expected"].tolist()))

        evaluator = MetricsEvaluator(predictions)
        autogluon_evaluators.append(evaluator)

    results = cross_validate(autogluon_evaluators)
    print_cross_validation_metrics(results, f"{predictor} ({preset})")

def autogluon_single_split(predictor: Literal["autogluon", "autogluon_quantized"],
                           split: int, preset: Literal["medium", "good", "high", "best", "extreme"]) -> None:
    predictions_df = pd.read_csv(f"{PREDICTOR_DIRS[predictor]}/split_{split}/{preset}/predictions.csv")
    predictions = list(zip(predictions_df["predicted"].tolist(), predictions_df["expected"].tolist()))

    autogluon_evaluator = MetricsEvaluator(predictions)
    split_metrics = SplitMetrics.from_evaluator(autogluon_evaluator)

    print_split_metrics(split_metrics, f"{predictor} ({preset}) Split {split}")

def baseline_single_split(predictor: Literal["mean_predictor", "mode_predictor"], split: int) -> None:
    if predictor == "mean_predictor":
        test_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"
        train_csv = f"{SPLITS_DIR}/{split}/experiment_train.csv"

        mean_evaluator = MetricsEvaluator.from_mean(test_csv, train_csv)
        split_metrics = SplitMetrics.from_evaluator(mean_evaluator)
    elif predictor == "mode_predictor":
        test_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"
        train_csv = f"{SPLITS_DIR}/{split}/experiment_train.csv"

        mode_evaluator = MetricsEvaluator.from_most_frequent_grade(test_csv, train_csv)
        split_metrics = SplitMetrics.from_evaluator(mode_evaluator)

    print_split_metrics(split_metrics, f"{predictor} Split {split}")

def llm_single_split(predictor: Literal["gemma2", "qwen3", "mistral"], split: int) -> None:
    test_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"
    reviewed_responses = f"{PREDICTOR_DIRS[predictor]}/split_{split}/reviewed_responses.jsonl"

    evaluator = MetricsEvaluator.from_reviewed_responses(test_csv, reviewed_responses)
    split_metrics = SplitMetrics.from_evaluator(evaluator)
    
    print_split_metrics(split_metrics, f"{predictor} Split {split}")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictor",
        choices=[
            "gemma2",
            "qwen3",
            "mistral",
            "autogluon",
            "autogluon_quantized",
            "mode_predictor",
            "mean_predictor"
        ],
        required=True
    )

    parser.add_argument(
        "--preset",
        choices=["medium", "good", "high", "best", "extreme"],
        required=False
    )

    parser.add_argument(
        "--split",
        type=int,
        choices=range(5),
        required=False,
    )

    return parser.parse_args()

def main() -> None:
    args = parse_args()

    if args.predictor in ["autogluon", "autogluon_quantized"] and args.preset is None:
        print("AutoGluon requires the --preset flag. Aborting operation")
        return

    if args.split is None:
        print("Calculating Cross Validation Metrics...")

        if args.predictor in ["mode_predictor", "mean_predictor"]:
            baseline_cross_validation(args.predictor)
        elif args.predictor in ["autogluon", "autogluon_quantized"]:
            autogluon_cross_validation(args.predictor, args.preset)
        else:
            llm_cross_validation(args.predictor)
    else:
        print("Calculating Single Split Metrics...")

        if args.predictor in ["mode_predictor", "mean_predictor"]:
            baseline_single_split(args.predictor, args.split)
        elif args.predictor in ["autogluon", "autogluon_quantized"]:
            autogluon_single_split(args.predictor, args.split, args.preset)
        else:
            llm_single_split(args.predictor, args.split)

if __name__ == "__main__":
    main()