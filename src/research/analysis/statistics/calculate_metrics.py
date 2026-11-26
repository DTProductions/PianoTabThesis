import argparse
from research.analysis.statistics.metrics_evaluation import MetricsEvaluator
from research.analysis.statistics.metrics import CrossValidationMetrics, FoldMetrics
from typing import Literal
from research.analysis.integration.results_provider import ResultsProvider
from research.analysis.constants import LLMId, AutogluonPresets

BaselinePredictorIds = Literal["mean_predictor", "mode_predictor"]
AutogluonPredictorIds = Literal["autogluon", "autogluon_quantized"]
RESULTS_PROVIDER = ResultsProvider()

def print_cross_validation_metrics(metrics: CrossValidationMetrics, predictor: str) -> None:
    print(f"------------Cross Validation Metrics ({predictor})------------")
    print(f"MSE: {round(metrics.mse.mean, 2)} | Deviation: {round(metrics.mse.deviation, 2)}")
    print(f"RMSE: {round(metrics.rmse.mean, 2)} | Deviation: {round(metrics.rmse.deviation, 2)}")
    print(f"MAE: {round(metrics.mae.mean, 2)} | Deviation: {round(metrics.mae.deviation, 2)}")
    print(f"spearmanr: {round(metrics.spearmanr.mean, 2)} | Deviation: {round(metrics.spearmanr.deviation, 2)}")
    print(f"ACC1: {round(metrics.acc1.mean, 4)} | Deviation: {round(metrics.acc1.deviation, 4)}")
    print(f"Unique Predictions Count: {round(metrics.unique.mean, 2)} | Deviation: {round(metrics.unique.deviation, 2)}")
    print(f"Invalid Responses Count: {round(metrics.invalid.mean, 2)} | Deviation: {round(metrics.invalid.deviation, 2)}")

def print_fold_metrics(metrics: FoldMetrics, predictor: str) -> None:
    print(f"------------Single Fold Metrics ({predictor})------------")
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
        fold_metrics = FoldMetrics.from_evaluator(evaluator)
        all_metrics.append(fold_metrics)

    cross_validation = CrossValidationMetrics.from_folds(all_metrics)
    return cross_validation

def baseline_cross_validation(predictor: BaselinePredictorIds) -> None:
    evaluators = []
    if predictor == "mean_predictor":
        for fold in range(RESULTS_PROVIDER.dataset.folds):
            predictions = RESULTS_PROVIDER.get_mean_baseline_predictions(fold)
            mean_evaluator = MetricsEvaluator(predictions)

            evaluators.append(mean_evaluator)
    elif predictor == "mode_predictor":
        for fold in range(RESULTS_PROVIDER.dataset.folds):
            predictions = RESULTS_PROVIDER.get_mode_baseline_predictions(fold)
            mode_evaluator = MetricsEvaluator(predictions)

            evaluators.append(mode_evaluator)

    results = cross_validate(evaluators)
    print_cross_validation_metrics(results, predictor)

def llm_cross_validation(predictor: LLMId) -> None:
    evaluators = []
    for fold in range(RESULTS_PROVIDER.dataset.folds):
        predictions = RESULTS_PROVIDER.get_llm_predictions(predictor, fold)
        evaluator = MetricsEvaluator(predictions)
        evaluators.append(evaluator)

    results = cross_validate(evaluators)
    print_cross_validation_metrics(results, predictor)

def pessimistic_llm_cross_validation(predictor: LLMId) -> None:
    evaluators = []
    for fold in range(RESULTS_PROVIDER.dataset.folds):
        predictions = RESULTS_PROVIDER.get_llm_predictions(predictor, fold)

        pessimistic_predictions = []
        for predicted, expected in predictions:
            if predicted is None and expected <= 5:
                pessimistic_predictions.append((10, expected))
            elif predicted is None and expected > 5:
                pessimistic_predictions.append((0, expected))
            else:
                pessimistic_predictions.append((predicted, expected))

        evaluator = MetricsEvaluator(pessimistic_predictions)
        evaluators.append(evaluator)

    results = cross_validate(evaluators)
    print_cross_validation_metrics(results, f"{predictor} - Pessimistic")

def autogluon_cross_validation(predictor: AutogluonPredictorIds, preset: AutogluonPresets) -> None:
    autogluon_evaluators = []
    for fold in range(RESULTS_PROVIDER.dataset.folds):
        if predictor == "autogluon":
            predictions = RESULTS_PROVIDER.get_autogluon_predictions(fold=fold, preset=preset, quantized=False)
        elif predictor == "autogluon_quantized":
            predictions = RESULTS_PROVIDER.get_autogluon_predictions(fold=fold, preset=preset, quantized=True)

        evaluator = MetricsEvaluator(predictions)
        autogluon_evaluators.append(evaluator)

    results = cross_validate(autogluon_evaluators)
    print_cross_validation_metrics(results, f"{predictor} ({preset})")

def autogluon_single_fold(predictor: AutogluonPredictorIds, fold: int, preset: AutogluonPresets) -> None:
    if predictor == "autogluon":
        predictions = RESULTS_PROVIDER.get_autogluon_predictions(fold=fold, preset=preset, quantized=False)
    elif predictor == "autogluon_quantized":
        predictions = RESULTS_PROVIDER.get_autogluon_predictions(fold=fold, preset=preset, quantized=True)

    autogluon_evaluator = MetricsEvaluator(predictions)
    fold_metrics = FoldMetrics.from_evaluator(autogluon_evaluator)

    print_fold_metrics(fold_metrics, f"{predictor} ({preset}) Fold {fold}")

def baseline_single_fold(predictor: BaselinePredictorIds, fold: int) -> None:
    if predictor == "mean_predictor":
        predictions = RESULTS_PROVIDER.get_mean_baseline_predictions(fold)

        mean_evaluator = MetricsEvaluator(predictions)
        fold_metrics = FoldMetrics.from_evaluator(mean_evaluator)
    elif predictor == "mode_predictor":
        predictions = RESULTS_PROVIDER.get_mode_baseline_predictions(fold)
        mode_evaluator = MetricsEvaluator(predictions)

        fold_metrics = FoldMetrics.from_evaluator(mode_evaluator)

    print_fold_metrics(fold_metrics, f"{predictor} Fold {fold}")

def llm_single_fold(predictor: LLMId, fold: int) -> None:
    predictions = RESULTS_PROVIDER.get_llm_predictions(predictor, fold)
    evaluator = MetricsEvaluator(predictions)
    fold_metrics = FoldMetrics.from_evaluator(evaluator)
    
    print_fold_metrics(fold_metrics, f"{predictor} Fold {fold}")

def pessimistic_llm_single_fold(predictor: LLMId, fold: int) -> None:
    predictions = RESULTS_PROVIDER.get_llm_predictions(predictor, fold)

    pessimistic_predictions = []
    for predicted, expected in predictions:
        if predicted is None and expected <= 5:
            pessimistic_predictions.append((10, expected))
        elif predicted is None and expected > 5:
            pessimistic_predictions.append((0, expected))
        else:
            pessimistic_predictions.append((predicted, expected))

    evaluator = MetricsEvaluator(pessimistic_predictions)
    fold_metrics = FoldMetrics.from_evaluator(evaluator)
    
    print_fold_metrics(fold_metrics, f"{predictor} - Pessimistic - Fold {fold}")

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
        "--fold",
        type=int,
        choices=range(RESULTS_PROVIDER.dataset.folds),
        required=False,
    )

    parser.add_argument('--pessimistic', action='store_true')

    return parser.parse_args()

def main() -> None:
    args = parse_args()

    if args.predictor in ["autogluon", "autogluon_quantized"] and args.preset is None:
        print("AutoGluon requires the --preset flag. Aborting operation")
        return

    if args.fold is None:
        print("Calculating Cross Validation Metrics...")

        if args.predictor in ["mode_predictor", "mean_predictor"]:
            baseline_cross_validation(args.predictor)
        elif args.predictor in ["autogluon", "autogluon_quantized"]:
            autogluon_cross_validation(args.predictor, args.preset)
        elif args.pessimistic:
            pessimistic_llm_cross_validation(args.predictor)
        else:
            llm_cross_validation(args.predictor)
    else:
        print("Calculating Single Fold Metrics...")

        if args.predictor in ["mode_predictor", "mean_predictor"]:
            baseline_single_fold(args.predictor, args.fold)
        elif args.predictor in ["autogluon", "autogluon_quantized"]:
            autogluon_single_fold(args.predictor, args.fold, args.preset)
        elif args.pessimistic:
            pessimistic_llm_single_fold(args.predictor, args.fold)
        else:
            llm_single_fold(args.predictor, args.fold)

if __name__ == "__main__":
    main()