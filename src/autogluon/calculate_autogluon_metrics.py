import pandas as pd
from inference_pipeline.evaluation import MetricsEvaluator
import math
from feature_extraction.helpers.constants import AUTOGLUON_RESULTS_DIR
import argparse

def calculate_autogluon_metrics(split: int, preset: str) -> None:
    predictions_df = pd.read_csv(f"{AUTOGLUON_RESULTS_DIR}/split_{split}/{preset}/predictions.csv")
    predictions = list(zip(predictions_df["predicted"].tolist(), predictions_df["expected"].tolist()))

    evaluator = MetricsEvaluator(predictions)
    print("-------------AutoGluon Metrics-------------")
    print_metrics(evaluator, use_spearmanr=True)
    print("\n")

def print_metrics(evaluator: MetricsEvaluator, use_spearmanr=False) -> None:
    mse = evaluator.mse()
    rmse = math.sqrt(mse)
    mae = evaluator.mae()
    acc1 = evaluator.accuracy_within_1()

    print(f"MSE: {round(mse, 4)}")
    print(f"RMSE: {round(rmse, 4)}")
    print(f"MAE: {round(mae, 4)}")
    print(f"ACC1: {round(acc1, 4)}")

    if use_spearmanr:
        spearmanr = evaluator.spearmanr()
        print(f"spearmanr: {round(spearmanr, 4)}")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preset",
        choices=["medium", "good", "high", "best", "extreme"],
        required=True
    )

    parser.add_argument(
        "--split",
        type=int,
        choices=range(5),
        required=True,
    )

    return parser.parse_args()

def main() -> None:
    args = parse_args()
    calculate_autogluon_metrics(args.split, args.preset)

if __name__ == "__main__":
    main()
