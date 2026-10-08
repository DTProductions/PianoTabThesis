import pandas as pd
from inference_pipeline.evaluation import MetricsEvaluator
import math
from feature_extraction.helpers.constants import PROJECT_ROOT, SPLITS_DIR
import argparse

def calculate_non_llm_metrics(split: int) -> None:
    predictions_df = pd.read_csv(str(PROJECT_ROOT / f"benchmark/splits/{split}/non_quantized_extreme_TabDPT_r1_BAG_L1_predictions.csv"))
    predictions = list(zip(predictions_df["predicted"].tolist(), predictions_df["expected"].tolist()))

    evaluator = MetricsEvaluator(predictions)
    print("-------------AutoGluon Metrics-------------")
    print_metrics(evaluator, use_spearmanr=True)
    print("\n")

    test_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"
    train_csv = f"{SPLITS_DIR}/{split}/experiment_train.csv"

    mean_evaluator = evaluator.from_mean(test_csv, train_csv)
    print("-------------Mean Constant Metrics-------------")
    print_metrics(mean_evaluator)
    print("\n")

    mode_evaluator = evaluator.from_most_frequent_grade(test_csv, train_csv)
    print("-------------Most Frequent Grade Metrics-------------")
    print_metrics(mode_evaluator)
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

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        type=int,
        choices=range(5),
        required=True,
    )

    args = parser.parse_args()
    calculate_non_llm_metrics(args.split)

if __name__ == "__main__":
    main()
