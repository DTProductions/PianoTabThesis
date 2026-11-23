from autogluon.tabular import TabularPredictor, TabularDataset
from research.autogluon.constants import AUTOGLUON_RESULTS_DIR, AUTOGLUON_QUANTIZED_RESULTS_DIR
from research.config.project_constants import FOLDS_DIR
import pandas as pd
import argparse

def regression_training(preset: str, train_split_csv: str, test_split_csv: str, artifacts_path: str, predictions_path: str) -> None:
    '''Trains an AutoGluon model and saves its predictions and expected values for all data in the test split.
    
    Args:
        preset: The AutoGluon preset.
        train_split_csv: CSV file containing the train data.
        test_split_csv: CSV file containing the test data.
        artifacts_path: Path where the AutoGluon artifacts will be saved.
        predictions_path: CSV filepath where the predictions and matching expected values will be saved.
    '''
    train_split = TabularDataset(train_split_csv).drop(columns=["piece"])
    regression_trainer = TabularPredictor(label="difficulty", problem_type="regression", eval_metric="mean_squared_error", path=artifacts_path)
    regression_model = regression_trainer.fit(train_split, presets=preset)

    test_split = TabularDataset(test_split_csv)

    expected = test_split["difficulty"]
    pieces = test_split["piece"]

    test_split = test_split.drop(columns=["piece", "difficulty"])

    predicted = regression_model.predict(test_split)

    results = pd.DataFrame({
        "piece": pieces.reset_index(drop=True),
        "predicted": predicted.reset_index(drop=True),
        "expected": expected.reset_index(drop=True),
    })

    results.to_csv(predictions_path, index=False)

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preset",
        choices=["medium", "good", "high", "best", "extreme"],
        required=True
    )

    parser.add_argument('--quantized', action="store_true")

    parser.add_argument(
        "--fold",
        type=int,
        choices=range(5),
        required=True,
    )

    return parser.parse_args()

def main() -> None:
    args = parse_args()

    if args.quantized:
        print("Using quantized data")
        train_csv = str(FOLDS_DIR / f"{args.fold}" / "experiment_train_quantized.csv")
        test_csv = str(FOLDS_DIR / f"{args.fold}" / "experiment_test_quantized.csv")

        artifacts_path = str(AUTOGLUON_QUANTIZED_RESULTS_DIR / f"fold_{args.fold}" / f"{args.preset}" / "artifacts")
        predictions_path = str(AUTOGLUON_QUANTIZED_RESULTS_DIR / f"fold_{args.fold}" / f"{args.preset}" / "predictions.csv")
    else:
        print("Using non-quantized data")
        train_csv = str(FOLDS_DIR / f"{args.fold}" / "experiment_train.csv")
        test_csv = str(FOLDS_DIR / f"{args.fold}" / "experiment_test.csv")

        artifacts_path = str(AUTOGLUON_RESULTS_DIR / f"fold_{args.fold}" / f"{args.preset}" / "artifacts")
        predictions_path = str(AUTOGLUON_RESULTS_DIR / f"fold_{args.fold}" / f"{args.preset}" / "predictions.csv")

    regression_training(preset=args.preset, train_split_csv=train_csv, test_split_csv=test_csv, artifacts_path=artifacts_path, predictions_path=predictions_path)

if __name__ == "__main__":
    main()