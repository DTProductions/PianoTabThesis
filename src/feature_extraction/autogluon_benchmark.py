from autogluon.tabular import TabularPredictor, TabularDataset
import sys
from feature_extraction.helpers.constants import EXPERIMENT_TRAIN_SPLIT_CSV, EXPERIMENT_TEST_SPLIT_CSV, REGRESSION_BENCHMARK_PATH, REGRESSION_LEADERBOARD_CSV


def regression_training(preset):
    train_split = TabularDataset(EXPERIMENT_TRAIN_SPLIT_CSV).drop(columns=["piece"])
    regression_trainer = TabularPredictor(label="ps_grade", problem_type="regression", eval_metric="mean_squared_error", path=REGRESSION_BENCHMARK_PATH)
    regression_model = regression_trainer.fit(train_split, presets=preset)

    test_split = TabularDataset(EXPERIMENT_TEST_SPLIT_CSV).drop(columns=["piece"])
    regression_model.leaderboard(test_split).to_csv(REGRESSION_LEADERBOARD_CSV, index=False)


def main():
    if len(sys.argv) != 2:
        print("Wrong argument count. Usage: python autogluon_benchmark.py [autogluon_preset]")
        return
    print(f"Starting benchmark with preset {sys.argv[1]}")
    regression_training(sys.argv[1])
    print(f"Benchmark has finished. Results stored at {REGRESSION_LEADERBOARD_CSV}")


if __name__ == "__main__":
    main()