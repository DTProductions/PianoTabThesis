from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

NOTES_CSV_PATH = str(PROJECT_ROOT / "dataset/notes/notes.csv")
NOTE_OCURRENCES_CSV_PATH = str(PROJECT_ROOT / "dataset/notes/duration_occurrences.csv")
NOTE_DURATION_HISTOGRAM_PATH = str(PROJECT_ROOT / "graphics/durations_histogram.png")
EXTRACTED_FEATURES_CSV_PATH = str(PROJECT_ROOT / "dataset/features.csv")
PROCESSED_FEATURES_CSV = str(PROJECT_ROOT / "dataset/processed_features.csv")
OG_SPLITS = str(PROJECT_ROOT / "dataset/metadata/split_audio.json")
EXPERIMENT_TRAIN_SPLIT_CSV = str(PROJECT_ROOT / "dataset/splits/experiment_train.csv")
EXPERIMENT_TEST_SPLIT_CSV = str(PROJECT_ROOT / "dataset/splits/experiment_test.csv")
REGRESSION_BENCHMARK_PATH = str(PROJECT_ROOT / "benchmark/regression_benchmark")
REGRESSION_LEADERBOARD_CSV = str(PROJECT_ROOT / "benchmark/regression_leaderboard.csv")

SPLITS_DIR = str(PROJECT_ROOT / "dataset/splits")
RESULTS_DIR = str(PROJECT_ROOT / "results")
GEMMA2_RESULTS_DIR = str(PROJECT_ROOT / "results/gemma2")
MISTRAL_RESULTS_DIR = str(PROJECT_ROOT / "results/mistral")
QWEN3_RESULTS_DIR = str(PROJECT_ROOT / "results/qwen3")
AUTOGLUON_RESULTS_DIR = str(PROJECT_ROOT / "results/autogluon")
AUTOGLUON_QUANTIZED_RESULTS_DIR = str(PROJECT_ROOT / "results/autogluon_quantized")
SUBTABLES_DIR = str(PROJECT_ROOT / "subtables")