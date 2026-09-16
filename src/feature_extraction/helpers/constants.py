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
TRAIN_SPLIT_HTML = str(PROJECT_ROOT / "dataset/splits/html/experiment_train.html")
TEST_SPLIT_HTML_PATH = str(PROJECT_ROOT / "dataset/splits/html/test")
TRAIN_SPLIT_MARKDOWN = str(PROJECT_ROOT / "dataset/splits/markdown/experiment_train.md")
TEST_SPLIT_MARKDOWN_PATH = str(PROJECT_ROOT / "dataset/splits/markdown/test")