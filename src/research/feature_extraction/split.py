from research.feature_extraction.constants import PROCESSED_FEATURES_CSV
import json
import polars as pl
from research.feature_extraction.dataset_extractor import write_features_header, save_features_csv
from pathlib import Path
import argparse
from research.config.project_constants import PROJECT_ROOT, FOLDS_DIR

def generate_splits_csv(fold: str, train_csv: str | Path, test_csv: str | Path) -> None:
    '''Formats a fold from the original PianoSyllabus
    dataset into 2 separate CSV files: One for training and another one for testing.

    Both files contain the calculated features, and the test set csv contains both
    test and validation sets from the original dataset.

    Args:
        fold: The fold used to generate the train-test splits.
        train_csv: Filepath where the train split will be saved.
        test_csv: Filepath where the test split will be saved.
    '''
    columns = pl.read_csv(PROCESSED_FEATURES_CSV, n_rows=0).columns
    features = pl.read_csv(PROCESSED_FEATURES_CSV, encoding="utf8", schema_overrides={col: pl.String for col in columns})

    OG_SPLITS = PROJECT_ROOT / "dataset" / "metadata" / "split_audio.json"
    with open(OG_SPLITS, "r") as splits_file:
        og_folds = json.load(splits_file)

        og_fold = og_folds[fold]
        og_train = og_fold["train"]
        og_val = og_fold["val"]
        og_test = og_fold["test"]

        train = []
        for piece in og_train:
            piece_features = get_features_from_csv(piece, features)
            if piece_features:
                train.append(piece_features)

        test = []
        for piece in og_test:
            piece_features = get_features_from_csv(piece, features)
            if piece_features:
                test.append(piece_features)
        
        for piece in og_val:
            piece_features = get_features_from_csv(piece, features)
            if piece_features:
                test.append(piece_features)

        write_features_header(train_csv)
        save_features_csv(train, train_csv)

        write_features_header(test_csv)
        save_features_csv(test, test_csv)

def get_features_from_csv(piece: str, features_csv: pl.DataFrame) -> dict[str, str | int | float] | None:
    '''Finds the features for a specific piece.
    
    Args:
        piece: The piece used in the query.
        features_csv: Features' source.

    Returns:
        A dict containing the column-value mappings from the row that matches the *piece*.
            If there's anything but a single match returns None.
    '''
    selected_rows = features_csv.filter(pl.col("piece") == piece)
    if selected_rows.height < 1:
        print(f"No features found for {piece}")
        return None
    elif selected_rows.height > 1:
        print(f"More than one feature set found for {piece}")
        return None
    
    piece_features = selected_rows.row(0, named=True)
    return piece_features

def change_headers(file: str | Path, mappings: dict[str, str]) -> None:
    '''Updates the headers in a CSV file.
    
    Args:
        file: CSV file whose headers will be changed.
        mappings: a dict with **old -> new** header mappings.
    '''

    with open(file, "r") as f:
        lines = f.readlines()

    headers = lines[0].strip().split(",")

    updated_headers = []
    for header in headers:
        if header in mappings:
            updated_headers.append(mappings[header])
        else:
            updated_headers.append(header)

    lines[0] = f"{','.join(updated_headers)}\n"

    with open(file, "w") as f:
        f.writelines(lines)

def change_headers_llm(file: str | Path) -> None:
    '''Change headers for LLM usage.
    
    Args:
        file: The CSV file whose headers will be updated.
    '''

    mappings={
        "ps_grade": "difficulty",
        "playing_speed": "playing speed",
        "pitch_entropy": "pitch entropy",
        "average_pitch": "average pitch",
        "pitch_range": "pitch range",
        "bpm": "BPM",
        "average_note_duration": "average note duration",
        "shortest_rhythm_value": "shortest rhythm value",
        "duration_deviation": "duration deviation",
        "pitch_value_deviation": "pitch value deviation",
        "pitch_class_deviation": "pitch class deviation",
        "key_signature": "key signature"
    }

    change_headers(file, mappings)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument('--quantized', action="store_true")
    parser.add_argument("--updateheaders", action="store_true")
    return parser.parse_args()

def main():
    args = parse_args()

    if args.quantized:
        print("Using quantized data")

        train_csv = FOLDS_DIR / f"{args.fold}" / "experiment_train_quantized.csv"
        test_csv = FOLDS_DIR / f"{args.fold}" / "experiment_test_quantized.csv"
    else:
        print("Using non-quantized data")

        train_csv = FOLDS_DIR / f"{args.fold}" / "experiment_train.csv"
        test_csv = FOLDS_DIR / f"{args.fold}" / "experiment_test.csv"

    if args.updateheaders:
        change_headers_llm(train_csv)
        change_headers_llm(test_csv)
        return

    if train_csv.exists():
        print(f"Train split already exists in {train_csv}")
        print(f"Terminating script. Remove the existing file before running the script again")
        return

    if test_csv.exists():
        print(f"Test split already exists in {test_csv}")
        print(f"Terminating script. Remove the existing file before running the script again")
        return
    
    print(f"Generating train and test splits at {train_csv} and {test_csv}, respectively.")
    generate_splits_csv(str(args.fold), train_csv, test_csv)
    print("Splits successfully generated")

if __name__ == "__main__":
    main()
