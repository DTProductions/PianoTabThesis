from feature_extraction.helpers.constants import EXPERIMENT_TRAIN_SPLIT_CSV, EXPERIMENT_TEST_SPLIT_CSV, PROCESSED_FEATURES_CSV, OG_SPLITS
import json
import polars as pl
from feature_extraction.dataset_extractor import write_features_header, save_features_csv


def generate_splits_csv():
    '''
    Formats split 0 from the original PianoSyllabus
    dataset into 2 separate CSV files: One for training and another one for testing.

    Both files contain the calculated features, and the test set csv contains both
    test and validation sets from the original dataset.
    '''
    columns = pl.read_csv(PROCESSED_FEATURES_CSV, n_rows=0).columns
    features = pl.read_csv(PROCESSED_FEATURES_CSV, encoding="utf8", schema_overrides={col: pl.String for col in columns})
    
    with open(OG_SPLITS, "r") as splits_file:
        og_splits = json.load(splits_file)

        # Using split number 0
        split = og_splits["0"]
        og_train = split["train"]
        og_val = split["val"]
        og_test = split["test"]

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

        write_features_header(EXPERIMENT_TRAIN_SPLIT_CSV)
        save_features_csv(train, EXPERIMENT_TRAIN_SPLIT_CSV)

        write_features_header(EXPERIMENT_TEST_SPLIT_CSV)
        save_features_csv(test, EXPERIMENT_TEST_SPLIT_CSV)


def get_features_from_csv(piece, features_csv):
    selected_rows = features_csv.filter(pl.col("piece") == piece)
    if selected_rows.height < 1:
        print(f"No features found for {piece}")
        return None
    elif selected_rows.height > 1:
        print(f"More than one feature set found for {piece}")
        return None
    
    piece_features = selected_rows.row(0, named=True)
    return piece_features


def main():
    print(f"Generating train and test splits at {EXPERIMENT_TRAIN_SPLIT_CSV} and {EXPERIMENT_TEST_SPLIT_CSV}, respectively.")
    generate_splits_csv()
    print("Splits successfully generated")

if __name__ == "__main__":
    main()
