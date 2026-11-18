from research.feature_extraction.feature_extractor import FeatureExtractor
import csv
from pathlib import Path
import json
import logging
from multiprocessing import Process
from research.feature_extraction.constants import PROCESSED_FEATURES_CSV
from research.config.project_constants import PROJECT_ROOT
import argparse

EXTRACTED_FEATURES_CSV_PATH = PROJECT_ROOT / "dataset" / "features.csv"

HEADERS = [
    "piece",
    "ps_grade",
    "playing_speed",
    "pitch_entropy",
    "average_pitch",
    "pitch_range",
    "bpm",
    "average_note_duration",
    "shortest_rhythm_value",
    "duration_deviation",
    "pitch_value_deviation",
    "pitch_class_deviation",
    "key_signature"
]

logging.basicConfig(filename="extraction.log",
                    level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")

logger = logging.getLogger(__name__)

def merge_feature_csv_files(files: list[Path | str], output_file: str) -> None:
    '''Merges CSVs containing calculated features into a single csv file.
    
    Args:
        files: The CSV files to be merged.
        output_file: The merged file's output path.
    '''
    write_features_header(output_file)
    with open(output_file, "a", encoding="utf8") as merged:
        for file in files:
            with open(file, "r", encoding="utf8") as opened_file:
                next(opened_file)
                merged.writelines(opened_file)

def load_piano_syllabus_grades() -> dict[str, str]:
    '''Fetch PianoSyllabus pieces and their matching grades from metadata json.
    
    Returns:
        A dict mapping pieces to their grades.
    '''
    ps_grades = {}
    with open("./dataset/metadata/new_clean_data.json", "r") as metadata_file:
        metadata = json.load(metadata_file)
        for piece in metadata:
            ps_grades[piece] = metadata[piece]["ps_rating"]

    return ps_grades

def write_features_header(output_file: str | Path) -> None:
    '''Writes a header containing all extracted feature's names to a CSV file.

    Overrides **output_file** if it already exists.
    
    Args:
        output_file: The CSV where the header will be written to.
    '''
    with open(output_file, "w", newline="", encoding="utf8") as output:
        output_writer = csv.DictWriter(output, HEADERS)
        output_writer.writeheader()

def save_features_csv(feature_rows: list[dict[str, float | int | str]], output_file: str | Path) -> None:
    '''Saves multiple rows of features in a CSV file.

    If **output_file** already exists, it is not overwritten, only appended to.
    
    Args:
        feature_rows: A list containing dicts mapping headers to their respective values.
        output_file: The CSV file to save the features to.
    '''
    with open(output_file, "a", newline="", encoding="utf8") as output:
        output_writer = csv.DictWriter(output, HEADERS)

        for piece in feature_rows:
            output_writer.writerow(piece)

def extract_dataset_features(midi_dir: str | Path, output_path: str | Path, quantization_setup: tuple[int] | None = None) -> None:
    '''Extracts features from MIDI files.

    Args:
        midi_dir: Directory containing the MIDI files.
        output_path: CSV file where the extracted data will be stored.
        quantization_setup: The quantization applied (The quantization steps will be set
            to 1 / X quarter notes for each value in *quantization_setup*). If set to None no quantization will be applied.
    '''
    midi_dir = Path(midi_dir)

    print(f"Starting dataset feature extraction for {midi_dir}")
    if not quantization_setup:
        print("No quantization")
    else:
        print(f"Quantization set to: {quantization_setup}")

    extracted_features = []
        
    piano_syllabus_grades = load_piano_syllabus_grades()
    for path in midi_dir.iterdir():
        if path.is_file():
            if path.suffix != ".mid":
                continue

            try:
                extractor = FeatureExtractor(path, quantization=quantization_setup)
                extracted = extractor.calc_all_features()
                extracted["piece"] = path.stem
                extracted["ps_grade"] = piano_syllabus_grades[path.stem]
                extracted_features.append(extracted)
                print(f"{path.stem} successfully extracted")
            except Exception as e:
                logger.warning(f"Could not extract data from {path.name}. Reason: {e}")

    write_features_header(output_path)
    save_features_csv(extracted_features, output_path)

    print(f"Dataset feature extraction for {midi_dir} has finished.")

def clean_float_data(source: str | Path, output: str | Path) -> None:
    '''Processes the extracted dataset's floating point numerical data.
    
    Rounds all numbers to a maximum of 5 decimal digits, removes trailing zeroes,
    and turns floating point numbers with all decimal digits as zeroes into integers
    (100.00 to 100, for instance).

    Args:
        source: The CSV file containing the calculated features.
        output: The CSV file where the cleaned data will be saved to.
    '''

    # These columns contain only integers and strings, hence will be ignored
    IGNORED_COLUMNS = {
        "ps_grade",
        "piece",
        "pitch_range",
        "key_signature"
    }

    with open(source, "r", newline="", encoding="utf8") as source_file:
        reader = csv.DictReader(source_file)
        
        with open(output, "w", newline="", encoding="utf8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=reader.fieldnames)
            writer.writeheader()

            for row in reader:
                for column, value in row.items():
                    if column in IGNORED_COLUMNS:
                        continue

                    row[column] = f"{float(value):.5f}".rstrip("0").rstrip(".")
                writer.writerow(row)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract, merge, and process dataset features."
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract features from MIDI files."
    )
    extract_parser.add_argument(
        "-q",
        action="store_true",
        help="Enable quantization during feature extraction."
    )

    subparsers.add_parser("merge", help="Merge extracted feature CSV files.")
    subparsers.add_parser("process", help="Clean and process extracted data.")

    return parser.parse_args()

def main():
    args = parse_args()

    if args.command == "extract":
        if args.q:
            quantization = (8,)
        else:
            quantization = None
        
        print("Initializing chunk extraction")
        
        processes = []
        for i in range(1,41):
            process = Process(target=extract_dataset_features, args=(
                    PROJECT_ROOT / "dataset" / "mid" / f"chunk{i}",
                    PROJECT_ROOT / "dataset" / "mid" / f"chunk{i}" / "features.csv",
                    quantization
                )
            )
            process.start()
            processes.append(process)

        for started_process in processes:
            started_process.join()

    elif args.command == "merge":
        print("Joining features")

        csv_paths = []
        for i in range(1,41):
            csv_paths.append(PROJECT_ROOT / "dataset" / "mid" / f"chunk{i}" / "features.csv")

        merge_feature_csv_files(csv_paths, EXTRACTED_FEATURES_CSV_PATH)

    elif args.command == "process":
        print("Processing and cleaning extracted data")
        clean_float_data(EXTRACTED_FEATURES_CSV_PATH, PROCESSED_FEATURES_CSV)
        print(f"Data successfully processed, processed data saved to {PROCESSED_FEATURES_CSV}")

if __name__ == "__main__":
    main()
