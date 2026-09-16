from feature_extraction.features import FeatureExtractor
import csv
import pathlib
import json
import logging
import sys
from multiprocessing import Process
from feature_extraction.helpers.constants import EXTRACTED_FEATURES_CSV_PATH, PROCESSED_FEATURES_CSV


HEADERS = ["piece",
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
    "key_signature"]


def merge_feature_csv_files(files, output_file: str):
    '''
    Merges extrated features' csvs into a single csv file.
    '''
    write_features_header(output_file)
    with open(output_file, "a", encoding="utf8") as merged:
        for file in files:
            with open(file, "r", encoding="utf8") as opened_file:
                next(opened_file)
                merged.writelines(opened_file)


def load_piano_syllabus_grades():
    '''
    Fetch PianoSyllabus grades from metadata json
    '''
    ps_grades = {}
    with open("./dataset/metadata/new_clean_data.json", "r") as metadata_file:
        metadata = json.load(metadata_file)
        for piece in metadata:
            ps_grades[piece] = metadata[piece]["ps_rating"]

    return ps_grades


def write_features_header(output_file: str):
    with open(output_file, "w", newline="", encoding="utf8") as output:
        output_writer = csv.DictWriter(output, HEADERS)
        output_writer.writeheader()


def save_features_csv(feature_rows, output_file: str):
    with open(output_file, "a", newline="", encoding="utf8") as output:
        output_writer = csv.DictWriter(output, HEADERS)

        for piece in feature_rows:
            output_writer.writerow(piece)


def extract_dataset_features(midi_dir: str, output_path: str, quantization_setup=None):

    print(f"Starting dataset feature extraction for {midi_dir}")
    if not quantization_setup:
        print("No quantization")
    else:
        print(f"Quantization set to: {quantization_setup}")

    extracted_features = []
        
    piano_syllabus_grades = load_piano_syllabus_grades()
    midi_folder = pathlib.Path(midi_dir)
    for path in midi_folder.iterdir():
        if path.is_file():
            if path.suffix != ".mid":
                continue

            extractor = FeatureExtractor(path, quantization=quantization_setup)

            extracted = extractor.calc_all_features()
            extracted["piece"] = path.stem
            extracted["ps_grade"] = piano_syllabus_grades[path.stem]
            extracted_features.append(extracted)

            print(f"{path.stem} successfully extracted")

    write_features_header(output_path)
    save_features_csv(extracted_features, output_path)

    print(f"Dataset feature extraction for {midi_dir} has finished.")


def clean_float_data(source: str, output: str):
    '''Processes the extracted dataset's floating point numerical data.
    
    Rounds all numbers to a maximum of 5 decimal digits, removes trailing zeroes
    and turns floating point numbers with all zeroes as decimal digits into integers
    (100.00 to 100, for instance).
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


def main():
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print("Wrong argument count. Usage: python dataset_extractor [extract [-q], merge, process]")
        return

    if sys.argv[1] == "extract":
        quantization = None
        if len(sys.argv) == 3:
            if sys.argv[2] != "-q":
                print("Wrong arguments. Usage: python dataset_extractor [extract [-q], merge, process]")
                return
            else:
                quantization = (8,)
        print("Initializing chunk extraction")
        
        logging.basicConfig(filename="extraction.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

        processes = []
        for i in range(1,41):
            process = Process(target=extract_dataset_features, args=(f"./dataset/mid/chunk{i}/", f"./dataset/mid/chunk{i}/features.csv", quantization))
            process.start()
            processes.append(process)

        for started_process in processes:
            started_process.join()
    elif sys.argv[1] == "merge":
        print("Joining features")

        csv_paths = []
        for i in range(1,41):
            csv_paths.append(f"./dataset/mid/chunk{i}/features.csv")

        merge_feature_csv_files(csv_paths, EXTRACTED_FEATURES_CSV_PATH)
    elif sys.argv[1] == "process":
        print("Processing and cleaning extracted data")
        clean_float_data(EXTRACTED_FEATURES_CSV_PATH, PROCESSED_FEATURES_CSV)
        print(f"Data successfully processed, processed data saved to {PROCESSED_FEATURES_CSV}")
    else:
        print("Invalid arguments. Usage: python dataset_extractor.py [extract [-q], merge, process]")
    

if __name__ == "__main__":
    main()
