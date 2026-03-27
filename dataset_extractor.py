from features import FeatureExtractor
import csv
import pathlib
import json
import logging
from multiprocessing import Process
from helpers.constants import EXTRACTED_FEATURES_CSV_PATH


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
    with open(output_file, "w", newline="") as output:
        output_writer = csv.DictWriter(output, HEADERS)
        output_writer.writeheader()


def save_features_csv(feature_rows, output_file: str):
    with open(output_file, "a", newline="") as output:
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
            extractor = FeatureExtractor(path, quantization=quantization_setup)

            extracted = extractor.calc_all_features()
            extracted["piece"] = path.stem
            extracted["ps_grade"] = piano_syllabus_grades[path.stem]
            extracted_features.append(extracted)

            print(f"{path.stem} successfully extracted")

    write_features_header(output_path)
    save_features_csv(extracted_features, output_path)

    print(f"Dataset feature extraction for {midi_dir} has finished.")


if __name__ == "__main__":
    logging.basicConfig(filename="extraction.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    processes = []
    for i in range(1,41):
        # Extraction without quantization
        process = Process(target=extract_dataset_features, args=(f"./dataset/mid/chunk{i}/", f"./dataset/mid/chunk{i}/features.csv", None))
        process.start()
        processes.append(process)

    for started_process in processes:
        started_process.join()