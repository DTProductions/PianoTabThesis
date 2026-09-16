from music21 import converter
import pathlib
from multiprocessing import Pool
import csv
import polars as pl
from feature_extraction.domain.extracted_note import ExtractedNote
from feature_extraction.helpers.constants import NOTE_OCURRENCES_CSV_PATH, NOTES_CSV_PATH

HEADERS = ["piece", "midi", "duration"]


def save_count_csv(source_file, output_file, col):
    '''
    Calculates the number of occurrences
    each individual note duration has
    '''
    query = pl.scan_csv(source_file, encoding="utf8").group_by(col).len("occurrences")
    df = query.collect()
    df.write_csv(output_file)


def extract_duration_mappings(midi_dir):
    durations = []
    midi_folder = pathlib.Path(midi_dir)
    for path in midi_folder.iterdir():
        if path.is_file():
            if path.suffix != ".mid":
                continue

            score = converter.parse(path, quantizePost=False, forceSource=True).stripTies()
            for note in score.recurse().notes:
                if note.isChord:
                    for chord_note in note:
                        extracted = ExtractedNote(chord_note.pitch.midi, float(chord_note.duration.quarterLength), path.stem)
                        durations.append(extracted)
                else:
                    extracted = ExtractedNote(note.pitches[0].midi, float(note.duration.quarterLength), path.stem)
                    durations.append(extracted)
    return durations


def save_note_csv_headers(save_path: str):
    with open(save_path, "w", newline="", encoding="utf-8") as output:
        output_writer = csv.DictWriter(output, HEADERS)
        output_writer.writeheader()


def save_notes_to_csv(save_path: str, extracted_notes: list[ExtractedNote]):
    with open(save_path, "a", newline="", encoding="utf-8") as output:
        output_writer = csv.DictWriter(output, HEADERS)

        for note in extracted_notes:
            row = {}
            row["piece"] = note.piece
            row["midi"] = note.midi
            row["duration"] = note.duration
            output_writer.writerow(row)


def save_all_notes():
    '''
    Saves all dataset notes to, including their midi pitch,
    duration and related piece.
    '''
    chunk_paths = []
    for i in range(1,41):
        chunk_paths.append(f"./dataset/mid/chunk{i}/")
    with Pool() as pool:
        chunk_mappings = pool.map(extract_duration_mappings, chunk_paths)
    
        save_note_csv_headers(NOTES_CSV_PATH)
        for chunk_mapping in chunk_mappings:
            save_notes_to_csv(NOTES_CSV_PATH, chunk_mapping)


if __name__ == "__main__":
    print("Extracting note data")
    save_all_notes()
    print("Extraction complete.")
    print("Storing note duration occurrences")
    save_count_csv(NOTES_CSV_PATH, NOTE_OCURRENCES_CSV_PATH, "duration")
    print("Note durations sucessfully persisted.")
