from music21 import converter
from pathlib import Path
from multiprocessing import Pool
import csv
import polars as pl
from research.feature_extraction.constants import NOTE_OCCURRENCES_CSV_PATH
from research.config.project_constants import PROJECT_ROOT

HEADERS = ["piece", "midi", "duration"]

class ExtractedNote:
    def __init__(self, midi: int, duration: float, piece: str):
        self.midi = midi
        self.duration = duration
        self.piece = piece

def save_count_csv(source_file: str | Path, output_file: str | Path, col: str) -> None:
    '''Calculates the number of occurrences each individual note duration has.'''
    query = pl.scan_csv(source_file, encoding="utf8").group_by(col).len("occurrences")
    df = query.collect()
    df.write_csv(output_file)

def extract_notes(midi_dir: str | Path) -> list[ExtractedNote]:
    '''Extracts all notes from a set of MIDI files.
    
    Args:
        midi_dir: A directory containing MIDI files.

    Returns:
        A list containing the extracted notes.
    '''
    durations = []
    midi_dir = Path(midi_dir)
    for path in midi_dir.iterdir():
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

def save_note_csv_headers(save_path: str | Path) -> None:
    '''Saves the headers of the CSV where the note data will be stored.
    
    If **save_path** already exists, it will be overridden.

    Args:
        save_path: The CSV file.
    '''
    with open(save_path, "w", newline="", encoding="utf-8") as output:
        output_writer = csv.DictWriter(output, HEADERS)
        output_writer.writeheader()

def save_notes_to_csv(save_path: str | Path, extracted_notes: list[ExtractedNote]) -> None:
    '''Saves extracted notes to a CSV file.

    Args:
        save_path: CSV file.
        extracted_notes: The notes to save.
    '''
    with open(save_path, "a", newline="", encoding="utf-8") as output:
        output_writer = csv.DictWriter(output, HEADERS)

        for note in extracted_notes:
            row = {}
            row["piece"] = note.piece
            row["midi"] = note.midi
            row["duration"] = note.duration
            output_writer.writerow(row)

def save_all_notes(notes_csv: Path) -> None:
    '''Saves all dataset notes to disk, including their MIDI pitch, duration and related piece.
    
    Args:
        notes_csv: The CSV where the notes will be saved to.
    '''
    chunk_paths = []
    for i in range(1,41):
        chunk_paths.append(PROJECT_ROOT / "dataset" / "mid" / f"chunk{i}")
    with Pool() as pool:
        chunks_notes = pool.map(extract_notes, chunk_paths)
    
        save_note_csv_headers(notes_csv)
        for chunk_note_list in chunks_notes:
            save_notes_to_csv(notes_csv, chunk_note_list)

def main():
    NOTES_CSV_PATH = PROJECT_ROOT / "dataset" / "notes" / "notes.csv"

    print("Extracting note data")
    save_all_notes(NOTES_CSV_PATH)
    print("Extraction complete.")
    print("Storing note duration occurrences")
    save_count_csv(NOTES_CSV_PATH, NOTE_OCCURRENCES_CSV_PATH, "duration")
    print("Note durations sucessfully persisted.")

if __name__ == "__main__":
    main()