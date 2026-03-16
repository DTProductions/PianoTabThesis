from music21 import converter
import numpy as np
import matplotlib.pyplot as plt
import pathlib
from multiprocessing import Pool
import shutil
import csv
from domain.domain_classes import ExtractedNote


def chunk_dataset(midi_dir):
    midi_folder = pathlib.Path(midi_dir)

    midi_files = [path for path in midi_folder.iterdir() if path.is_file()]
    midi_files.sort()

    current_chunk = 1
    chunk_folder = pathlib.Path(f"{midi_dir}/chunk{current_chunk}/")
    chunk_folder.mkdir()

    for i, file in enumerate(midi_files, start=1):
        if i % 201 == 0:
            current_chunk += 1
            chunk_folder = pathlib.Path(f"{midi_dir}/chunk{current_chunk}/")
            chunk_folder.mkdir()

        shutil.move(file, f"{chunk_folder / file.name}")


def extract_duration_mappings(midi_dir):
    durations = []
    midi_folder = pathlib.Path(midi_dir)
    for path in midi_folder.iterdir():
        if path.is_file():
            score = converter.parse(path, quantizePost=False, forceSource=True)        
            for note in score.recurse().notes:
                for pitch in note.pitches:
                    extracted = ExtractedNote(pitch.midi, float(note.duration.quarterLength), path.stem)
                    durations.append(extracted)
    return durations


def display_histogram(durations):
    plt.figure(figsize=(10,5))
    plt.hist(durations, bins=100, color='skyblue', edgecolor='black')
    plt.xlabel('Quarter Length')
    plt.ylabel('Ocurrence')
    plt.title('Note Durations')
    plt.savefig("durations_histogram.png")
    plt.show()


def save_notes_to_csv(save_path: str, extracted_notes: list[ExtractedNote]):
    with open(save_path, "a", newline="") as output:
        headers = ["piece", "midi", "duration"]
        output_writer = csv.DictWriter(output, headers)

        for note in extracted_notes:
            row = {}
            row["piece"] = note.piece
            row["midi"] = note.midi
            row["duration"] = note.duration
            output_writer.writerow(row)


def save_all_notes():
    '''
    Saves all dataset notes to ./dataset/metadata/notes.csv,
    including their midi pitch, duration and related piece.
    '''
    chunk_paths = []
    for i in range(1,41):
        chunk_paths.append(f"./dataset/mid/chunk{i}/")
    with Pool() as pool:
        chunk_mappings = pool.map(extract_duration_mappings, chunk_paths)
    
        for chunk_mapping in chunk_mappings:
            save_notes_to_csv(f"./dataset/metadata/notes.csv", chunk_mapping)


if __name__ == "__main__":
    while True:
        response = input("Chunk dataset(Y, N)? ")
        if response in ["Y", "y", "N", "n"]:
            break
    
    if response in ["Y", "y"]:
        print("Chunking Dataset")
        chunk_dataset("./dataset/mid/")
        print("Chunking Complete")
    else:
        print("Skipping Dataset Chunking")

    while True:
        response = input("Load note data (Y, N)? ")
        if response in ["Y", "y", "N", "n"]:
            break
    
    if response in ["Y", "y"]:
        print("Loading note data")
        save_all_notes()
        print("Loading Complete")
    else:
        print("Skipping note loading")
