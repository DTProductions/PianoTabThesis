from music21 import converter
import numpy as np
import matplotlib.pyplot as plt
import pathlib
import multiprocessing
import shutil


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
                for _ in note.pitches:
                    durations.append(float(note.duration.quarterLength))
    
    plt.figure(figsize=(10,5))
    plt.hist(durations, bins=100, color='skyblue', edgecolor='black')
    plt.xlabel('Quarter Length')
    plt.ylabel('Ocurrence')
    plt.title('Note Durations')
    plt.savefig("durations_histogram.png")
    plt.show()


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

    extract_duration_mappings("./dataset/mid/")
