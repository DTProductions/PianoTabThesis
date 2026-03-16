from music21 import converter
import numpy as np
import matplotlib.pyplot as plt
import pathlib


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


extract_duration_mappings("./dataset/mid/")