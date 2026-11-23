import pretty_midi
from research.config.project_constants import PROJECT_ROOT

def log_time_signatures(chunk: int):
    '''Only logs time signatures other than 4/4.'''
    midi_folder = PROJECT_ROOT / "dataset" / "mid" / f"chunk{chunk}"
    for path in midi_folder.iterdir():
        if path.is_file():
            midi_data = pretty_midi.PrettyMIDI(path)
            for time_signature in midi_data.time_signature_changes:
                if time_signature.numerator != 4 or time_signature.denominator != 4:
                    print(f"{path.stem}: Time Signature set to {time_signature.numerator}/{time_signature.denominator} at {time_signature.time}")

def main():
    # The MIDI files should already be chunked before running this script.
    for i in range(1, 41):
        print(f"Logging non 4/4 time signatures in chunk {i}")
        log_time_signatures(i)

if __name__ == "__main__":
    main()