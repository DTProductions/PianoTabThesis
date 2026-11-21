from pathlib import Path
import shutil
from research.config.project_constants import PROJECT_ROOT

def chunk_dataset(midi_dir: Path | str) -> None:
    '''Chunk midi dataset to facilitate concurrent processing'''
    midi_dir = Path(midi_dir)

    midi_files = [path for path in midi_dir.iterdir() if path.is_file() and path.suffix == ".mid"]
    midi_files.sort()

    current_chunk = 1
    chunk_folder = midi_dir / f"chunk{current_chunk}"
    chunk_folder.mkdir()

    for i, file in enumerate(midi_files, start=1):
        if i % 201 == 0:
            current_chunk += 1
            chunk_folder = midi_dir / f"chunk{current_chunk}"
            chunk_folder.mkdir()

        shutil.move(file, f"{chunk_folder / file.name}")

def main():
    MIDI_DIR = PROJECT_ROOT / "dataset" / "mid"
    print("Chunking Dataset")
    chunk_dataset(midi_dir=MIDI_DIR)
    print("Chunking Complete")

if __name__ == "__main__":
    main()