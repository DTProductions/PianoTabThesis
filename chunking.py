import pathlib
import shutil


def chunk_dataset(midi_dir):
    '''
    Chunk midi dataset to facilitate concurrent processing
    '''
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


if __name__ == "__main__":
    print("Chunking Dataset")
    chunk_dataset("./dataset/mid/")
    print("Chunking Complete")