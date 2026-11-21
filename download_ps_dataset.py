from pathlib import Path
from urllib.request import urlretrieve
import shutil
from zipfile import ZipFile

def main():
    print("Downloading the Piano Syllabus dataset")
    PS_RECORD_ID = "14794592"
    ROOT_PATH = Path(__file__).parent
    PS_DIR = ROOT_PATH / "dataset" / "piano_syllabus_original"

    # Download dataset files from Zenodo
    mid_url = f"https://zenodo.org/records/{PS_RECORD_ID}/files/mid.zip"
    urlretrieve(mid_url, PS_DIR / "mid.zip")

    new_clean_data_url = f"https://zenodo.org/records/{PS_RECORD_ID}/files/new_clean_data.json"
    urlretrieve(new_clean_data_url, PS_DIR / "new_clean_data.json")

    split_audio_url = f"https://zenodo.org/records/{PS_RECORD_ID}/files/split_audio.json"
    urlretrieve(split_audio_url, PS_DIR / "split_audio.json")
    print("Download complete, arranging files...")

    # Move dataset files to their corresponding project directories.
    with ZipFile(PS_DIR / "mid.zip", "r") as mid_zip:
        mid_zip.extractall(ROOT_PATH / "dataset")

    shutil.copy(PS_DIR / "split_audio.json", ROOT_PATH / "dataset" / "metadata" / "split_audio.json")
    shutil.copy(PS_DIR / "new_clean_data.json", ROOT_PATH / "dataset" / "metadata" / "new_clean_data.json")

    # This file is broken in the original dataset.
    (ROOT_PATH / "dataset" / "mid" / "Tchaikovsky P.Impromptu - op 72 no 1 F minor.mid").unlink()

    # Setup ground truth test fixtures.
    shutil.copy(ROOT_PATH / "dataset" / "mid" / "Bach J.S.2-Part Invention No 1 in C major BWV 772.mid",
                ROOT_PATH / "tests" / "piano_tab" / "fixtures" / "ground_truth_mid" / "Bach J.S.2-Part Invention No 1 in C major BWV 772.mid")

    shutil.copy(ROOT_PATH / "dataset" / "mid" / "Grieg E.Arietta (Lyric Pieces Op 12 No 1).mid",
                ROOT_PATH / "tests" / "piano_tab" / "fixtures" / "ground_truth_mid" / "Grieg E.Arietta (Lyric Pieces Op 12 No 1).mid")

    print("Dataset set up successfully")

if __name__ == "__main__":
    main()