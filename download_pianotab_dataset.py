from pathlib import Path
from urllib.request import urlretrieve
import shutil
from zipfile import ZipFile

ROOT_PATH = Path(__file__).parent
PIANOTAB_DIR = ROOT_PATH / "dataset" / "piano_tab"

def copy_fold(fold: str) -> None:
    for file in Path(PIANOTAB_DIR / "PianoTab" / "dataset"/ "folds" / fold).iterdir():
        if file.name != ".gitignore" and file.is_file():
            shutil.copy(file, Path(ROOT_PATH / "dataset" / "folds" / fold / file.name))

def main():
    PIANOTAB_RECORD_ID = "24350777"

    # Download dataset files from Zenodo
    print("Downloading the PianoTab dataset")
    piano_tab_url = f"https://zenodo.org/records/{PIANOTAB_RECORD_ID}/files/PianoTab.zip"
    urlretrieve(piano_tab_url, PIANOTAB_DIR / "PianoTab.zip")
    print("PianoTab dataset successfully downloaded, setting up folds...")

    with ZipFile(PIANOTAB_DIR / "PianoTab.zip", "r") as piano_tab_zip:
        piano_tab_zip.extractall(PIANOTAB_DIR)

    copy_fold("0")
    copy_fold("1")
    copy_fold("2")
    copy_fold("3")
    copy_fold("4")

    print("All folds ready")

if __name__ == "__main__":
    main()