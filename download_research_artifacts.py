from pathlib import Path
from urllib.request import urlretrieve
import shutil
from zipfile import ZipFile

ROOT_PATH = Path(__file__).parent
RESEARCH_ARTIFACTS_DIR = ROOT_PATH / "dataset" / "research_artifacts"

def download_artifacts() -> None:
    RESEARCH_ARTIFACTS_RECORD_ID = "24360920"

    print("Downloading dataset.zip")
    file_url = f"https://zenodo.org/records/{RESEARCH_ARTIFACTS_RECORD_ID}/files/dataset.zip"
    urlretrieve(file_url, RESEARCH_ARTIFACTS_DIR / "dataset.zip")

    print("Downloading results.zip")
    file_url = f"https://zenodo.org/records/{RESEARCH_ARTIFACTS_RECORD_ID}/files/results.zip"
    urlretrieve(file_url, RESEARCH_ARTIFACTS_DIR / "results.zip")

    print("Downloading subtables.zip")
    file_url = f"https://zenodo.org/records/{RESEARCH_ARTIFACTS_RECORD_ID}/files/subtables.zip"
    urlretrieve(file_url, RESEARCH_ARTIFACTS_DIR / "subtables.zip")

def unzip_files() -> None:
    with ZipFile(RESEARCH_ARTIFACTS_DIR / "dataset.zip", "r") as zip_file:
        zip_file.extractall(RESEARCH_ARTIFACTS_DIR)

    with ZipFile(RESEARCH_ARTIFACTS_DIR / "results.zip", "r") as zip_file:
        zip_file.extractall(RESEARCH_ARTIFACTS_DIR)

    with ZipFile(RESEARCH_ARTIFACTS_DIR / "subtables.zip", "r") as zip_file:
        zip_file.extractall(RESEARCH_ARTIFACTS_DIR)

def copy_files() -> None:
    shutil.copytree(RESEARCH_ARTIFACTS_DIR / "dataset" / "notes", ROOT_PATH / "dataset" / "notes", dirs_exist_ok=True)
    shutil.copytree(RESEARCH_ARTIFACTS_DIR / "results", ROOT_PATH / "results", dirs_exist_ok=True)
    shutil.copytree(RESEARCH_ARTIFACTS_DIR / "subtables", ROOT_PATH / "subtables", dirs_exist_ok=True)

def main():
    print("Downloading research artifacts")
    download_artifacts()
    print("Research artifacts successfully downloaded, arranging files...")
    unzip_files()
    copy_files()
    print("Artifacts successfully arranged")

if __name__ == "__main__":
    main()