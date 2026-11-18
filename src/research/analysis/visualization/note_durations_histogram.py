import matplotlib.pyplot as plt
from research.config.project_constants import PROJECT_ROOT
from research.analysis.integration.results_provider import ResultsProvider
from typing import Literal
import argparse

RESULTS_PROVIDER = ResultsProvider()

def display_duration_histogram(lang: Literal["pt", "en"], bins=100, to_max=False) -> None:
    df = RESULTS_PROVIDER.get_note_occurrences()

    durations = df["duration"].to_list()
    occurrences = df["occurrences"].to_list()

    if to_max:
        bins.append(max(durations))
    
    plt.figure(figsize=(10,5))
    plt.hist(durations, weights=occurrences, bins=bins, color="skyblue", edgecolor="black")

    if lang == "pt":
        plt.xlabel("Duração (semínimas)")
        plt.ylabel("Número de Ocorrências")
        plt.title("Distribuição das Durações das Notas no Dataset PianoSyllabus")
    else:
        plt.xlabel("Note Duration (quarter notes)")
        plt.ylabel("Notes")
        plt.title("Note Durations")

    plt.ticklabel_format(style="plain", axis="y")
    NOTE_DURATION_HISTOGRAM_PATH = PROJECT_ROOT / "graphics" / "durations_histogram.png"
    plt.savefig(NOTE_DURATION_HISTOGRAM_PATH)
    plt.show()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["pt", "en"], required=True)
    return parser.parse_args()

def main():
    args = parse_args()    
    display_duration_histogram(args.lang, [0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16], to_max=False)

if __name__ == "__main__":
    main()