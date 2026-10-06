import matplotlib.pyplot as plt
import polars as pl
from feature_extraction.helpers.constants import NOTE_OCURRENCES_CSV_PATH, NOTE_DURATION_HISTOGRAM_PATH


def display_duration_histogram(source_file: str, title: str, x_lbl: str, y_lbl: str, bins=100, to_max=False):
    with open(source_file, "r"):
        df = pl.read_csv(source_file, encoding="utf8")

        durations = df["duration"].to_list()
        occurrences = df["occurrences"].to_list()

        if to_max:
            bins.append(max(durations))
        
        plt.figure(figsize=(10,5))
        plt.hist(durations, weights=occurrences, bins=bins, color="skyblue", edgecolor="black")
        plt.xlabel(x_lbl)
        plt.ylabel(y_lbl)
        plt.title(title)
        plt.ticklabel_format(style="plain", axis="y")
        plt.savefig(NOTE_DURATION_HISTOGRAM_PATH)
        plt.show()


if __name__ == "__main__":
    while True:
        response = input("Generate Portuguese or English version(P for Portuguese, E for English)? ")
        if response in ["P", "p", "E", "e"]:
            break
    
    if response in ["P", "p"]:
        display_duration_histogram(NOTE_OCURRENCES_CSV_PATH, "Distribuição das Durações das Notas no Dataset PianoSyllabus", "Duração (beats)", "Número de Ocorrências", [0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16], to_max=False)
    else:
        display_duration_histogram(NOTE_OCURRENCES_CSV_PATH, "Note Durations", "Note Duration (beats)", "Notes", [0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16], to_max=False)