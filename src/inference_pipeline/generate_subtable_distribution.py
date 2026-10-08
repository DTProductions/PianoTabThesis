import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import argparse
from feature_extraction.helpers.constants import PROJECT_ROOT
from typing import Literal

def load_difficulties(markdown_file: str) -> list[float]:
    '''Extracts all the difficulties from a markdown file containing a table'''
    table = pd.read_table(markdown_file, sep="|", header=0, skipinitialspace=True)
    table = table.dropna(axis=1, how='all').iloc[1:]
    table.columns = table.columns.str.strip()
    return table["difficulty"].astype(int).tolist()

def generate_subtable_distribution_graph(difficulties: list[float], lang: Literal["pt", "en"], title: str) -> None:
    counts = [difficulties.count(i) for i in range(11)]

    plt.bar(range(11), counts)

    if lang == "pt":
        plt.xlabel("Dificuldade")
        plt.ylabel("Quantidade de Músicas")
        plt.title(title)
    elif lang == "en":
        plt.xlabel("Difficulty")
        plt.ylabel("Pieces")
        plt.title(title)
    plt.xticks(range(11))

    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.show()

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", choices=["gemma2", "qwen3", "mistral"], required=True)
    parser.add_argument("--table", type=int, required=True)
    parser.add_argument("--lang", choices=["pt", "en"], required=True)
    parser.add_argument("--split", type=int, choices=range(5), required=True,)
    parser.add_argument("--title")

    return parser.parse_args()

def main():
    args = parse_args()
    table_dir = PROJECT_ROOT / f"subtables/{args.model}/split_{args.split}/{args.table}.md"
    if not table_dir.exists():
        print("The selected table does not exist")
        return
    
    difficulties = load_difficulties(str(table_dir))
    if args.title != None:
        generate_subtable_distribution_graph(difficulties, args.lang, args.title)
    elif args.lang == "pt":
        generate_subtable_distribution_graph(difficulties, args.lang, "Distribuição de Dificuldades nas Subtabelas")
    elif args.lang == "en":
        generate_subtable_distribution_graph(difficulties, args.lang, "Difficulty Distribution of Subtables")

if __name__ == "__main__":
    main()