import pandas as pd
import matplotlib.pyplot as plt
from feature_extraction.helpers.constants import SPLITS_DIR
import argparse

def display_split_distribution_graph(xlabel: str, ylabel: str, title: str, split: int, train: bool) -> None:
    if train:
        data_csv = f"{SPLITS_DIR}/{split}/experiment_train.csv"
    else:
        data_csv = f"{SPLITS_DIR}/{split}/experiment_test.csv"
    loaded_df = pd.read_csv(data_csv)

    difficulties = loaded_df["difficulty"].tolist()
    print(f"{len(difficulties)} records loaded")

    counts = [difficulties.count(i) for i in range(11)]

    plt.bar(range(11), counts)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)

    plt.xticks(range(11))
    plt.show()

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lang",
        choices=["pt", "en"],
        required=True
    )

    parser.add_argument(
        "--split",
        type=int,
        choices=range(5),
        required=True,
    )

    return parser.parse_args()

def main():
    args = parse_args()

    if args.lang == "pt":
        display_split_distribution_graph(
            xlabel="Dificuldade",
            ylabel="Quantidade de Músicas",
            title="Distribuição do Split de Teste",
            split=args.split,
            train=False
        )
        display_split_distribution_graph(
            xlabel="Dificuldade",
            ylabel="Quantidade de Músicas",
            title="Distribuição do Split de Treinamento",
            split=args.split,
            train=True
        )
    else:
        display_split_distribution_graph(
            xlabel="Difficulty",
            ylabel="Pieces",
            title="Test Split Difficulty Distribution",
            split=args.split,
            train=False
        )
        display_split_distribution_graph(
            xlabel="Difficulty",
            ylabel="Pieces",
            title="Train Split Difficulty Distribution",
            split=args.split,
            train=True
        )

if __name__ == "__main__":
    main()