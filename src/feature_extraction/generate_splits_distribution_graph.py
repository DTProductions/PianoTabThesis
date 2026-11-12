import pandas as pd
import matplotlib.pyplot as plt
from feature_extraction.helpers.constants import SPLITS_DIR
import argparse
from typing import Literal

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

def display_multifold_distribution_graph(lang: Literal["pt", "en"], train: bool) -> None:
    BAR_WIDTH = 0.15

    plt.figure(figsize=(9, 6))

    for fold in range(5):
        if train:
            data_csv = f"{SPLITS_DIR}/{fold}/experiment_train.csv"
        else:
            data_csv = f"{SPLITS_DIR}/{fold}/experiment_test.csv"

        loaded_df = pd.read_csv(data_csv)
        difficulties = loaded_df["difficulty"].tolist()

        counts = [difficulties.count(i) for i in range(11)]

        print(f"Fold {fold}: {len(loaded_df)} records loaded")

        positions = [difficulty + (fold - 2) * BAR_WIDTH for difficulty in range(11)]

        if lang == "pt":
            plt.bar(positions, counts, width=BAR_WIDTH, label=f"Combinação de Splits {fold}")
        else:
            plt.bar(positions, counts, width=BAR_WIDTH, label=f"Fold {fold}")

    if lang == "pt":
        plt.xlabel("Dificuldade")
        plt.ylabel("Quantidade de Músicas")
        plt.title(f"Distribuição Dos Splits de {"Treinamento" if train else "Teste"}")
    else:
        plt.xlabel("Difficulty")
        plt.ylabel("Pieces")
        plt.title(f"{"Train" if train else "Test"} Split Difficulty Distribution")

    plt.xticks(range(11))
    plt.legend()
    plt.tight_layout()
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
        required=False,
    )

    return parser.parse_args()

def main():
    args = parse_args()

    if args.split is None:
        display_multifold_distribution_graph(args.lang, True)
        display_multifold_distribution_graph(args.lang, False)
    elif args.lang == "pt":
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