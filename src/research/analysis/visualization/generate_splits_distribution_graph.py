import matplotlib.pyplot as plt
import argparse
from typing import Literal
from research.analysis.integration.results_provider import ResultsProvider
from pathlib import Path
from research.analysis.visualization.constants import GRAPHICS_DIR

RESULTS_PROVIDER = ResultsProvider()

def display_split_distribution_graph(fold: int, train: bool, lang: Literal["pt", "en"], save_path: Path) -> None:
    if train:
        loaded_df = RESULTS_PROVIDER.dataset.get_train_split(fold=fold, quantized=False)
    else:
        loaded_df = RESULTS_PROVIDER.dataset.get_test_split(fold=fold, quantized=False)

    difficulties = loaded_df["difficulty"].tolist()
    print(f"{len(difficulties)} records loaded")

    counts = [difficulties.count(i) for i in range(11)]

    plt.bar(range(11), counts)

    if lang == "pt":
        plt.xlabel("Dificuldade")
        plt.ylabel("Quantidade de Músicas")
        plt.title(f"Distribuição do Split de {"Treinamento" if train else "Teste"}")
    else:
        plt.xlabel("Difficulty")
        plt.ylabel("Pieces")
        plt.title(f"{"Train" if train else "Test"} Split Difficulty Distribution")

    plt.xticks(range(11))
    plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")

def display_multifold_distribution_graph(lang: Literal["pt", "en"], train: bool, save_path: Path) -> None:
    BAR_WIDTH = 0.15

    plt.figure(figsize=(9, 6))

    for fold in range(RESULTS_PROVIDER.dataset.folds):
        if train:
            loaded_df = RESULTS_PROVIDER.dataset.get_train_split(fold=fold, quantized=False)
        else:
            loaded_df = RESULTS_PROVIDER.dataset.get_test_split(fold=fold, quantized=False)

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
        plt.title(f"Distribuição dos Splits de {"Treinamento" if train else "Teste"}")
    else:
        plt.xlabel("Difficulty")
        plt.ylabel("Pieces")
        plt.title(f"{"Train" if train else "Test"} Split Difficulty Distribution")

    plt.xticks(range(11))
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lang",
        choices=["pt", "en"],
        required=True
    )

    parser.add_argument(
        "--fold",
        type=int,
        choices=range(RESULTS_PROVIDER.dataset.folds),
        required=False,
    )

    return parser.parse_args()

def main():
    args = parse_args()

    if args.fold is None:
        train_save_path = GRAPHICS_DIR / "split_distribution" / f"multisplit_train_split_distribution.pdf"
        test_save_path = GRAPHICS_DIR / "split_distribution" / f"multisplit_test_split_distribution.pdf"

        display_multifold_distribution_graph(lang=args.lang, train=True, save_path=train_save_path)
        display_multifold_distribution_graph(lang=args.lang, train=False, save_path=test_save_path)
    else:
        train_save_path = GRAPHICS_DIR / "split_distribution" / f"fold_{args.fold}_train_split_distribution.pdf"
        test_save_path = GRAPHICS_DIR / "split_distribution" / f"fold_{args.fold}_test_split_distribution.pdf"

        display_split_distribution_graph(fold=args.fold, train=True, lang=args.lang, save_path=train_save_path)
        display_split_distribution_graph(fold=args.fold, train=False, lang=args.lang, save_path=test_save_path)

if __name__ == "__main__":
    main()