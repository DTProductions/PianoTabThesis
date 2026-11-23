import matplotlib.pyplot as plt
from research.analysis.statistics.subtable_evaluation import mean_pairwise_similarity
import numpy as np
import argparse
from research.analysis.integration.results_provider import ResultsProvider
from research.analysis.constants import LLMId
from typing import Literal
from research.analysis.visualization.constants import GRAPHICS_DIR
from matplotlib.ticker import FuncFormatter

RESULTS_PROVIDER = ResultsProvider()

def mean_fold_similarity(model: LLMId, fold: int) -> float | None:
    '''Calculates the mean pairwise jaccard similarity across all prompts for an LLM in a specific fold.'''
    tables = RESULTS_PROVIDER.get_prompts_subtables(llm=model, fold=fold)
    mean_similarity = mean_pairwise_similarity([table.row_set for table in tables])
    return mean_similarity

def plot_model_fold_similarities(lang: Literal["pt", "en"]) -> None:
    MODELS = ["gemma2", "mistral", "qwen3"]
    COLORS = ["#0072B2", "#E69F00", "#009E73"]
    MODEL_LABELS = {
        "gemma2": "Gemma2",
        "qwen3": "Qwen3",
        "mistral": "Mistral"
    }

    folds = range(RESULTS_PROVIDER.dataset.folds)
    similarities = {
        model: [mean_fold_similarity(model, fold) for fold in folds]
        for model in MODELS
    }

    x = np.arange(len(folds))
    BAR_WIDTH = 0.18

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, model in enumerate(MODELS):
        ax.bar(x + i * BAR_WIDTH, similarities[model], BAR_WIDTH, label=MODEL_LABELS[model], color=COLORS[i])

    if lang == "pt":
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}".replace(".", ",")))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}".replace(".", ",")))
        ax.set_xlabel("Combinação de Splits")
        ax.set_ylabel("Similaridade Média de Jaccard")
        ax.set_title("Similaridade Média Entre Subtabelas por Modelo e Combinação de Splits")
        ax.set_xticks(x + BAR_WIDTH, [f"{fold}" for fold in folds])
        ax.set_ylim(0, 1)
        ax.legend(title="Modelo", bbox_to_anchor=(1.025, 1), loc='upper left', borderaxespad=0)
    elif lang == "en":
        ax.set_xlabel("Fold")
        ax.set_ylabel("Mean Jaccard Similarity")
        ax.set_title("Mean Subtable Similarity Across Models and Folds")
        ax.set_xticks(x + BAR_WIDTH, [f"{fold}" for fold in folds])
        ax.set_ylim(0, 1)
        ax.legend(title="Model", bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0)

    fig.tight_layout()
    plt.savefig(GRAPHICS_DIR / "subtables_similarity.pdf", dpi=300, bbox_inches="tight", format="pdf")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--lang", choices=["pt", "en"], required=True)

    return parser.parse_args()

def main():
    args = parse_args()
    plot_model_fold_similarities(args.lang)

if __name__ == "__main__":
    main()