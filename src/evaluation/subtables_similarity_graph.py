import matplotlib.pyplot as plt
from feature_extraction.helpers.constants import RESULTS_DIR
from inference_pipeline.serialization import PromptInformation
from evaluation.subtable_evaluator import MarkdownTable, mean_pairwise_similarity
import numpy as np
import argparse

def mean_split_similarity(model: str, split: int) -> float | None:
    prompts = PromptInformation.load_all(f"{RESULTS_DIR}/{model}/split_{split}/prompts.jsonl")

    tables = [MarkdownTable(prompt.generated_prompt.sampled_table) for prompt in prompts]

    mean_similarity = mean_pairwise_similarity([table.row_set for table in tables])
    return mean_similarity

def plot_model_split_similarities(lang: str) -> None:
    MODELS = ["gemma2", "mistral", "qwen3"]
    COLORS = ["#0072B2", "#E69F00", "#009E73"]
    MODEL_LABELS = {
        "gemma2": "Gemma2",
        "qwen3": "Qwen3",
        "mistral": "Mistral"
    }

    splits = range(5)
    similarities = {
        model: [mean_split_similarity(model, split) for split in splits]
        for model in MODELS
    }

    x = np.arange(len(splits))
    BAR_WIDTH = 0.18

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, model in enumerate(MODELS):
        ax.bar(x + i * BAR_WIDTH, similarities[model], BAR_WIDTH, label=MODEL_LABELS[model], color=COLORS[i])

    if lang == "pt":
        ax.set_xlabel("Combinação de Splits")
        ax.set_ylabel("Similaridade Média de Jaccard")
        ax.set_title("Similaridade Média Entre Subtabelas por Modelo e Split")
        ax.set_xticks(x + BAR_WIDTH, [f"{split}" for split in splits])
        ax.set_ylim(0, 1)
        ax.legend(title="Modelo", bbox_to_anchor=(1.025, 1), loc='upper left', borderaxespad=0)
    elif lang == "en":
        ax.set_xlabel("Fold")
        ax.set_ylabel("Mean Jaccard Similarity")
        ax.set_title("Mean Subtable Similarity Across Models and Splits")
        ax.set_xticks(x + BAR_WIDTH, [f"{split}" for split in splits])
        ax.set_ylim(0, 1)
        ax.legend(title="Model", bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0)

    fig.tight_layout()
    plt.show()

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lang",
        choices=["pt", "en"],
        required=True
    )

    return parser.parse_args()

def main():
    args = parse_args()
    plot_model_split_similarities(args.lang)

if __name__ == "__main__":
    main()