
from collections import Counter
from typing import Literal
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from feature_extraction.helpers.constants import RESULTS_DIR
from inference_pipeline.serialization import PromptInformation
import pandas as pd
from io import StringIO
import argparse

DIFFICULTIES = range(11)

def load_difficulties(markdown_file: str) -> list[int]:
    '''Extracts all the difficulties from a markdown table'''
    table = pd.read_table(StringIO(markdown_file), sep="|", header=0, skipinitialspace=True)
    table = table.dropna(axis=1, how='all').iloc[1:]
    table.columns = table.columns.str.strip()
    return table["difficulty"].astype(int).tolist()

def load_difficulties_across_all_prompts(llm: str) -> list[int]:
    all_difficulties = []
    for split in range(5):
        prompts = PromptInformation.load_all(f"{RESULTS_DIR}/{llm}/split_{split}/prompts.jsonl")

        for prompt in prompts:
            all_difficulties.extend(load_difficulties(prompt.generated_prompt.sampled_table))

    return all_difficulties

def collect_model_difficulties() -> dict[str, list[int]]:
    '''Collect difficulty values across all subtables and splits.'''
    models_difficulties = {}
    for model in ["gemma2", "mistral", "qwen3"]:
        models_difficulties[model] = load_difficulties_across_all_prompts(model)

    return models_difficulties

def generate_distribution_graph(models_difficulties: dict[str, list[int]], lang: Literal["pt", "en"]) -> None:
    '''Plot aggregated difficulty distributions for all LLMs across all prompts.'''
    counts = {model: Counter(values) for model, values in models_difficulties.items()}

    x = np.arange(len(DIFFICULTIES))
    width = 0.8 / len(models_difficulties)

    fig, ax = plt.subplots(figsize=(10, 6))

    MODEL_LABELS = {
        "gemma2": "Gemma2",
        "qwen3": "Qwen3",
        "mistral": "Mistral"
    }

    for i, (model, model_counts) in enumerate(counts.items()):
        values = [model_counts[difficulty] for difficulty in DIFFICULTIES]

        ax.bar(x + i * width, values, width, label=MODEL_LABELS[model])

    if lang == "pt":
        ax.set_xlabel("Dificuldade")
        ax.set_ylabel("Ocorrências")
        ax.set_title("Distribuição das Dificuldades nas Subtabelas em Todos os Prompts")
    elif lang == "en":
        ax.set_xlabel("Difficulty")
        ax.set_ylabel("Occurrences")
        ax.set_title("Difficulty Distribution Across Subtables in All Prompts")

    ax.set_xticks(x + width * (len(models_difficulties) - 1) / 2)
    ax.set_xticklabels(DIFFICULTIES)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()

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

def main() -> None:
    args = parse_args()

    models_difficulties = collect_model_difficulties()
    for model, difficulties in models_difficulties.items():
        print(f"{model}: {len(difficulties)} occurrences across all splits")

    generate_distribution_graph(models_difficulties, lang=args.lang)

if __name__ == "__main__":
    main()
