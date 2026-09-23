from pathlib import Path

import matplotlib.pyplot as plt


def generate_split_distribution_graph():
    # Hardcoded distribution
    difficulties = [10, 10, 1, 5, 8, 1, 4, 8, 1, 5, 4, 8, 10, 8, 8]
    counts = [difficulties.count(i) for i in range(11)]

    plt.bar(range(11), counts)

    plt.xlabel("Dificuldade")
    plt.ylabel("Quantidade de músicas")
    plt.title("Distribuição de Dificuldades nas Subtabelas")
    plt.xticks(range(11))

    plt.show()

generate_split_distribution_graph()