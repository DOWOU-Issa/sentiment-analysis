"""Figures enregistrées dans results/."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(cm, title, path="results/confusion_matrix.png",
                          labels=("négative", "positive")):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results, path="results/model_comparison.png"):
    names = list(results)
    scores = [results[n]["accuracy"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.barh(names, scores, color="#33a99b")
    ax.bar_label(bars, labels=[f"{s:.1f} %" for s in scores], padding=4)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy sur le jeu de test (%)")
    ax.invert_yaxis()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
