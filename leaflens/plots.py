import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def confusion_png(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def reliability_png(curves: dict, path):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    for name, rel in curves.items():
        ax.plot(rel.mean_conf, rel.accuracy, "o-", label=name)
    ax.set_xlabel("Mean confidence"); ax.set_ylabel("Accuracy"); ax.set_title("Reliability diagram")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def coverage_png(curves: dict, path):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for name, cc in curves.items():
        ax.plot(cc.coverage, cc.selective_accuracy, "o-", ms=3, label=name)
    ax.set_xlabel("Coverage (fraction answered)"); ax.set_ylabel("Accuracy on answered")
    ax.set_title("Abstention: accuracy vs coverage"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def recall_bars(rec_by_split: dict, classes, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    w = 0.8 / len(rec_by_split)
    for k, (name, rec) in enumerate(rec_by_split.items()):
        ax.bar(np.arange(len(classes)) + k * w, [rec[c] for c in classes], w, label=name)
    ax.set_xticks(np.arange(len(classes)) + 0.4 - w / 2, classes, rotation=20)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Recall"); ax.set_title("Per-class recall"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def image_grid(images, titles, path, cols=3):
    rows = int(np.ceil(len(images) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs:
        ax.axis("off")
    for ax, im, t in zip(axs, images, titles):
        ax.imshow(im); ax.set_title(t, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
