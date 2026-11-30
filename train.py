import json
import os
import random
import re
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

SEED = 42
DATA_PATH = os.path.join("data", "dataset_sms_spam_v1.csv")
ARTIFACT_DIR = "artifacts"
TEXT_COLUMN = "Teks"
LABEL_COLUMN = "label"

LABEL_NAMES = ["ham", "spam", "promosi"]
NUM_CLASSES = 3

VOCAB_SIZE = 10000
MAX_LEN = 100
EMBED_DIM = 128
HIDDEN_SIZE = 64
DROPOUT = 0.3
BATCH_SIZE = 32
MAX_EPOCHS = 20
EARLY_STOP_PATIENCE = 4
LEARNING_RATES = [1e-4, 1e-3, 3e-3]

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", normalize_text(text))


def normalize_label(value):
    if pd.isna(value):
        raise ValueError("Ditemukan label kosong pada dataset.")

    try:
        label = int(float(str(value).strip()))
        if label in (0, 1, 2):
            return label
    except (ValueError, TypeError):
        pass

    mapping = {
        "ham": 0, "normal": 0, "bukan spam": 0,
        "spam": 1,
        "promosi": 2, "promotion": 2, "promo": 2,
    }
    label_text = str(value).strip().lower()
    if label_text not in mapping:
        raise ValueError(
            f"Label tidak dikenali: {value!r}. "
            "Gunakan 0=Normal, 1=Spam, 2=Promosi."
        )
    return mapping[label_text]


def load_dataset(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {path}. "
            "Letakkan CSV di folder data/."
        )

    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]

    if TEXT_COLUMN not in df.columns or LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Dataset harus memiliki kolom {TEXT_COLUMN!r} dan {LABEL_COLUMN!r}. "
            f"Kolom ditemukan: {list(df.columns)}"
        )

    df = df[[TEXT_COLUMN, LABEL_COLUMN]].dropna().copy()
    df["text"] = df[TEXT_COLUMN].map(normalize_text)
    df["label"] = df[LABEL_COLUMN].map(normalize_label)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset kosong setelah preprocessing.")

    found = sorted(df["label"].unique().tolist())
    if found != [0, 1, 2]:
        raise ValueError(
            f"Dataset harus memuat ketiga label 0, 1, 2. Ditemukan: {found}"
        )

    return df[["text", "label"]]


def build_vocab(texts):
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, _ in counts.most_common(VOCAB_SIZE - 2):
        vocab[token] = len(vocab)
    return vocab


def encode_text(text, vocab):
    ids = [vocab.get(t, vocab[UNK_TOKEN]) for t in tokenize(text)][:MAX_LEN]
    ids.extend([vocab[PAD_TOKEN]] * (MAX_LEN - len(ids)))
    return ids


class SMSDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.x = torch.tensor(
            [encode_text(text, vocab) for text in texts],
            dtype=torch.long,
        )
        self.y = torch.tensor(np.asarray(labels, dtype=np.int64), dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)
        self.lstm = nn.LSTM(
            EMBED_DIM, HIDDEN_SIZE, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(DROPOUT)
        # Output 3 logits: HAM, Spam, Promosi.
        self.fc = nn.Linear(HIDDEN_SIZE * 2, NUM_CLASSES)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        features = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(features))


def make_loader(dataset, shuffle):
    generator = torch.Generator().manual_seed(SEED) if shuffle else None
    return DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator
    )


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    losses, y_true, y_pred = [], [], []
    for features, labels in loader:
        features, labels = features.to(DEVICE), labels.to(DEVICE)
        logits = model(features)
        losses.append(criterion(logits, labels).item())
        predictions = torch.argmax(logits, dim=1)
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(predictions.cpu().numpy().tolist())
    return (
        float(np.mean(losses)),
        np.asarray(y_true, dtype=np.int64),
        np.asarray(y_pred, dtype=np.int64),
    )


def train_one_run(train_loader, val_loader, vocab_size, learning_rate, class_weights):
    set_seed()
    model = BiLSTMClassifier(vocab_size).to(DEVICE)
    train_criterion = nn.CrossEntropyLoss(weight=class_weights)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_loss, best_state, best_epoch = float("inf"), None, 0
    wait, history = 0, []
    started = time.time()
    stopped_epoch = MAX_EPOCHS

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_losses = []
        for features, labels in train_loader:
            features, labels = features.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = train_criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        val_loss, y_true, y_pred = evaluate(model, val_loader, val_criterion)
        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_accuracy": float(val_acc),
            "val_macro_f1": float(val_f1),
            "learning_rate": current_lr,
        })
        print(
            f"LR={learning_rate:g} epoch={epoch:02d} "
            f"train_loss={np.mean(train_losses):.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"val_macro_f1={val_f1:.4f}"
        )

        if val_loss < best_loss:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            wait += 1
            if wait >= EARLY_STOP_PATIENCE:
                stopped_epoch = epoch
                print("Early stopping.")
                break

    if best_state is None:
        raise RuntimeError("Training tidak menghasilkan model terbaik.")

    model.load_state_dict(best_state)
    val_loss, y_true, y_pred = evaluate(model, val_loader, val_criterion)
    result = {
        "learning_rate": learning_rate,
        "best_epoch": best_epoch,
        "stopping_epoch": stopped_epoch,
        "val_accuracy": float(accuracy_score(y_true, y_pred)),
        "val_loss": float(val_loss),
        "val_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "training_time_seconds": round(time.time() - started, 2),
        "history": history,
    }
    return model, result


def plot_curves(runs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run in runs:
        epochs = [row["epoch"] for row in run["history"]]
        label = f"lr={run['learning_rate']:g}"
        axes[0].plot(
            epochs, [r["val_loss"] for r in run["history"]],
            marker="o", label=label
        )
        axes[1].plot(
            epochs, [r["val_accuracy"] for r in run["history"]],
            marker="o", label=label
        )
    axes[0].set_title("Validation Loss")
    axes[1].set_title("Validation Accuracy")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(True, alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACT_DIR, "training_curves.png"), dpi=160)
    plt.close(fig)


def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    set_seed()

    print("Membaca dataset:", DATA_PATH)
    df = load_dataset()
    print("\nDistribusi kelas:")
    print(df["label"].value_counts().sort_index().rename(
        index={0: "ham", 1: "spam", 2: "promosi"}
    ))

    train_text, temp_text, train_y, temp_y = train_test_split(
        df["text"], df["label"],
        test_size=0.30, random_state=SEED, stratify=df["label"]
    )
    val_text, test_text, val_y, test_y = train_test_split(
        temp_text, temp_y,
        test_size=0.50, random_state=SEED, stratify=temp_y
    )

    vocab = build_vocab(train_text.tolist())
    train_ds = SMSDataset(train_text.tolist(), train_y.tolist(), vocab)
    val_ds = SMSDataset(val_text.tolist(), val_y.tolist(), vocab)
    test_ds = SMSDataset(test_text.tolist(), test_y.tolist(), vocab)

    val_loader = make_loader(val_ds, shuffle=False)
    test_loader = make_loader(test_ds, shuffle=False)

    counts = np.bincount(train_y.to_numpy(dtype=np.int64), minlength=NUM_CLASSES)
    if np.any(counts == 0):
        raise ValueError("Ada kelas yang tidak memiliki sampel training.")
    weights = len(train_y) / (NUM_CLASSES * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    print("\nDevice:", DEVICE)
    print("Jumlah data:", len(df))
    print("Jumlah kelas [ham, spam, promosi]:", counts.tolist())
    print("Train/Validation/Test:", len(train_ds), len(val_ds), len(test_ds))
    print("Class weights:", class_weights.tolist())

    runs, states = [], {}
    for lr in LEARNING_RATES:
        print(f"\n===== Training learning rate {lr:g} =====")
        train_loader = make_loader(train_ds, shuffle=True)
        model, result = train_one_run(
            train_loader, val_loader, len(vocab), lr, class_weights
        )
        runs.append(result)
        states[lr] = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

    summary = pd.DataFrame([
        {k: v for k, v in run.items() if k != "history"}
        for run in runs
    ])
    summary.to_csv(
        os.path.join(ARTIFACT_DIR, "learning_rate_results.csv"), index=False
    )
    with open(os.path.join(ARTIFACT_DIR, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2)
    plot_curves(runs)

    # Pilih berdasarkan macro F1 agar performa semua kelas diperhitungkan.
    best = max(
        runs,
        key=lambda r: (r["val_macro_f1"], r["val_accuracy"], -r["val_loss"])
    )
    best_lr = best["learning_rate"]
    model = BiLSTMClassifier(len(vocab)).to(DEVICE)
    model.load_state_dict(states[best_lr])

    test_loss, y_true, y_pred = evaluate(
        model, test_loader, nn.CrossEntropyLoss()
    )
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2],
        average="macro", zero_division=0
    )
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2],
        average=None, zero_division=0
    )
    report = classification_report(
        y_true, y_pred, labels=[0, 1, 2],
        target_names=LABEL_NAMES, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    per_class = {}
    for i, name in enumerate(LABEL_NAMES):
        per_class[name] = {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    metrics = {
        "dataset": os.path.basename(DATA_PATH),
        "selected_learning_rate": best_lr,
        "selection_criterion": "highest validation macro F1",
        "best_epoch": best["best_epoch"],
        "stopping_epoch": best["stopping_epoch"],
        "test_loss": float(test_loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "dataset_size": int(len(df)),
        "class_distribution": {
            name: int((df["label"] == i).sum())
            for i, name in enumerate(LABEL_NAMES)
        },
        "split": {
            "train": len(train_ds),
            "validation": len(val_ds),
            "test": len(test_ds),
        },
        "device": str(DEVICE),
    }

    with open(os.path.join(ARTIFACT_DIR, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(ARTIFACT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues",
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("BiLSTM Confusion Matrix (Test)")
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "confusion_matrix.png"), dpi=160)
    plt.close()

    torch.save(model.state_dict(), os.path.join(ARTIFACT_DIR, "bilstm_model.pt"))
    with open(os.path.join(ARTIFACT_DIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    config = {
        "vocab_size": len(vocab),
        "embedding_dim": EMBED_DIM,
        "hidden_size": HIDDEN_SIZE,
        "dropout": DROPOUT,
        "max_len": MAX_LEN,
        "pad_token": PAD_TOKEN,
        "unk_token": UNK_TOKEN,
        "num_classes": NUM_CLASSES,
        "label_names": LABEL_NAMES,
        "label_mapping": {"0": "ham", "1": "spam", "2": "promosi"},
        "selected_learning_rate": best_lr,
    }
    with open(os.path.join(ARTIFACT_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("\n===== HASIL TRAINING =====")
    print("\nPerbandingan learning rate:\n", summary.to_string(index=False))
    print("\nLearning rate terpilih:", best_lr)
    print("\nTest metrics:\n", json.dumps(metrics, indent=2))
    print("\nClassification report:\n", report)
    print("\nFile hasil training tersimpan di folder:", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
