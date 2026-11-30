"""Streamlit app for the trained 3-class BiLSTM SMS classifier."""

import json
import re

import streamlit as st
import torch
import torch.nn as nn


ARTIFACT_DIR = "artifacts"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# PREPROCESSING
# Harus sama dengan preprocessing pada train.py
# ============================================================

def normalize_text(text):
    text = str(text).lower()
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", normalize_text(text))


# ============================================================
# MODEL
# Arsitektur harus sama dengan BiLSTMClassifier pada train.py
# ============================================================

class BiLSTMClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.embedding = nn.Embedding(
            config["vocab_size"],
            config["embedding_dim"],
            padding_idx=0,
        )

        self.lstm = nn.LSTM(
            input_size=config["embedding_dim"],
            hidden_size=config["hidden_size"],
            batch_first=True,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(config["dropout"])

        # Tiga output: HAM, Spam, Promosi.
        self.fc = nn.Linear(
            config["hidden_size"] * 2,
            config["num_classes"],
        )

    def forward(self, x):
        _, (hidden, _) = self.lstm(self.embedding(x))

        features = torch.cat(
            (hidden[-2], hidden[-1]),
            dim=1,
        )

        # Mengembalikan logits untuk ketiga kelas.
        return self.fc(self.dropout(features))


# ============================================================
# LOAD MODEL DAN ARTIFACT
# ============================================================

@st.cache_resource
def load_model():
    with open(
        f"{ARTIFACT_DIR}/config.json",
        encoding="utf-8",
    ) as handle:
        config = json.load(handle)

    with open(
        f"{ARTIFACT_DIR}/vocab.json",
        encoding="utf-8",
    ) as handle:
        vocab = json.load(handle)

    # Pastikan aplikasi memakai model 3 kelas.
    if config.get("num_classes") != 3:
        raise ValueError(
            "Model yang tersedia bukan model 3 kelas. "
            "Jalankan ulang `python train.py` dengan train.py versi terbaru."
        )

    label_names = config.get(
        "label_names",
        ["ham", "spam", "promosi"],
    )

    if label_names != ["ham", "spam", "promosi"]:
        raise ValueError(
            "Urutan label pada config.json tidak sesuai. "
            "Urutan yang dibutuhkan: ham, spam, promosi."
        )

    model = BiLSTMClassifier(config).to(DEVICE)

    state = torch.load(
        f"{ARTIFACT_DIR}/bilstm_model.pt",
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    return model, vocab, config


# ============================================================
# PREDIKSI 3 KELAS
# ============================================================

def predict(message, model, vocab, config):
    tokens = tokenize(message)[:config["max_len"]]

    unk_id = vocab[config["unk_token"]]
    pad_id = vocab[config["pad_token"]]

    ids = [
        vocab.get(token, unk_id)
        for token in tokens
    ]

    ids.extend(
        [pad_id] * (config["max_len"] - len(ids))
    )

    features = torch.tensor(
        [ids],
        dtype=torch.long,
        device=DEVICE,
    )

    with torch.no_grad():
        logits = model(features)

        # Softmax mengubah logits menjadi probabilitas 3 kelas.
        probabilities = torch.softmax(logits, dim=1)[0]

        predicted_index = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted_index].item())

    label_names = config["label_names"]
    predicted_label = label_names[predicted_index]

    probability_dict = {
        label_names[i]: float(probabilities[i].item())
        for i in range(len(label_names))
    }

    return predicted_label, confidence, probability_dict


# ============================================================
# TAMPILAN STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Klasifikasi SMS BiLSTM",
    page_icon="📩",
    layout="centered",
)

st.title("Klasifikasi SMS menggunakan BiLSTM")

st.write(
    "Masukkan teks SMS untuk mengklasifikasikannya ke dalam "
    "**HAM (Normal)**, **Spam**, atau **Promosi**."
)

try:
    model, vocab, config = load_model()

except FileNotFoundError:
    st.error(
        "File model belum tersedia. Jalankan `python train.py` "
        "terlebih dahulu sampai proses training selesai."
    )
    st.stop()

except (ValueError, KeyError, RuntimeError) as error:
    st.error(f"Gagal memuat model: {error}")
    st.stop()


examples = {
    "Contoh HAM": (
        "Saya sudah sampai rumah. Nanti saya kabari lagi ya."
    ),
    "Contoh Spam": (
        "Selamat Anda memenangkan hadiah jutaan rupiah. "
        "Segera klaim hadiah sekarang!"
    ),
    "Contoh Promosi": (
        "Paket Surprise Deal 23GB, Vision+, Prime Video, "
        "WETV selama 30 hari telah aktif."
    ),
}

if "message" not in st.session_state:
    st.session_state.message = ""

picked = st.radio(
    "Pilih contoh pesan",
    ["Ketik sendiri", *examples.keys()],
    horizontal=True,
)

if picked != "Ketik sendiri":
    st.session_state.message = examples[picked]

message = st.text_area(
    "Isi pesan SMS",
    key="message",
    placeholder="Masukkan teks SMS di sini...",
    height=150,
)

if st.button(
    "Klasifikasikan SMS",
    type="primary",
    use_container_width=True,
):
    if not message.strip():
        st.warning("Masukkan teks SMS terlebih dahulu.")

    else:
        label, confidence, probabilities = predict(
            message,
            model,
            vocab,
            config,
        )

        display_names = {
            "ham": "HAM (Normal)",
            "spam": "Spam",
            "promosi": "Promosi",
        }

        st.subheader("Hasil Prediksi")

        if label == "ham":
            st.success(f"Hasil prediksi: {display_names[label]}")
        elif label == "spam":
            st.error(f"Hasil prediksi: {display_names[label]}")
        else:
            st.info(f"Hasil prediksi: {display_names[label]}")

        st.metric(
            "Confidence",
            f"{confidence * 100:.2f}%",
        )

        st.progress(
            min(max(confidence, 0.0), 1.0)
        )

        st.subheader("Probabilitas Setiap Kategori")

        for category in ["ham", "spam", "promosi"]:
            probability = probabilities[category]
            st.write(
                f"**{display_names[category]}:** "
                f"{probability * 100:.2f}%"
            )
            st.progress(
                min(max(probability, 0.0), 1.0)
            )

        st.caption(
            "Confidence merupakan tingkat keyakinan model berdasarkan "
            "hasil prediksi, bukan jaminan bahwa isi pesan atau tautan aman."
        )


st.divider()

st.caption(
    "Dataset: dataset_sms_spam_v1.csv | "
    "Arsitektur: Embedding + BiLSTM + Softmax | "
    f"Learning rate terpilih: {config['selected_learning_rate']}"
)
