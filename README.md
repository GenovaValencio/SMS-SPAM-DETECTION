# SMS Spam Detection using BiLSTM

Deteksi SMS spam dengan Bidirectional LSTM, sesuai proposal kelompok:
Embedding + BiLSTM + dense head (sigmoid), Binary Cross-Entropy, dan eksperimen learning rate.

## Dataset

UCI SMS Spam Collection (`data/SMSSpamCollection`), dua kelas:

- `ham` = pesan biasa
- `spam` = pesan spam
- `promosi` = pesan promosi

Split stratified 70:15:15 dengan `random_state = 42`. Vocabulary dibangun hanya dari data latih (maksimum 10.000 token). Ketidakseimbangan kelas ditangani dengan `pos_weight` pada loss training. Validation dan test tetap pada distribusi asli.

## Konfigurasi

| Setting | Nilai |
| --- | --- |
| Arsitektur | Embedding + BiLSTM + Dense |
| Embedding / hidden / dropout | 128 / 64 per arah / 0.3 |
| Panjang sekuens | 100 |
| Optimizer | Adam, weight decay 1e-4 |
| Learning rate | 1e-4, 1e-3 (baseline), 3e-3 |
| Batch size | 64 |
| Epoch maksimum | 20 |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 2) |
| Early stopping | Validation loss, patience 4 |
| Loss | Binary cross-entropy |
| Seed | 42 |

Learning rate terbaik dipilih dari akurasi validation, lalu dievaluasi sekali pada test set.

## Menjalankan

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Artefak

`python train.py` menulis ke `artifacts/`:

- `bilstm_model.pt`, `vocab.json`, `config.json`
- `learning_rate_results.csv`, `training_history.json`, `training_curves.png`
- `test_metrics.json`, `classification_report.txt`, `confusion_matrix.png`

Gunakan angka pada file tersebut untuk laporan, bukan angka perkiraan.
