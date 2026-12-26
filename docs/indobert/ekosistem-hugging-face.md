# Ekosistem Hugging Face

## Learning objectives

- Mengenal Hugging Face dan pustakanya.
- Menyiapkan lingkungan kerja.
- Memahami arti awalan `Auto`.

## Apa itu Hugging Face?

**Hugging Face Hub** adalah tempat berbagi model dan dataset, mirip GitHub untuk machine learning. Perusahaan yang sama
membuat pustaka Python untuk memakainya.

| Pustaka | Kegunaan |
| --- | --- |
| `transformers` | tokenizer, model, dan `Trainer` |
| `datasets` | memuat dan mengolah dataset |
| `accelerate` | dipakai `Trainer` untuk berjalan di GPU |

Di balik layar, modelnya tetap `nn.Module` PyTorch. Semua yang sudah kamu pelajari masih berlaku.

## Instalasi

Notebook dengan GPU sangat membantu. Jalankan di lingkungan terpisah:

```bash
pip install torch transformers datasets accelerate scikit-learn
```

```python
import torch
import transformers

print(transformers.__version__)
print("GPU tersedia:", torch.cuda.is_available())
```

Hasilnya bergantung pada lingkunganmu.

!!! note "Perbedaan versi"
    Nama beberapa argumen berubah antar versi `transformers`. Kode di bab ini memakai `eval_strategy`. Pada versi lama
    namanya `evaluation_strategy`.

## Kelas berawalan Auto

Ada banyak arsitektur model, dan masing-masing punya kelas sendiri. Kelas `Auto` membaca konfigurasi model, lalu memilih
kelas yang tepat.

| Kelas | Isi |
| --- | --- |
| `AutoTokenizer` | tokenizer pasangan model |
| `AutoModel` | BERT tanpa *head*, keluarannya vektor |
| `AutoModelForSequenceClassification` | BERT dan classifier untuk kalimat |
| `AutoModelForTokenClassification` | BERT dan classifier untuk tiap token |
| `AutoModelForMaskedLM` | BERT dan *head* untuk menebak `[MASK]` |

Keuntungannya, mengganti model cukup dengan mengganti namanya:

```python
from transformers import AutoTokenizer

nama_model = "indolem/indobert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(nama_model)
```

`from_pretrained` mengunduh berkas saat pertama kali, lalu menyimpannya di komputer untuk pemakaian berikutnya.

## Alur yang akan ditulis

```mermaid
flowchart LR
    A["datasets<br/>muat data"] --> B["AutoTokenizer<br/>teks ke ID"]
    B --> C["AutoModelFor...<br/>muat model"]
    C --> D["Trainer<br/>latih dan evaluasi"]
```

## Ringkasan

- `transformers` dan `datasets` adalah pustaka utama.
- Model Hugging Face adalah model PyTorch biasa.
- Kelas `Auto` memilih kelas yang tepat berdasarkan nama model.
