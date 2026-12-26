# Hugging Face

## Learning objectives

- Menyiapkan lingkungan kerja.
- Mengenal pustaka dan kelas yang dipakai.

## Lingkungan

Gunakan *virtual environment* terpisah, atau notebook dengan GPU.

```bash
pip install torch transformers datasets accelerate scikit-learn pandas
```

Model diunduh dari Hugging Face saat pertama kali dipakai, jadi perlu koneksi internet.

## Peta kelas

| Kelas | Kegunaan |
| --- | --- |
| `AutoTokenizer` | tokenizer yang sesuai dengan model |
| `AutoModelForMaskedLM` | adaptasi dengan MLM |
| `AutoModelForSequenceClassification` | klasifikasi teks |
| `AutoModelForTokenClassification` | klasifikasi token (NER) |
| `TrainingArguments` | pengaturan training |
| `Trainer` | menjalankan training dan evaluasi |

## Memuat data

```python
from datasets import load_dataset

data = load_dataset("csv", data_files={
    "train": "ledo_label_train.csv",
    "validation": "ledo_label_val.csv",
    "test": "ledo_label_test.csv",
})
print(data)
```

## Trainer dan training loop

`Trainer` mengerjakan *forward pass*, *loss*, *backpropagation*, dan *optimizer step* seperti pada
[Training Loop](../pytorch-workflow/training-loop.md). Pahami dulu loop manual itu agar tahu apa yang terjadi di dalamnya.

## Mencoba menebak kata

```python
from transformers import pipeline

isi = pipeline("fill-mask", model="indolem/indobert-base-uncased")
for hasil in isi("saya minum [MASK] setiap pagi"):
    print(hasil["token_str"], hasil["score"])
```

Jika muncul peringatan bahwa bobot `cls.predictions` baru diinisialisasi, tebakannya tidak bermakna.

## Ringkasan

- `datasets` memuat data, `transformers` menyediakan tokenizer, model, dan `Trainer`.
- Pilih kelas model sesuai tugasnya.
