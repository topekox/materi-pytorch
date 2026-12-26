# Baseline

## Learning objectives

- Menjalankan model A: *fine-tuning* IndoBERT secara langsung.
- Menyiapkan satu skrip yang juga dipakai model B.

## Skrip latih.py

Simpan kode berikut sebagai `latih.py`. Fungsi `jalankan` menerima nama atau folder model awal, sehingga model A dan B
diperlakukan sama.

```python
import pandas as pd
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

LABEL = ["negatif", "netral", "positif"]

def hitung_metrik(hasil):
    logits, y = hasil
    p = logits.argmax(axis=-1)
    presisi, recall, f1, _ = precision_recall_fscore_support(
        y, p, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, p), "precision": presisi,
            "recall": recall, "f1": f1}

def jalankan(model_awal, nama, seed=42):
    set_seed(seed)   # sebelum model dibuat, karena classifier diisi acak
    tokenizer = AutoTokenizer.from_pretrained(model_awal)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_awal, num_labels=len(LABEL),
        id2label=dict(enumerate(LABEL)),
        label2id={n: i for i, n in enumerate(LABEL)})

    data = load_dataset("csv", data_files={
        "train": "ledo_label_train.csv",
        "validation": "ledo_label_val.csv",
        "test": "ledo_label_test.csv"})
    data = data.map(lambda b: tokenizer(b["text"], truncation=True, max_length=128),
                    batched=True)

    args = TrainingArguments(
        output_dir=f"hasil/{nama}-{seed}", learning_rate=2e-5,
        per_device_train_batch_size=16, per_device_eval_batch_size=32,
        num_train_epochs=5, weight_decay=0.01, warmup_steps=50,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1",
        seed=seed, report_to="none")

    trainer = Trainer(model=model, args=args,
                      train_dataset=data["train"], eval_dataset=data["validation"],
                      data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=hitung_metrik)
    trainer.train()

    keluaran = trainer.predict(data["test"])
    tabel = pd.DataFrame({"text": data["test"]["text"],
                          "label": keluaran.label_ids,
                          "prediksi": keluaran.predictions.argmax(axis=-1)})
    tabel.to_csv(f"hasil/{nama}-{seed}-prediksi.csv", index=False)

    trainer.save_model(f"model/{nama}-{seed}")
    tokenizer.save_pretrained(f"model/{nama}-{seed}")
    return keluaran.metrics
```

## Menjalankan model A

```python
from latih import jalankan

for seed in [1, 2, 3]:
    print(jalankan("indolem/indobert-base-uncased", "model-a", seed))
```

Hasilnya bergantung pada data dan perangkat, jadi tidak dicantumkan di sini.

!!! warning "Data uji"
    Atur hyperparameter hanya dengan data **validasi**. Jangan mengubah pengaturan setelah melihat hasil uji.

## Ringkasan

- Model A adalah IndoBERT yang langsung dilatih pada data sentimen Ledo.
- Skrip yang sama dipakai untuk model B agar adil.
