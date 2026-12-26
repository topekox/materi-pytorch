# Skrip Lengkap

## Learning objectives

- Menggabungkan semua bagian menjadi satu program.
- Menghubungkan tiap bagian kode dengan konsepnya.
- Menjalankan *fine-tuning* IndoBERT.

## Persiapan

Siapkan `ulasan.csv` dari sub-bab [Library datasets](library-datasets.md), lalu simpan kode berikut sebagai `latih.py`.
Notebook dengan GPU disarankan.

```python
import math
from collections import Counter

import torch
from datasets import DatasetDict, load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.nn.functional import cross_entropy
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

# 1. Pengaturan
MODEL = "indolem/indobert-base-uncased"
LABEL = ["negatif", "netral", "positif"]
BATCH, EPOCH, LR = 16, 3, 2e-5
set_seed(42)

# 2. Data
data = load_dataset("csv", data_files="ulasan.csv")["train"].class_encode_column("label")
a = data.train_test_split(test_size=0.2, seed=42, stratify_by_column="label")
b = a["test"].train_test_split(test_size=0.5, seed=42, stratify_by_column="label")
data = DatasetDict(train=a["train"], validation=b["train"], test=b["test"])

# 3. Tokenisasi: truncation di sini, padding nanti per batch
tokenizer = AutoTokenizer.from_pretrained(MODEL)
data = data.map(lambda c: tokenizer(c["text"], truncation=True, max_length=128), batched=True)

# 4. Model: badan IndoBERT dan classifier baru
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=len(LABEL),
    id2label=dict(enumerate(LABEL)),
    label2id={n: i for i, n in enumerate(LABEL)})

# 5. Bobot kelas dari data latih
jumlah = Counter(data["train"]["label"])
bobot = torch.tensor([len(data["train"]) / (len(LABEL) * jumlah[c]) for c in range(len(LABEL))])

class TrainerBerbobot(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        target = inputs.pop("labels")
        keluaran = model(**inputs)
        w = bobot.to(keluaran.logits.device, keluaran.logits.dtype)
        loss = cross_entropy(keluaran.logits, target, weight=w)
        return (loss, keluaran) if return_outputs else loss

# 6. Metrik
def hitung_metrik(hasil):
    logits, y = hasil
    p = logits.argmax(axis=-1)
    return {"accuracy": accuracy_score(y, p), "f1": f1_score(y, p, average="macro")}

# 7. Training: AdamW bawaan, warmup 10%
total = math.ceil(len(data["train"]) / BATCH) * EPOCH
args = TrainingArguments(
    output_dir="hasil", num_train_epochs=EPOCH,
    per_device_train_batch_size=BATCH, per_device_eval_batch_size=32,
    learning_rate=LR, weight_decay=0.01, warmup_steps=max(1, round(0.1 * total)),
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="f1",
    seed=42, report_to="none")

trainer = TrainerBerbobot(
    model=model, args=args,
    train_dataset=data["train"], eval_dataset=data["validation"],
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=hitung_metrik)
trainer.train()

# 8. Penilaian akhir pada data uji
uji = trainer.predict(data["test"])
print(classification_report(uji.label_ids, uji.predictions.argmax(axis=-1),
                            labels=[0, 1, 2], target_names=LABEL, zero_division=0))

# 9. Simpan
trainer.save_model("indobert-sentimen")
tokenizer.save_pretrained("indobert-sentimen")
```

## Peta kode dan konsep

| Bagian | Konsep |
| --- | --- |
| 3 | [WordPiece](wordpiece.md), [Truncation](truncation.md) |
| 4 | [Model Klasifikasi](model-klasifikasi.md), [Token CLS dan SEP](cls-sep.md) |
| 5 | [Kelas Tidak Seimbang](kelas-tidak-seimbang.md) |
| 7 | [Learning Rate](learning-rate.md), [AdamW](adamw.md), [Warmup](warmup.md) |
| `DataCollatorWithPadding` | [Padding](padding.md), [Attention Mask](attention-mask.md) |

## Tentang hasilnya

Skornya bergantung pada data dan lingkungan, jadi tidak dicantumkan. Dengan `ulasan.csv` tiruan, skor berapa pun hanya
menunjukkan bahwa **kodenya berjalan**. Gunakan data nyata sebelum menarik kesimpulan tentang mutu model.

## Ringkasan

- Seluruh alur muat dalam satu berkas.
- Data validasi dipakai untuk memilih epoch terbaik, data uji hanya sekali di akhir.
- Model dan tokenizer disimpan di folder yang sama.
