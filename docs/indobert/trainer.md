# Trainer

## Learning objectives

- Memahami apa yang dikerjakan `Trainer`.
- Mengatur `TrainingArguments`.
- Menulis fungsi metrik.

## Training loop yang sudah jadi

Kamu pernah menulis loop seperti ini:

```python
for batch in dataloader:
    loss = model(**batch).loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

`Trainer` menjalankan loop yang sama, ditambah evaluasi, penyimpanan, pencatatan, dan pemindahan data ke GPU. Kalau kamu
belum nyaman dengan loop di atas, ulangi dulu [Training Loop](../pytorch-workflow/training-loop.md).

## Empat bahan

| Bahan | Isi |
| --- | --- |
| Model | IndoBERT dan classifier |
| Data | data latih dan validasi yang sudah ditokenisasi |
| `TrainingArguments` | pengaturan training |
| `compute_metrics` | fungsi penghitung metrik |

## TrainingArguments

```python
from transformers import TrainingArguments

args = TrainingArguments(
    output_dir="hasil",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",            # evaluasi tiap akhir epoch
    save_strategy="epoch",            # simpan tiap akhir epoch
    load_best_model_at_end=True,      # kembali ke epoch terbaik
    metric_for_best_model="f1",
    report_to="none",
)
```

`load_best_model_at_end` memerlukan `eval_strategy` dan `save_strategy` yang sama.

## Fungsi metrik

`Trainer` memberikan logit dan label asli. Kita ubah logit menjadi kelas, lalu hitung nilainya.

```python
from sklearn.metrics import accuracy_score, f1_score

def hitung_metrik(hasil):
    logits, label = hasil
    prediksi = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(label, prediksi),
        "f1": f1_score(label, prediksi, average="macro"),
    }
```

`average="macro"` memberi bobot sama untuk tiap kelas. Alasannya dibahas di
[Kelas Tidak Seimbang](kelas-tidak-seimbang.md).

## Menyatukan

```python
from transformers import DataCollatorWithPadding, Trainer

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=data_token["train"],
    eval_dataset=data_token["validation"],
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=hitung_metrik,
)

trainer.train()
```

Jangan jalankan dulu untuk hasil akhir. Bagian berikutnya menjelaskan arti pengaturannya, lalu semuanya digabung di
[Skrip Lengkap](skrip-lengkap.md).

## Kapan menulis loop sendiri?

`Trainer` cukup untuk kebanyakan *fine-tuning*. Loop manual lebih cocok jika kamu memerlukan alur yang tidak biasa atau
sedang belajar cara kerjanya. Contohnya ada di [Fine-Tuning dengan PyTorch](fine-tuning-pytorch.md).

## Ringkasan

- `Trainer` adalah training loop yang sudah jadi.
- `TrainingArguments` menyimpan semua pengaturan.
- `compute_metrics` menerima logit dan label, lalu mengembalikan nilai metrik.
