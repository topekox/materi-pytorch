# Adaptasi IndoBERT

## Learning objectives

- Melanjutkan *pre-training* IndoBERT dengan korpus Ledo.
- Menyimpan model hasil adaptasi.

## Yang terjadi

Bobot IndoBERT tidak diulang dari nol. Ia dilanjutkan belajar dengan [MLM](masked-language-modeling.md) pada teks Ledo.
Tokenizer tetap sama.

## Kode adaptasi.py

```python
import math
from datasets import load_dataset
from transformers import (AutoModelForMaskedLM, AutoTokenizer,
                          DataCollatorForLanguageModeling, Trainer,
                          TrainingArguments, set_seed)

set_seed(42)
dasar = "indolem/indobert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(dasar)
model = AutoModelForMaskedLM.from_pretrained(dasar)

data = load_dataset("text", data_files={"train": "ledo_train.txt",
                                        "validation": "ledo_val.txt"})
data = data.map(lambda b: tokenizer(b["text"], truncation=True, max_length=128),
                batched=True, remove_columns=["text"])

args = TrainingArguments(
    output_dir="hasil/adaptasi", num_train_epochs=5,
    per_device_train_batch_size=16, learning_rate=2e-5, weight_decay=0.01,
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
    load_best_model_at_end=True, report_to="none")

trainer = Trainer(
    model=model, args=args,
    train_dataset=data["train"], eval_dataset=data["validation"],
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm_probability=0.15))

sebelum = trainer.evaluate()["eval_loss"]
trainer.train()
sesudah = trainer.evaluate()["eval_loss"]
print("Perplexity sebelum:", math.exp(sebelum))
print("Perplexity sesudah:", math.exp(sesudah))

trainer.save_model("model/indobert-ledo")
tokenizer.save_pretrained("model/indobert-ledo")
```

Token yang di-*mask* dipilih acak, sehingga nilai *loss* bisa sedikit berbeda antar evaluasi.

## Membaca hasil

- *Loss* latih dan validasi turun: model belajar.
- *Loss* latih turun tetapi validasi naik: **overfitting**. Kurangi epoch atau tambah teks. Lihat
  [Kurva Loss](../pytorch-transfer-learning/kurva-loss.md).

Jika muncul peringatan bahwa bobot `cls.predictions` baru diinisialisasi, angka "sebelum" tidak bisa dipakai sebagai
pembanding.

## Ringkasan

- Adaptasi adalah MLM lanjutan pada teks Ledo.
- Hasilnya disimpan di `model/indobert-ledo` untuk model B.
