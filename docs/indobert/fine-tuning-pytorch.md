# Fine-Tuning dengan PyTorch

## Learning objectives

- Melatih IndoBERT dengan training loop PyTorch, tanpa `Trainer`.
- Membuat `DataLoader` dengan *padding* dinamis.
- Mengatur AdamW dan *warmup* sendiri.
- Memasangkan tiap baris loop dengan pengaturan di `Trainer`.

## Mengapa menulisnya sendiri?

IndoBERT adalah `nn.Module`, sama seperti model yang sudah kamu buat di bab-bab sebelumnya. Jadi, ia bisa dilatih dengan
[training loop](../pytorch-workflow/training-loop.md) yang sama:

1. *forward pass*
2. hitung *loss*
3. *backpropagation*
4. *optimizer step*
5. kosongkan gradien

`Trainer` mengerjakan kelima langkah ini di balik layar. Dengan menulisnya sendiri, kamu tahu apa yang terjadi dan bisa
mengubahnya jika perlu.

## Langkah 1: siapkan data, tokenizer, dan model

Bagian ini sama dengan [Skrip Lengkap](skrip-lengkap.md). Simpan seluruh kode di halaman ini sebagai `latih_pytorch.py`.

```python
import math
from collections import Counter

import torch
from datasets import DatasetDict, load_dataset
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding)

MODEL = "indolem/indobert-base-uncased"
LABEL = ["negatif", "netral", "positif"]
BATCH, EPOCH, LR = 16, 3, 2e-5

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

data = load_dataset("csv", data_files="ulasan.csv")["train"].class_encode_column("label")
a = data.train_test_split(test_size=0.2, seed=42, stratify_by_column="label")
b = a["test"].train_test_split(test_size=0.5, seed=42, stratify_by_column="label")
data = DatasetDict(train=a["train"], validation=b["train"], test=b["test"])

tokenizer = AutoTokenizer.from_pretrained(MODEL)
data = data.map(lambda c: tokenizer(c["text"], truncation=True, max_length=128),
                batched=True, remove_columns=["text"])

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=len(LABEL),
    id2label=dict(enumerate(LABEL)),
    label2id={n: i for i, n in enumerate(LABEL)}).to(device)
```

Ada dua perbedaan dari versi `Trainer`:

- `remove_columns=["text"]`: teks mentah dibuang, karena tidak bisa dijadikan tensor.
- `.to(device)`: model dipindahkan ke GPU oleh kita sendiri.

## Langkah 2: DataLoader

```python
collate = DataCollatorWithPadding(tokenizer)

train_dl = DataLoader(data["train"], batch_size=BATCH, shuffle=True, collate_fn=collate)
val_dl = DataLoader(data["validation"], batch_size=32, collate_fn=collate)
test_dl = DataLoader(data["test"], batch_size=32, collate_fn=collate)
```

`DataLoader` mengambil 16 contoh, lalu menyerahkannya ke **`collate_fn`** untuk digabung menjadi satu batch. Pada gambar,
penggabungan bawaan sudah cukup karena ukurannya sama. Kalimat berbeda panjang, sehingga kita memakai
`DataCollatorWithPadding`, yang menambahkan `[PAD]` sampai kalimat terpanjang di batch itu.

Ia juga mengganti nama kolom `label` menjadi `labels`. Lihat isi satu batch:

```python
batch = next(iter(train_dl))
print({k: v.shape for k, v in batch.items()})
```

Bentuk `input_ids` adalah `[16, panjang kalimat terpanjang]`, sedangkan `labels` adalah `[16]`.

## Langkah 3: loss dan optimizer

```python
jumlah = Counter(data["train"]["label"])
bobot = torch.tensor([len(data["train"]) / (len(LABEL) * jumlah[c]) for c in range(len(LABEL))])

loss_fn = nn.CrossEntropyLoss(weight=bobot.to(device))
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
```

Bobot kelas cukup diberikan ke `nn.CrossEntropyLoss`. Kita tidak perlu membuat kelas turunan seperti pada `Trainer`.

## Langkah 4: jadwal warmup

*Scheduler* `LambdaLR` mengalikan *learning rate* dengan sebuah **faktor** pada setiap langkah. Kita tulis dulu fungsi
faktornya: naik dari 0 ke 1 selama *warmup*, lalu turun kembali ke 0.

Untuk 72 data latih, batch 16, dan 3 epoch, ada 5 × 3 = 15 langkah dan *warmup* 2 langkah.

```python
def faktor(langkah, total=15, warmup=2):
    if langkah < warmup:
        return langkah / warmup
    return max(0.0, (total - langkah) / (total - warmup))

print([round(faktor(s), 2) for s in [0, 1, 2, 8, 14, 15]])
```

```text title="Output"
[0.0, 0.5, 1.0, 0.54, 0.08, 0.0]
```

Lalu pasang pada optimizer dengan angka dari data kita:

```python
total = len(train_dl) * EPOCH
warmup = max(1, round(0.1 * total))
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda langkah: faktor(langkah, total, warmup))
```

`len(train_dl)` adalah jumlah batch per epoch. Berbeda dari `scheduler` yang dipanggil tiap epoch, yang ini dipanggil
**setiap batch**.

## Langkah 5: fungsi train dan evaluasi

```python
def train_step():
    model.train()
    total_loss = 0
    for batch in train_dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        target = batch.pop("labels")

        logits = model(**batch).logits                              # 1. forward pass
        loss = loss_fn(logits, target)                              # 2. loss
        loss.backward()                                             # 3. backpropagation
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)     # batasi gradien
        optimizer.step()                                            # 4. perbarui bobot
        scheduler.step()                                            #    perbarui learning rate
        optimizer.zero_grad()                                       # 5. kosongkan gradien

        total_loss += loss.item()
    return total_loss / len(train_dl)


def evaluasi(dataloader):
    model.eval()
    total_loss, prediksi, asli = 0, [], []
    with torch.inference_mode():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            target = batch.pop("labels")
            logits = model(**batch).logits
            total_loss += loss_fn(logits, target).item()
            prediksi += logits.argmax(dim=-1).tolist()
            asli += target.tolist()
    f1 = f1_score(asli, prediksi, average="macro", zero_division=0)
    return total_loss / len(dataloader), f1
```

Dua hal yang mungkin baru:

- **`model(**batch).logits`**: model Hugging Face mengembalikan sebuah objek, bukan tensor langsung. Logitnya diambil lewat
  `.logits`.
- **`clip_grad_norm_`**: jika gradien terlalu besar, ukurannya dikecilkan sampai batas 1,0. Ini menjaga training tetap
  stabil.

## Langkah 6: jalankan

```python
f1_terbaik = -1
for epoch in range(EPOCH):
    train_loss = train_step()
    val_loss, val_f1 = evaluasi(val_dl)
    print(f"epoch {epoch + 1} | train loss {train_loss:.4f} | "
          f"val loss {val_loss:.4f} | val macro F1 {val_f1:.4f}")

    if val_f1 > f1_terbaik:                       # simpan hanya yang terbaik
        f1_terbaik = val_f1
        model.save_pretrained("indobert-sentimen")
        tokenizer.save_pretrained("indobert-sentimen")

# muat kembali model terbaik, lalu nilai sekali pada data uji
model = AutoModelForSequenceClassification.from_pretrained("indobert-sentimen").to(device)
test_loss, test_f1 = evaluasi(test_dl)
print(f"test loss {test_loss:.4f} | test macro F1 {test_f1:.4f}")
```

Nilainya bergantung pada data dan perangkat. Dengan `ulasan.csv` tiruan, skor hanya menunjukkan bahwa kodenya berjalan.

## Pasangan loop dan Trainer

| Loop PyTorch | `Trainer` |
| --- | --- |
| `.to(device)` | otomatis |
| `DataLoader(..., batch_size=16)` | `per_device_train_batch_size=16` |
| `collate_fn=collate` | `data_collator=...` |
| `for epoch in range(3)` | `num_train_epochs=3` |
| `AdamW(lr=2e-5, weight_decay=0.01)` | `learning_rate=2e-5`, `weight_decay=0.01` |
| `LambdaLR` dan `scheduler.step()` | `warmup_steps=...` |
| `CrossEntropyLoss(weight=...)` | mengganti `compute_loss` |
| `clip_grad_norm_(..., 1.0)` | `max_grad_norm=1.0` (bawaan) |
| `evaluasi(val_dl)` | `eval_strategy="epoch"` dan `compute_metrics` |
| simpan jika F1 naik | `load_best_model_at_end=True` |

!!! note "Hasilnya bisa sedikit berbeda"
    Urutan acak data dan rincian kecil tidak persis sama. Contohnya, `Trainer` tidak menerapkan *weight decay* pada bias
    dan *layer normalization*, sedangkan kode di atas menerapkannya pada semua parameter.

## Kapan memakai yang mana?

| Pilih | Jika |
| --- | --- |
| Loop PyTorch | sedang belajar, atau butuh alur yang tidak biasa |
| `Trainer` | ingin ringkas, atau butuh fitur siap pakai seperti pencatatan dan *checkpoint* |

## Latihan

1. Apa yang terjadi jika `optimizer.zero_grad()` dihapus?
2. Cetak `scheduler.get_last_lr()` pada setiap batch. Apakah polanya naik lalu turun?
3. Bekukan `model.base_model`, lalu bandingkan macro F1 validasi dan waktu training-nya.

??? success "Jawaban nomor 1"
    Gradien dari batch sebelumnya ikut terjumlah, sehingga arah pembaruan bobot menjadi keliru.

## Ringkasan

- IndoBERT dilatih dengan lima langkah yang sama seperti model PyTorch lain.
- Yang khas untuk teks adalah `collate_fn` untuk *padding*, dan yang khas untuk *fine-tuning* adalah *warmup* per batch.
- `Trainer` adalah versi jadi dari loop ini.
