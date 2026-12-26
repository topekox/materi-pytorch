# Model Klasifikasi

## Learning objectives

- Memuat IndoBERT dengan classifier.
- Memahami peringatan yang muncul saat memuat model.
- Melakukan satu *forward pass* dan membaca keluarannya.

## Memuat model

```python
from transformers import AutoModelForSequenceClassification

LABEL = ["negatif", "netral", "positif"]

model = AutoModelForSequenceClassification.from_pretrained(
    "indolem/indobert-base-uncased",
    num_labels=3,
    id2label={i: n for i, n in enumerate(LABEL)},
    label2id={n: i for i, n in enumerate(LABEL)},
)
```

`id2label` membuat hasil prediksi tampil sebagai "positif", bukan "LABEL_2".

## Peringatan yang wajar

Kamu akan melihat pesan bahwa sebagian bobot, misalnya `classifier.weight`, **baru diinisialisasi**. Ini wajar:

- Badan IndoBERT memakai bobot hasil pre-training.
- Classifier belum pernah ada, sehingga diisi angka acak.

Karena itu model ini **belum bisa dipakai** sebelum *fine-tuning*.

```mermaid
flowchart LR
    A["Badan IndoBERT<br/>sudah terlatih"] --> B["Classifier<br/>masih acak"] --> C["3 logit"]
```

Polanya sama dengan mengganti classifier EfficientNet pada bab *transfer learning*.

## Mencoba forward pass

```python
import torch

batch = tokenizer(["Makanannya enak", "Pelayanannya lambat"],
                  padding=True, return_tensors="pt")

model.eval()
with torch.inference_mode():
    keluaran = model(**batch)

print(keluaran.logits.shape)
```

```text title="Output"
torch.Size([2, 3])
```

Dua kalimat, masing-masing tiga logit. Nilainya sendiri belum bermakna karena classifier masih acak.

## Dari logit ke label

```python
prob = keluaran.logits.softmax(dim=-1)
kelas = prob.argmax(dim=-1)
print([model.config.id2label[i.item()] for i in kelas])
```

Penjelasan softmax ada di [Logit ke Softmax](../pytorch-classification/logit-softmax.md).

## Loss otomatis

Jika label ikut diberikan, model langsung menghitung *cross-entropy loss*:

```python
keluaran = model(**batch, labels=torch.tensor([2, 0]))
print(keluaran.loss)
```

`Trainer` memakai fasilitas ini, sehingga kita tidak perlu menulis *loss function*.

## Latihan

Apa bentuk logit untuk 16 kalimat dan 5 kelas?

??? success "Jawaban"
    `[16, 5]`.

## Ringkasan

- `AutoModelForSequenceClassification` adalah BERT ditambah classifier.
- Peringatan tentang `classifier` baru adalah hal wajar.
- Keluaran `logits` berbentuk `[jumlah kalimat, jumlah kelas]`.
