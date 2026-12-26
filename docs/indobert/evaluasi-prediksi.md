# Evaluasi dan Prediksi

## Learning objectives

- Membaca laporan klasifikasi.
- Memakai model untuk kalimat baru.
- Memahami batas dari nilai keyakinan.

## Membaca laporan

`classification_report` menampilkan satu baris per kelas.

| Kolom | Pertanyaan yang dijawab |
| --- | --- |
| `precision` | dari yang ditebak kelas ini, berapa bagian yang benar? |
| `recall` | dari yang sebenarnya kelas ini, berapa bagian yang ditemukan? |
| `f1-score` | keseimbangan keduanya |
| `support` | jumlah data asli kelas ini |

Urutan membacanya:

1. Lihat **macro avg** pada kolom F1.
2. Cari kelas dengan F1 terendah.
3. Bandingkan precision dan recall kelas itu. Recall rendah berarti banyak yang terlewat. Precision rendah berarti banyak
   tebakan keliru.
4. Lihat `support`. Skor dari sedikit data mudah berubah.

## Prediksi kalimat baru

```python
from transformers import pipeline

klasifikasi = pipeline("text-classification", model="indobert-sentimen")
print(klasifikasi("tempatnya nyaman dan harganya terjangkau"))
```

`pipeline` menjalankan tokenisasi, model, dan softmax sekaligus.

## Versi tanpa pipeline

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("indobert-sentimen")
model = AutoModelForSequenceClassification.from_pretrained("indobert-sentimen").eval()

batch = tokenizer("tempatnya nyaman", truncation=True, max_length=128, return_tensors="pt")
with torch.inference_mode():
    prob = model(**batch).logits.softmax(dim=-1)[0]

for i, p in enumerate(prob):
    print(model.config.id2label[i], round(p.item(), 3))
```

## Hati-hati dengan nilai keyakinan

Nilai 0,98 **bukan** jaminan benar. Model bisa sangat yakin sekaligus salah, terutama pada teks yang berbeda dari data
latihnya. Uji juga kalimat sulit:

- negasi: "tidak enak sama sekali"
- sindiran: "bagus sekali, pesanan saya datang besoknya"
- campuran: "makanannya enak tetapi tempatnya kotor"

Catat kesalahan yang berulang. Itu petunjuk data apa yang perlu ditambah.

## Ringkasan

- Mulai membaca laporan dari macro F1, lalu kelas terlemah.
- `pipeline` adalah cara termudah memakai model.
- Keyakinan tinggi tidak sama dengan benar.
