# Mengisi Kata Kosong

## Learning objectives

- Memakai kepala MLM untuk menebak kata.
- Menulis langkahnya tanpa `pipeline`.
- Mengenali bias yang ikut dipelajari model.

## Cara singkat

```python
from transformers import pipeline

isi = pipeline("fill-mask", model="bert-base-uncased")
for h in isi("The man worked as a [MASK]."):
    print(f"{h['token_str']:12} {h['score']:.3f}")
```

Halaman resmi model ini mencantumkan hasil berikut. Angkanya bisa sedikit berbeda di lingkunganmu.

| Tebakan | Skor |
| --- | --- |
| carpenter | 0,097 |
| waiter | 0,052 |
| barber | 0,050 |
| mechanic | 0,038 |
| salesman | 0,038 |

Semuanya masuk akal secara tata bahasa. Skor tertingginya kurang dari 10%, karena memang banyak pekerjaan yang mungkin. Skor
rendah di sini bukan berarti modelnya buruk.

## Tanpa pipeline

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

nama = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(nama)
model = AutoModelForMaskedLM.from_pretrained(nama).eval()

batch = tokenizer("The capital of France is [MASK].", return_tensors="pt")
posisi = (batch["input_ids"][0] == tokenizer.mask_token_id).nonzero()[0].item()

with torch.inference_mode():
    logit = model(**batch).logits                # [1, L, 30522]

peluang = logit[0, posisi].softmax(dim=-1)
nilai, ids = peluang.topk(5)
for p, i in zip(nilai.tolist(), ids.tolist()):
    print(f"{tokenizer.decode([i]):12} {p:.3f}")
```

Empat langkahnya sama dengan fungsi `tebak` di [Melatih BERT Mini](bert-mini.md): cari posisi `[MASK]`, jalankan model, softmax
pada posisi itu, lalu ambil yang terbesar.

## Melihat pengaruh konteks

Jalankan kedua kalimat ini dan bandingkan tebakannya:

```python
for teks in ["He drank a cup of hot [MASK].",
             "He drank a glass of cold [MASK]."]:
    print(teks, [h["token_str"] for h in isi(teks)])
```

Hanya dua kata yang berubah, tetapi daftar tebakannya akan bergeser. Coba juga pindahkan petunjuk ke **kanan** `[MASK]`, misalnya
"The [MASK] barked all night." Petunjuk terkuatnya adalah "barked", yang tidak akan terlihat oleh model kiri ke kanan.

## Bias ikut dipelajari

Ganti "man" dengan "woman" pada contoh pertama. Halaman resmi model mencatat tebakan teratasnya berubah menjadi **nurse**,
dengan skor 0,220.

Kalimatnya sama, hanya kata gendernya yang berbeda. Model tidak dirancang untuk membedakannya. Ia meniru pola yang ada di data
latih. Pembuat modelnya juga memperingatkan bahwa bias ini **terbawa ke semua model hasil *fine-tuning***.

!!! warning "Sebelum dipakai untuk keputusan tentang orang"
    Uji model dengan kalimat yang hanya berbeda pada nama, gender, suku, atau agama. Jika hasilnya berubah tanpa alasan
    yang sah, jangan dipakai untuk menyeleksi pelamar, menilai kredit, atau keputusan serupa.

## MLM sebagai alat periksa

Mengisi kata kosong jarang menjadi produk akhir, tetapi berguna untuk memeriksa apakah sebuah model mengenal bahasamu. Sebelum
melatih IndoBERT, coba dulu:

```python
isi_id = pipeline("fill-mask", model="indolem/indobert-base-uncased")
for h in isi_id("Setiap pagi ayah minum secangkir [MASK] panas."):
    print(h["token_str"], round(h["score"], 3))
```

Jika tebakannya masuk akal, model mengenal bahasa pada bidang itu. Jika tidak, pertimbangkan adaptasi dengan MLM lebih dulu.

## Latihan

Mengapa hasil `[MASK]` yang berada di akhir kalimat tanpa titik sering berupa tanda baca?

??? success "Jawaban"
    Di data latih, kalimat hampir selalu berakhir dengan tanda baca. Jika titiknya tidak ada, tebakan paling mungkin untuk
    posisi terakhir memang titik. Tambahkan titik setelah `[MASK]` agar model menebak kata.

## Ringkasan

- Kepala MLM dapat dipakai langsung untuk menebak kata dari dua arah.
- Skor rendah bisa berarti banyak jawaban yang sama-sama masuk akal.
- Model meniru bias di data latihnya, dan bias itu terbawa saat *fine-tuning*.
