# Resep Pre-Training

## Learning objectives

- Mengenal data dan pengaturan pre-training BERT.
- Menghitung *learning rate* dengan *warmup* dan penurunan linear.
- Memahami mengapa kita jarang melakukan pre-training sendiri.

## Data

| Sumber | Ukuran |
| --- | --- |
| BooksCorpus | 800 juta kata |
| Wikipedia bahasa Inggris | 2.500 juta kata |

Dari Wikipedia hanya diambil teksnya; daftar, tabel, dan judul dibuang. Paper menekankan pentingnya korpus yang berisi
**dokumen utuh**, bukan kalimat acak, agar tersedia potongan teks panjang yang berurutan.

## Pengaturan

| Pengaturan | Nilai |
| --- | --- |
| Batch size | 256 |
| Jumlah langkah | 1.000.000 |
| Optimizer | Adam, $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$ |
| Learning rate | 1e-4 |
| Warmup | 10.000 langkah, lalu turun linear |
| Weight decay | 0,01 |
| Dropout | 0,1 |
| Panjang teks | 128 token untuk 90% langkah, 512 token untuk 10% sisanya |
| Perangkat BERT base | 4 Cloud TPU, sekitar 4 hari |
| Perangkat BERT large | 16 Cloud TPU, sekitar 4 hari |

## Mengapa dua panjang?

Teks pendek jauh lebih murah dihitung, karena *attention* tumbuh kuadratik. Sebagian besar hubungan antar-kata sudah bisa
dipelajari dari 128 token. Tahap 512 token diperlukan agar **position embedding** untuk posisi 128 ke atas ikut terlatih.

Pola ini muncul lagi pada IndoBERT dari IndoNLU: akhiran `p1` memakai 128 token, dan `p2` melanjutkannya dengan 512 token.

## Jadwal learning rate

```python
def lr_bert(langkah, puncak=1e-4, warmup=10_000, total=1_000_000):
    if langkah < warmup:
        return puncak * langkah / warmup
    return puncak * (total - langkah) / (total - warmup)

for langkah in [0, 5_000, 10_000, 505_000, 1_000_000]:
    print(f"{langkah:>9} -> {lr_bert(langkah):.1e}")
```

```text title="Output"
        0 -> 0.0e+00
     5000 -> 5.0e-05
    10000 -> 1.0e-04
   505000 -> 5.0e-05
  1000000 -> 0.0e+00
```

*Learning rate* naik selama 1% langkah pertama, lalu turun sampai nol. *Post-norm* membuat awal training peka, sehingga
*warmup* sangat membantu. Penjelasan lengkapnya ada di [Warmup](../indobert/warmup.md).

## Seberapa besar pekerjaan ini?

```python
token_pendek = 900_000 * 256 * 128
token_panjang = 100_000 * 256 * 512
total = token_pendek + token_panjang
kata = 3_300_000_000

print(f"Token diproses     : {total / 1e9:.1f} miliar")
print(f"Kalimat diproses   : {1_000_000 * 256 / 1e6:.0f} juta")
print(f"Dibanding kata data: sekitar {total / kata:.0f} kali")
```

```text title="Output"
Token diproses     : 42.6 miliar
Kalimat diproses   : 256 juta
Dibanding kata data: sekitar 13 kali
```

Perkiraan ini kasar, karena satu kata bisa menjadi beberapa token dan sebagian posisi berupa isian. Namun besarannya cukup
jelas: model melewati seluruh korpus belasan kali.

## Mengapa kita tidak melakukannya?

| | Pre-training dari nol | Fine-tuning |
| --- | --- | --- |
| Data | miliaran kata | ratusan sampai puluhan ribu contoh |
| Perangkat | banyak GPU atau TPU | satu GPU |
| Waktu | berhari-hari | menit sampai jam |
| Dilakukan | sekali, oleh satu kelompok | berkali-kali, oleh siapa saja |

Biaya besar ditanggung sekali, lalu hasilnya dipakai bersama. Inilah kekuatan *transfer learning*.

Ada jalan tengah yang disebut **domain-adaptive pre-training**: melanjutkan MLM dari model yang sudah jadi dengan teks dari
bidang atau bahasa yang dituju. Cara ini dibahas pada
[Adaptasi IndoBERT](../indobert-kaili-ledo/adaptasi-indobert.md).

## Latihan

Berapa *learning rate* pada langkah 2.500?

??? success "Jawaban"
    2.500 / 10.000 × 1e-4 = 2,5e-5, karena masih dalam masa *warmup*.

## Ringkasan

- BERT dilatih satu juta langkah dengan batch 256 pada 3,3 miliar kata.
- *Learning rate* naik selama 10.000 langkah, lalu turun linear.
- Pre-training dilakukan sekali. Kita melanjutkannya dengan *fine-tuning*.
