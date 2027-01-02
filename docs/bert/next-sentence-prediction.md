# Next Sentence Prediction

## Learning objectives

- Memahami tugas NSP dan tujuannya.
- Membuat pasangan kalimat untuk NSP.
- Mengetahui mengapa banyak model sesudahnya meninggalkan NSP.

## Tugasnya

MLM mengajarkan hubungan **antar-kata**. Sebagian tugas memerlukan hubungan **antar-kalimat**, misalnya menentukan apakah
sebuah paragraf menjawab pertanyaan. Untuk itu BERT dilatih dengan tugas kedua: diberi kalimat A dan B, tebak apakah B memang
lanjutan A.

![Dua contoh NSP: kalimat berurutan dan kalimat acak](../assets/images/bert-nsp.svg)

- **IsNext** (50%): kalimat B benar-benar mengikuti A.
- **NotNext** (50%): kalimat B diambil acak dari korpus.

"Kalimat" di sini berarti potongan teks berurutan, yang bisa lebih panjang dari satu kalimat.

## Membuat datanya

```python
import random

dokumen = [
    ["ibu pergi ke pasar", "ia membeli ikan", "ikan itu dimasak"],
    ["planet itu sangat dingin", "suhunya jauh di bawah nol"],
]

def buat_pasangan(dokumen, rng):
    hasil = []
    for d, isi in enumerate(dokumen):
        for i in range(len(isi) - 1):
            if rng.random() < 0.5:
                hasil.append((isi[i], isi[i + 1], "IsNext"))
            else:
                lain = rng.choice([x for j, x in enumerate(dokumen) if j != d])
                hasil.append((isi[i], rng.choice(lain), "NotNext"))
    return hasil

for a, b, label in buat_pasangan(dokumen, random.Random(1)):
    print(f"{label:8} {a} | {b}")
```

```text title="Output"
IsNext   ibu pergi ke pasar | ia membeli ikan
NotNext  ia membeli ikan | suhunya jauh di bawah nol
IsNext   planet itu sangat dingin | suhunya jauh di bawah nol
```

Kalimat acak diambil dari dokumen **lain**. Jika diambil dari dokumen yang sama, bisa saja yang terambil justru lanjutannya,
sehingga labelnya salah.

## Kepala NSP

Keputusannya berlaku untuk pasangan, bukan per token, sehingga yang dipakai adalah vektor ringkasan dari `[CLS]`:

```python
kepala_nsp = nn.Linear(768, 2)

ringkasan = torch.rand(4, 768)          # keluaran pooler untuk 4 pasangan
print(kepala_nsp(ringkasan).shape)
```

```text title="Output"
torch.Size([4, 2])
```

Hanya 1.538 parameter. NSP adalah satu-satunya alasan pooler ikut terlatih selama pre-training, karena MLM tidak memakai
pooler sama sekali.

## Seberapa berguna?

Model akhirnya mencapai akurasi 97% sampai 98% pada NSP. Paper menguji pengaruhnya dengan melatih BERT base tanpa NSP
(Table 5, data pengembangan):

| Model | QNLI | MNLI | MRPC | SQuAD (F1) |
| --- | --- | --- | --- | --- |
| BERT base | 88,4 | 84,4 | 86,7 | 88,5 |
| Tanpa NSP | 84,9 | 83,9 | 86,5 | 87,9 |

QNLI, yaitu tugas mencocokkan pertanyaan dengan kalimat jawabannya, turun paling banyak.

## Mengapa kemudian ditinggalkan?

Penelitian berikutnya mempertanyakannya. Akurasi 97% menandakan tugasnya **terlalu mudah**: kalimat dari dokumen lain biasanya
berbeda **topik**, sehingga model cukup membandingkan topik tanpa memahami urutan.

| Model | Pilihan |
| --- | --- |
| RoBERTa | NSP dihapus |
| ALBERT | diganti *sentence-order prediction*: kedua kalimat berurutan, tetapi kadang ditukar |
| IndoBERT (IndoLEM) | NSP tidak dipakai |

Hasil yang tampak bertentangan ini wajar. Data, lama training, dan cara menyusun inputnya berbeda. Pelajarannya: kesimpulan
satu percobaan berlaku untuk pengaturan percobaan itu.

!!! warning "Akibatnya untuk pooler"
    Pada model yang dilatih tanpa NSP, pooler tidak ikut terlatih saat pre-training. `pooler_output` baru berguna setelah
    *fine-tuning*.

## Latihan

Pada *sentence-order prediction*, kedua kalimat selalu berasal dari dokumen yang sama. Mengapa ini lebih sulit?

??? success "Jawaban"
    Topiknya sama, sehingga tidak bisa dijadikan petunjuk. Model harus memahami urutan kejadian atau penalaran di antara
    kedua kalimat.

## Ringkasan

- NSP menebak apakah dua potongan teks berurutan, memakai vektor `[CLS]`.
- Di paper BERT, NSP membantu, terutama pada QNLI.
- RoBERTa dan beberapa model lain menghapusnya karena tugasnya terlalu mudah.
