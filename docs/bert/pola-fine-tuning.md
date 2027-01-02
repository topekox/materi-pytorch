# Pola Fine-Tuning

## Learning objectives

- Mengenal empat bentuk tugas yang bisa dikerjakan BERT.
- Menentukan keluaran BERT mana yang dipakai untuk tiap tugas.
- Mengetahui pengaturan *fine-tuning* dari paper.

## Badan tetap, kepala diganti

*Fine-tuning* adalah melatih lagi model yang sudah terlatih agar cocok untuk satu tugas khusus. Penjelasan dasarnya ada di
[Apa itu Fine-Tuning](../indobert/apa-itu-fine-tuning.md).

Setelah pre-training, kepala MLM dan NSP dilepas. Badan BERT dipertahankan, lalu diberi kepala baru yang kecil sesuai tugas.
Setelah itu **seluruh** model dilatih lagi dengan data berlabel.

![Satu badan BERT dengan empat kepala untuk empat jenis tugas](../assets/images/bert-fine-tuning.svg)

| Tugas | Input | Keluaran yang dipakai | Kepala baru |
| --- | --- | --- | --- |
| Klasifikasi satu kalimat | `[CLS] A [SEP]` | vektor `[CLS]` | Linear 768 → jumlah kelas |
| Klasifikasi pasangan | `[CLS] A [SEP] B [SEP]` | vektor `[CLS]` | Linear 768 → jumlah kelas |
| Label tiap token | `[CLS] A [SEP]` | vektor setiap token | Linear 768 → jumlah label |
| Tanya jawab | `[CLS] tanya [SEP] paragraf [SEP]` | vektor setiap token | Linear 768 → 2 (awal, akhir) |

Sebelum BERT, tugas seperti ini biasanya memerlukan arsitektur yang dirancang khusus. Dengan BERT, perbedaannya hanya satu
layer linear.

## Kepalanya sangat kecil

```python
H = 768
badan = 109_482_240

for tugas, kelas in [("sentimen, 3 kelas", 3), ("NER, 7 label", 7), ("tanya jawab", 2)]:
    kepala = H * kelas + kelas
    print(f"{tugas:18} {kepala:5} parameter baru ({kepala / badan * 100:.4f}% dari badan)")
```

```text title="Output"
sentimen, 3 kelas   2307 parameter baru (0.0021% dari badan)
NER, 7 label        5383 parameter baru (0.0049% dari badan)
tanya jawab         1538 parameter baru (0.0014% dari badan)
```

Hampir seluruh model sudah terlatih. Karena itulah beberapa ratus sampai beberapa ribu contoh berlabel sering kali sudah
memberi hasil yang berguna.

## Memilih bentuk tugas

Tanyakan dua hal: **berapa teks yang masuk**, dan **keputusannya untuk apa**?

```mermaid
flowchart TD
    A{"Keputusan<br/>untuk apa?"} -->|"seluruh teks"| B{"Berapa teks?"}
    A -->|"tiap kata"| C["Label tiap token"]
    A -->|"potongan teks<br/>di dalam paragraf"| D["Tanya jawab"]
    B -->|"satu"| E["Klasifikasi kalimat"]
    B -->|"dua"| F["Klasifikasi pasangan"]
```

| Kebutuhan | Bentuk |
| --- | --- |
| Menandai komentar kasar | klasifikasi kalimat |
| Memeriksa apakah dua pertanyaan sama maksudnya | klasifikasi pasangan |
| Mengambil nama orang dan tempat dari berita | label tiap token |
| Mencari tanggal kejadian di dalam laporan | tanya jawab |

## Pengaturan dari paper

| Pengaturan | Nilai yang dicoba |
| --- | --- |
| Batch size | 16, 32 |
| Learning rate | 5e-5, 3e-5, 2e-5 |
| Epoch | 2, 3, 4 |
| Dropout | 0,1, sama seperti pre-training |

Bandingkan *learning rate*-nya dengan pre-training, yaitu 1e-4. Nilai yang lebih kecil menjaga agar pengetahuan lama tidak
tertimpa. Jika terlalu besar, model bisa kehilangan kemampuan hasil pre-training. Peristiwa ini disebut *catastrophic
forgetting*. Pembahasan lengkapnya ada di [Learning Rate](../indobert/learning-rate.md).

## Latihan

Kamu ingin memeriksa apakah sebuah judul berita sesuai dengan isinya. Bentuk tugas apa yang dipakai?

??? success "Jawaban"
    Klasifikasi pasangan: judul sebagai kalimat A, isi sebagai kalimat B, dengan dua kelas (sesuai dan tidak sesuai).
    Isi yang panjang perlu dipotong agar totalnya tidak melebihi 512 token.

## Ringkasan

- *Fine-tuning* mengganti kepala dan melatih ulang seluruh model dengan langkah kecil.
- Vektor `[CLS]` untuk keputusan per teks, vektor tiap token untuk keputusan per kata.
- Kepala barunya hanya ribuan parameter.
