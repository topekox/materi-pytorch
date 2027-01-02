# Feature Extraction

## Learning objectives

- Membedakan *feature extraction* dan *fine-tuning* pada BERT.
- Membekukan sebagian atau seluruh encoder.
- Memilih lapisan yang dijadikan fitur.

## Dua cara memakai BERT

Keduanya sudah kamu kenal dari [Jenis Transfer Learning](../pytorch-transfer-learning/jenis-transfer-learning.md):

| | Feature extraction | Fine-tuning |
| --- | --- | --- |
| Badan BERT | dibekukan | ikut dilatih |
| Yang dilatih | kepala saja | semuanya |
| Kebutuhan memori | kecil | besar |
| Kecepatan | cepat, vektornya bisa disimpan | setiap epoch menghitung ulang |
| Hasil | biasanya lebih rendah | biasanya lebih tinggi |
| Cocok jika | perangkat terbatas atau data sangat sedikit | tersedia GPU dan data memadai |

## Membekukan

```python
def bekukan(model, sampai_lapisan):
    """Bekukan embedding dan sejumlah encoder pertama."""
    for p in model.bert.embedding.parameters():
        p.requires_grad = False
    for lapisan in model.bert.encoder[:sampai_lapisan]:
        for p in lapisan.parameters():
            p.requires_grad = False

def yang_dilatih(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

for n in [0, 6, 12]:
    model = BERTKlasifikasi(ModelBERT(KonfigBERT()), jumlah_kelas=3)
    bekukan(model, n)
    print(n, "encoder dibekukan:", yang_dilatih(model))
```

```text title="Output"
0 encoder dibekukan: 85647363
6 encoder dibekukan: 43120131
12 encoder dibekukan: 592899
```

Pada baris terakhir, yang tersisa adalah pooler (590.592) dan kepala (2.307). Membekukan sebagian adalah jalan tengah:
lapisan awal yang lebih umum dipertahankan, lapisan akhir disesuaikan dengan tugas.

!!! warning "Dropout tetap aktif"
    `requires_grad = False` tidak mematikan dropout. Jika badan BERT dipakai sebagai pengekstrak fitur, panggil
    `model.bert.eval()` supaya fiturnya tidak berubah-ubah.

## Lapisan mana yang dipakai?

BERT base punya 13 kumpulan vektor: satu dari embedding dan dua belas dari encoder. Yang terakhir belum tentu terbaik. Paper
BERT membandingkannya pada NER CoNLL-2003 (Table 7, F1 data pengembangan) dengan badan yang **dibekukan**:

| Fitur | F1 |
| --- | --- |
| Embedding | 91,0 |
| Encoder kedua dari akhir | 95,6 |
| Encoder terakhir | 94,9 |
| Jumlah berbobot 4 encoder terakhir | 95,9 |
| **Gabungan (*concat*) 4 encoder terakhir** | **96,1** |
| Jumlah berbobot 12 encoder | 95,5 |

Sebagai pembanding, *fine-tuning* seluruh BERT base mencapai 96,4. Selisihnya dengan *feature extraction* terbaik hanya 0,3.

Mengapa encoder terakhir bukan yang terbaik? Lapisan itu paling dekat dengan tugas pre-training, sehingga vektornya lebih
terspesialisasi untuk menebak token. Lapisan sebelumnya lebih umum.

## Menggabungkan empat lapisan terakhir

Di Hugging Face, semua lapisan bisa diminta dengan `output_hidden_states=True`. Untuk memahami bentuknya, kita pakai tensor
tiruan:

```python
import torch

semua_lapisan = [torch.rand(2, 10, 768) for _ in range(13)]
fitur = torch.cat(semua_lapisan[-4:], dim=-1)
print(fitur.shape)
```

```text title="Output"
torch.Size([2, 10, 3072])
```

Ukurannya menjadi 4 × 768 = 3.072, sehingga kepala di atasnya harus menerima 3.072 angka.

## Menyimpan fitur

Karena badannya beku, vektor untuk satu kalimat selalu sama. Hitung sekali, simpan, lalu latih kepalanya berkali-kali dalam
hitungan detik:

```python
# model sudah .eval(), loader tidak diacak
# with torch.inference_mode():
#     fitur = torch.cat([model.bert(ids)[1] for ids, _ in loader])
# torch.save(fitur, "fitur.pt")
```

Ini cara yang baik untuk membuat **baseline** sebelum mencoba *fine-tuning* yang lebih mahal.

## Latihan

Kamu punya 200 kalimat berlabel dan laptop tanpa GPU. Cara mana yang dicoba lebih dulu?

??? success "Jawaban"
    *Feature extraction*. Vektornya cukup dihitung sekali di CPU, dan kepala kecil lebih tahan *overfitting* pada data
    sedikit. Hasilnya menjadi pembanding jika nanti mencoba *fine-tuning* dengan GPU.

## Ringkasan

- *Feature extraction* membekukan badan, *fine-tuning* melatih semuanya.
- Gabungan empat encoder terakhir sering lebih baik daripada encoder terakhir saja.
- Vektor dari badan beku bisa disimpan dan dipakai ulang.
