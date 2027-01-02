# Kode Masking

## Learning objectives

- Menulis fungsi yang membuat soal MLM secara otomatis.
- Memahami mengapa label diisi -100.
- Memeriksa bahwa proporsi 15% dan 80/10/10 benar.

## Yang harus dihasilkan

Dari satu batch token, kita membutuhkan dua tensor:

| Tensor | Isi |
| --- | --- |
| `input_ids` | token yang sebagian sudah disembunyikan |
| `label` | token **asli** pada posisi terpilih, dan **-100** di posisi lain |

Angka -100 adalah nilai bawaan `ignore_index` pada `nn.CrossEntropyLoss`. Posisi dengan label itu tidak ikut dihitung dalam
*loss*.

## Versi Python biasa

Kita mulai dari versi yang mudah dibaca. `random.seed` membuat hasilnya bisa diulang.

```python
import random

PAD, CLS, SEP, MASK = 0, 2, 3, 4
KHUSUS = {PAD, CLS, SEP}
V = 1000

def sembunyikan(ids, rng):
    masukan, label = list(ids), [-100] * len(ids)
    for i, t in enumerate(ids):
        if t in KHUSUS or rng.random() >= 0.15:
            continue                            # tidak terpilih
        label[i] = t                            # simpan jawabannya
        undian = rng.random()
        if undian < 0.8:
            masukan[i] = MASK                   # 80%
        elif undian < 0.9:
            masukan[i] = rng.randrange(5, V)    # 10%
                                                # 10% sisanya dibiarkan
    return masukan, label

rng = random.Random(407)
ids = [CLS] + list(range(10, 22)) + [SEP, PAD, PAD]
masukan, label = sembunyikan(ids, rng)
print("asli   ", ids)
print("masukan", masukan)
print("label  ", label)
```

```text title="Output"
asli    [2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 3, 0, 0]
masukan [2, 10, 560, 12, 13, 14, 15, 16, 17, 18, 4, 20, 21, 3, 0, 0]
label   [-100, -100, 11, -100, -100, -100, -100, -100, -100, -100, 19, -100, 21, -100, -100, -100]
```

Di contoh ini tiga token terpilih, dan kebetulan ketiganya mendapat perlakuan berbeda: menjadi `[MASK]` (ID 4), menjadi token
acak, dan dibiarkan. Cari posisi pada `label` yang bukan -100 untuk menemukannya. *Seed*-nya sengaja dipilih agar ketiganya
terlihat; biasanya sebagian besar menjadi `[MASK]`.

Token khusus tidak pernah dipilih. Menebak `[CLS]` atau `[PAD]` tidak mengajarkan apa pun tentang bahasa.

## Memeriksa proporsinya

Jangan percaya begitu saja. Hitung pada data yang cukup banyak:

```python
n = 200_000
asli = [rng.randrange(5, V) for _ in range(n)]
masukan, label = sembunyikan(asli, rng)

terpilih = [i for i in range(n) if label[i] != -100]
jadi_mask = sum(masukan[i] == MASK for i in terpilih)
tetap = sum(masukan[i] == asli[i] for i in terpilih)
acak = len(terpilih) - jadi_mask - tetap

print(f"Terpilih: {len(terpilih) / n:.1%}")
print(f"[MASK]  : {jadi_mask / len(terpilih):.1%}")
print(f"Acak    : {acak / len(terpilih):.1%}")
print(f"Tetap   : {tetap / len(terpilih):.1%}")
```

```text title="Output"
Terpilih: 15.2%
[MASK]  : 79.4%
Acak    : 10.2%
Tetap   : 10.4%
```

Hasilnya mendekati 15% dan 80/10/10, seperti yang diharapkan.

## Versi PyTorch

Perulangan per token terlalu lambat untuk jutaan kalimat. Versi ini mengolah satu batch sekaligus:

```python
import torch

def buat_soal_mlm(input_ids, mask_id, vocab_size, id_khusus, peluang=0.15):
    label = input_ids.clone()
    masukan = input_ids.clone()

    # 1. Pilih 15% token, kecuali token khusus
    khusus = torch.isin(input_ids, torch.tensor(id_khusus, device=input_ids.device))
    p = torch.full(input_ids.shape, peluang, device=input_ids.device)
    terpilih = torch.bernoulli(p.masked_fill(khusus, 0.0)).bool()
    label[~terpilih] = -100

    # 2. Satu undian per token menentukan perlakuannya
    undian = torch.rand(input_ids.shape, device=input_ids.device)
    jadi_mask = terpilih & (undian < 0.8)
    jadi_acak = terpilih & (undian >= 0.8) & (undian < 0.9)

    masukan[jadi_mask] = mask_id
    token_acak = torch.randint(vocab_size, input_ids.shape, device=input_ids.device)
    masukan[jadi_acak] = token_acak[jadi_acak]
    return masukan, label
```

Uji sifat-sifat yang harus selalu benar, walaupun hasilnya acak:

```python
ids = torch.randint(1000, 30000, (8, 128))
ids[:, 0], ids[:, -1] = 101, 102

masukan, label = buat_soal_mlm(ids, mask_id=103, vocab_size=30522,
                               id_khusus=[0, 101, 102])
terpilih = label != -100

print(torch.equal(masukan[~terpilih], ids[~terpilih]))   # yang lain tidak berubah
print(torch.equal(label[terpilih], ids[terpilih]))       # label = token asli
print(bool(terpilih[:, 0].any()))                        # [CLS] tidak pernah terpilih
```

```text title="Output"
True
True
False
```

## Kapan soal dibuat?

BERT asli membuat soalnya **sekali** sebelum training, dengan beberapa salinan untuk tiap teks. RoBERTa membuatnya **ulang
setiap kali** data dipakai, sehingga model melihat soal yang berbeda setiap epoch. Cara kedua lebih mudah ditulis: panggil
`buat_soal_mlm` di dalam *training loop*.

Hugging Face menyediakan cara yang sama lewat `DataCollatorForLanguageModeling(tokenizer, mlm_probability=0.15)`.

## Kesalahan umum

| Kesalahan | Akibat |
| --- | --- |
| Label berisi token yang sudah menjadi `[MASK]` | model belajar menebak `[MASK]` |
| Lupa mengisi -100 | *loss* tampak rendah karena kebanyakan jawabannya terlihat |
| `[PAD]` ikut dipilih | model belajar menebak isian |

## Latihan

Satu batch berisi 32 kalimat dengan 128 token, termasuk `[CLS]` dan `[SEP]`, tanpa isian. Kira-kira berapa token yang ikut
dihitung dalam *loss*?

??? success "Jawaban"
    32 × 126 × 0,15 = 604,8, jadi sekitar 605 token.

## Ringkasan

- Label menyimpan token asli pada posisi terpilih dan -100 di posisi lain.
- Token khusus dan isian tidak boleh dipilih.
- Periksa proporsi dan sifatnya sebelum training, karena kesalahan di sini tidak menimbulkan error.
