# Attention Mask

## Learning objectives

- Memahami fungsi *attention mask*.
- Membuat *attention mask* dari sebuah batch.
- Mengetahui akibatnya jika lupa memakainya.

## Mana kata, mana isian?

Setelah *padding*, sebagian isi tensor bukan kata sungguhan. **Attention mask** adalah penanda untuk itu:

- `1`: token asli, perhatikan.
- `0`: isian, abaikan.

Ini seperti lembar jawaban dengan baris kosong. Penilai diberi tahu baris mana yang perlu dibaca.

```python
PAD = 0
input_ids = [
    [2, 11, 12, 13, 3],
    [2, 14, 3, 0, 0],
]
attention_mask = [[0 if i == PAD else 1 for i in baris] for baris in input_ids]

for baris in attention_mask:
    print(baris)
```

```text title="Output"
[1, 1, 1, 1, 1]
[1, 1, 1, 0, 0]
```

Bentuknya selalu sama dengan `input_ids`.

## Apa yang terjadi di dalam model?

Di dalam BERT, setiap token memberi **bobot perhatian** kepada token lain, dan jumlah bobotnya 1. Bobot itu berasal dari
skor yang dilewatkan ke softmax. Untuk posisi isian, skornya diganti dengan angka negatif yang sangat besar, sehingga
bobotnya menjadi nol.

```python
from math import exp

def softmax(skor):
    e = [exp(s) for s in skor]
    return [round(x / sum(e), 3) for x in e]

skor = [2.0, 1.0, 1.0]           # token ketiga adalah [PAD]
print("Tanpa mask :", softmax(skor))
print("Dengan mask:", softmax([2.0, 1.0, -1e9]))
```

```text title="Output"
Tanpa mask : [0.576, 0.212, 0.212]
Dengan mask: [0.731, 0.269, 0.0]
```

Tanpa mask, isian ikut mengambil 21% perhatian. Akibatnya, hasil sebuah kalimat bisa berubah hanya karena kalimat lain di
batch-nya lebih panjang.

## Dalam praktik

Tokenizer Hugging Face membuat mask otomatis. Tugasmu hanya memastikan ia ikut diberikan ke model:

```python
# keluaran tokenizer berisi input_ids dan attention_mask
# output = model(**batch)
```

`**batch` mengirim semuanya sekaligus, sehingga mask tidak terlupa.

!!! note "Bedakan dengan `[MASK]`"
    *Attention mask* adalah deretan 0 dan 1. Token `[MASK]` adalah kata yang disembunyikan saat pre-training. Namanya
    mirip, fungsinya berbeda.

## Ringkasan

- *Attention mask* bernilai 1 untuk token asli dan 0 untuk isian.
- Mask membuat bobot perhatian ke isian menjadi nol.
- Berikan `**batch` ke model agar mask selalu ikut.
