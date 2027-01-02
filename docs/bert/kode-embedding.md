# Kode Embedding

## Learning objectives

- Menulis `EmbeddingBERT` dengan tiga tabel embedding.
- Memahami `padding_idx` dan `register_buffer`.
- Memeriksa bentuk dan jumlah parameternya.

## Kelasnya

```python
import torch
from torch import nn

class EmbeddingBERT(nn.Module):
    """Jumlah embedding token, segmen, dan posisi."""
    def __init__(self, k: KonfigBERT):
        super().__init__()
        self.token = nn.Embedding(k.vocab_size, k.hidden_size, padding_idx=k.pad_token_id)
        self.posisi = nn.Embedding(k.max_position, k.hidden_size)
        self.segmen = nn.Embedding(k.type_vocab_size, k.hidden_size)
        self.norm = nn.LayerNorm(k.hidden_size, eps=k.layer_norm_eps)
        self.dropout = nn.Dropout(k.dropout)
        self.register_buffer("nomor_posisi", torch.arange(k.max_position), persistent=False)

    def forward(self, input_ids, token_type_ids=None):
        L = input_ids.shape[1]
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        x = (self.token(input_ids)                     # [B, L, H]
             + self.segmen(token_type_ids)             # [B, L, H]
             + self.posisi(self.nomor_posisi[:L]))     # [L, H], disiarkan ke semua kalimat
        return self.dropout(self.norm(x))
```

## Penjelasan per bagian

**`padding_idx`** membuat vektor `[PAD]` diisi nol saat awal dan tidak menerima gradien ketika dipakai sebagai input.

**`register_buffer`** menyimpan tensor yang **bukan parameter**. Nomor posisi 0 sampai 511 tidak perlu dilatih, tetapi harus
ikut berpindah saat `model.to("cuda")` dipanggil. `persistent=False` berarti ia tidak disimpan ke `state_dict`, karena mudah
dibuat ulang.

**`token_type_ids=None`** memudahkan pemakaian untuk satu kalimat: semua token dianggap segmen 0.

**Broadcasting** terjadi pada posisi. Bentuknya `[L, H]`, lalu otomatis dipakai untuk semua kalimat dalam batch.

## Memeriksa bentuk

```python
konfig = KonfigBERT()
embedding = EmbeddingBERT(konfig)

input_ids = torch.tensor([[101, 7592, 2088, 102],
                          [101, 7592, 102, 0]])
x = embedding(input_ids)
print(x.shape)
```

```text title="Output"
torch.Size([2, 4, 768])
```

## Memeriksa jumlah parameter

```python
def jumlah_parameter(modul):
    return sum(p.numel() for p in modul.parameters())

print(jumlah_parameter(embedding))
```

```text title="Output"
23837184
```

Angka ini sama dengan hitungan manual di [Embedding Input](embedding-input.md). Buffer `nomor_posisi` tidak ikut dihitung
karena bukan parameter.

## Memastikan posisi berpengaruh

Token yang sama di posisi berbeda harus mendapat vektor berbeda:

```python
embedding.eval()                      # matikan dropout
x = embedding(torch.tensor([[7592, 7592]]))
print(torch.equal(x[0, 0], x[0, 1]))
```

```text title="Output"
False
```

`eval()` diperlukan agar perbedaannya memang berasal dari posisi, bukan dari dropout.

## Kesalahan umum

| Gejala | Penyebab |
| --- | --- |
| `IndexError: index out of range in self` | ada ID ≥ `vocab_size`, biasanya tokenizer tidak sepasang dengan model |
| Ukuran tensor tidak cocok saat dijumlahkan | teks lebih panjang dari `max_position` |
| Tensor berada di perangkat berbeda | nomor posisi dibuat dengan `torch.arange` tanpa memindahkannya ke GPU |

Di GPU, kesalahan pertama muncul sebagai pesan CUDA yang membingungkan. Cobalah jalankan di CPU untuk melihat pesan aslinya.

## Latihan

Apa bentuk keluaran jika input berukuran `[8, 128]`? Apakah jumlah parameternya berubah?

??? success "Jawaban"
    Keluarannya `[8, 128, 768]`. Jumlah parameternya tetap, karena tabelnya sama berapa pun panjang dan jumlah kalimatnya.

## Ringkasan

- `EmbeddingBERT` menjumlahkan tiga tabel, lalu menerapkan LayerNorm dan dropout.
- Nomor posisi disimpan sebagai buffer, bukan parameter.
- Jumlah parameternya 23.837.184.
