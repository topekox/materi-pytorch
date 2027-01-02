# Kode Self-Attention

## Learning objectives

- Menulis *multi-head self-attention* sendiri.
- Memasang *attention mask* di tempat yang benar.
- Menguji bahwa `[PAD]` tidak memengaruhi hasil.

## Kelasnya

Kode ini menyatukan empat halaman sebelumnya: query-key-value, pembagi akar d, mask, dan multi-head.

```python
class AttentionBERT(nn.Module):
    """Multi-head self-attention, tanpa residual dan LayerNorm."""
    def __init__(self, k: KonfigBERT):
        super().__init__()
        self.num_heads = k.num_heads
        self.head_size = k.head_size
        self.query = nn.Linear(k.hidden_size, k.hidden_size)
        self.key = nn.Linear(k.hidden_size, k.hidden_size)
        self.value = nn.Linear(k.hidden_size, k.hidden_size)
        self.keluaran = nn.Linear(k.hidden_size, k.hidden_size)
        self.dropout = nn.Dropout(k.dropout)

    def pecah(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.head_size).transpose(1, 2)

    def forward(self, x, mask=None):
        B, L, H = x.shape
        q = self.pecah(self.query(x))                            # [B, head, L, 64]
        k = self.pecah(self.key(x))
        v = self.pecah(self.value(x))

        skor = q @ k.transpose(-2, -1) / self.head_size ** 0.5   # [B, head, L, L]
        if mask is not None:
            skor = skor.masked_fill(mask == 0, float("-inf"))
        bobot = skor.softmax(dim=-1)

        campuran = self.dropout(bobot) @ v                       # [B, head, L, 64]
        campuran = campuran.transpose(1, 2).reshape(B, L, H)     # [B, L, 768]
        return self.keluaran(campuran), bobot
```

| Baris | Halaman yang membahas |
| --- | --- |
| `query`, `key`, `value` | [Query, Key, dan Value](query-key-value.md) |
| `skor = ...` dan `softmax` | [Menghitung Attention](menghitung-attention.md) |
| `/ self.head_size ** 0.5` | [Pembagi Akar d](pembagi-akar-d.md) |
| `masked_fill` | [Mask di Attention](mask-di-attention.md) |
| `pecah`, `transpose`, `reshape` | [Multi-Head Attention](multi-head.md) |

Dropout dipasang pada **bobot**, sehingga sesekali model dipaksa tidak bergantung pada satu token saja. Bobot yang
dikembalikan adalah versi sebelum dropout, supaya mudah diperiksa.

## Memeriksa bentuk

```python
attention = AttentionBERT(konfig).eval()
x = torch.rand(2, 4, 768)

hasil, bobot = attention(x)
print(hasil.shape)
print(bobot.shape)
print(torch.allclose(bobot.sum(dim=-1), torch.ones(2, 12, 4)))
print(jumlah_parameter(attention))
```

```text title="Output"
torch.Size([2, 4, 768])
torch.Size([2, 12, 4, 4])
True
2362368
```

Baris ketiga memastikan semua bobot berjumlah 1. Jumlah parameternya cocok dengan hitungan di
[Multi-Head Attention](multi-head.md).

## Uji terpenting: isian tidak berpengaruh

Jika mask benar, mengubah isi token `[PAD]` tidak boleh mengubah hasil token asli.

```python
mask = torch.tensor([[1, 1, 1, 0]])[:, None, None, :]

a = torch.rand(1, 4, 768)
b = a.clone()
b[0, 3] = 99.0                       # ubah hanya token isian

hasil_a, _ = attention(a, mask)
hasil_b, _ = attention(b, mask)
print(torch.allclose(hasil_a[:, :3], hasil_b[:, :3], atol=1e-5))

tanpa_a, _ = attention(a)
tanpa_b, _ = attention(b)
print(torch.allclose(tanpa_a[:, :3], tanpa_b[:, :3], atol=1e-5))
```

```text title="Output"
True
False
```

Baris kedua memperlihatkan akibat lupa memakai mask: isian mencemari vektor token asli. Kesalahan ini tidak menimbulkan
error, hanya membuat hasil menjadi buruk. Karena itu uji kecil seperti ini berharga.

## Versi cepat

PyTorch menyediakan fungsi yang menggabungkan skor, mask, softmax, dan perkalian value dengan implementasi yang lebih cepat
dan hemat memori:

```python
import torch.nn.functional as F

q = attention.pecah(attention.query(a))
k = attention.pecah(attention.key(a))
v = attention.pecah(attention.value(a))

cepat = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.bool())
cepat = attention.keluaran(cepat.transpose(1, 2).reshape(1, 4, 768))
print(torch.allclose(cepat, hasil_a, atol=1e-5))
```

```text title="Output"
True
```

Di sini mask bertipe boolean: `True` berarti **boleh** diperhatikan. Kekurangannya, fungsi ini tidak mengembalikan bobot,
sehingga kita tetap memakai versi manual untuk belajar.

!!! warning "Arti mask bisa terbalik"
    Pada `nn.MultiheadAttention`, `key_padding_mask` bernilai `True` berarti **diabaikan**, kebalikan dari fungsi di atas.
    Selalu periksa dokumentasinya.

## Latihan

Mengapa `campuran.transpose(1, 2)` diikuti `reshape`, bukan `view`?

??? success "Jawaban"
    Setelah `transpose`, susunan datanya di memori tidak lagi berurutan. `view` membutuhkan data yang berurutan, sedangkan
    `reshape` menyalinnya jika diperlukan.

## Ringkasan

- Satu kelas pendek memuat seluruh *multi-head self-attention*.
- Bobotnya `[B, 12, L, L]` dan tiap barisnya berjumlah 1.
- Uji mask dengan mengubah isi `[PAD]` dan memastikan hasil token asli tidak berubah.
