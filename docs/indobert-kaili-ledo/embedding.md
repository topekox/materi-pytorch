# Embedding

## Learning objectives

- Memahami bahwa ID token diubah menjadi vektor.
- Mengenal tiga embedding pada BERT.

## Dari ID ke vektor

ID hanyalah nomor. Token ber-ID 100 tidak "lebih besar" maknanya daripada ID 50. Karena itu tiap ID dipakai untuk
mengambil satu **vektor** dari sebuah tabel. Vektor ini disebut **embedding**, dan nilainya dipelajari saat training.

```python
import torch
from torch import nn

tabel = nn.Embedding(num_embeddings=1000, embedding_dim=768)
ids = torch.tensor([[2, 45, 7, 3]])      # 1 kalimat, 4 token
print(tabel(ids).shape)
```

```text title="Output"
torch.Size([1, 4, 768])
```

Bentuknya `[batch, jumlah token, ukuran vektor]`. Angka 1000 di atas hanya contoh ukuran vocabulary.

## Tiga embedding BERT

BERT menjumlahkan tiga vektor untuk tiap token:

| Embedding | Informasi |
| --- | --- |
| Token | token apa |
| Posisi | urutan ke berapa |
| Segmen | kalimat pertama atau kedua |

Embedding posisi penting karena tanpanya "Ani memanggil Budi" dan "Budi memanggil Ani" terlihat sebagai kumpulan kata
yang sama.

## Ringkasan

- Embedding adalah vektor yang mewakili token dan dipelajari dari data.
- Input BERT adalah jumlah embedding token, posisi, dan segmen.
