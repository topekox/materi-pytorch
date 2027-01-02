# Menghitung Parameter

## Learning objectives

- Menghitung parameter BERT base dari rumus.
- Mencocokkan hasilnya dengan model buatan sendiri.
- Memperkirakan kebutuhan memori.

## Dari mana angka 110 juta?

Paper menyebut BERT base memiliki 110 juta parameter dan BERT large 340 juta. Kita bisa menghitungnya dari konfigurasi saja.

```python
def parameter_bert(V, H, lapisan, F, posisi=512, segmen=2):
    embedding = (V + posisi + segmen) * H + 2 * H
    attention = 4 * (H * H + H)
    ffn = (H * F + F) + (F * H + H)
    encoder = attention + ffn + 2 * (2 * H)
    pooler = H * H + H
    return embedding, encoder * lapisan, pooler

def titik(n):
    return f"{n:,}".replace(",", ".")

for nama, H, lapisan, F in [("base", 768, 12, 3072), ("large", 1024, 24, 4096)]:
    bagian = parameter_bert(30522, H, lapisan, F)
    print("BERT", nama)
    for n, p in zip(["embedding", "encoder", "pooler"], bagian):
        print(f"  {n:9} {titik(p):>12}  {p / sum(bagian) * 100:5.1f}%")
    print(f"  {'total':9} {titik(sum(bagian)):>12}")
```

```text title="Output"
BERT base
  embedding   23.837.184   21.8%
  encoder     85.054.464   77.7%
  pooler         590.592    0.5%
  total      109.482.240
BERT large
  embedding   31.782.912    9.5%
  encoder    302.309.376   90.2%
  pooler       1.049.600    0.3%
  total      335.141.888
```

Hasilnya mendekati angka di paper. Angka paper dibulatkan, dan hitungan di atas belum memasukkan kepala MLM dan NSP.

## Mencocokkan dengan model kita

```python
model = ModelBERT(KonfigBERT())
print(jumlah_parameter(model))
```

```text title="Output"
109482240
```

Sama persis. Ini bukti kuat bahwa tidak ada layer yang kurang atau berlebih. Namun jumlah parameter **tidak** membuktikan
urutannya benar: *pre-norm* dan *post-norm* punya jumlah yang sama. Pembuktian itu dilakukan di halaman berikutnya.

## Kebutuhan memori

Setiap parameter `float32` memakan 4 byte. Saat training, kita juga menyimpan gradien dan dua ingatan milik
[AdamW](../indobert/adamw.md).

```python
parameter = 109_482_240
mib = parameter * 4 / 1024 ** 2

print("Bobot saja             :", round(mib), "MiB")
print("Bobot + gradien + AdamW:", round(mib * 4), "MiB")
```

```text title="Output"
Bobot saja             : 418 MiB
Bobot + gradien + AdamW: 1671 MiB
```

Itu belum termasuk **aktivasi**, yaitu hasil sementara setiap lapisan yang disimpan untuk *backward*. Besarnya bergantung
pada batch dan panjang teks. Pada setiap lapisan, bobot *attention* saja memerlukan:

```python
def mib_attention(batch, panjang, head=12):
    return batch * head * panjang * panjang * 4 / 1024 ** 2

for panjang in [128, 256, 512]:
    print(panjang, "token:", mib_attention(16, panjang), "MiB per lapisan")
```

```text title="Output"
128 token: 12.0 MiB per lapisan
256 token: 48.0 MiB per lapisan
512 token: 192.0 MiB per lapisan
```

Kalikan dengan 12 lapisan, dan terlihat mengapa teks 512 token dengan batch 16 mudah menghabiskan memori. Implementasi cepat
seperti `scaled_dot_product_attention` dapat menghindari penyimpanan matriks ini, tetapi pola umumnya tetap berlaku.

## Jika memori GPU habis

Urutan yang disarankan:

1. Perkecil **panjang maksimum**, karena pengaruhnya paling besar.
2. Perkecil **batch size**, lalu pakai *gradient accumulation* agar batch efektifnya tetap.
3. Pakai *mixed precision*.
4. Pilih model yang lebih kecil, misalnya DistilBERT.

## Latihan

Model BERT lain memiliki vocabulary 50.000 token dengan ukuran base. Berapa tambahan parameternya dibandingkan 30.522 token?

??? success "Jawaban"
    (50.000 - 30.522) × 768 = 14.959.104 parameter, semuanya di tabel token.

## Ringkasan

- BERT base tanpa kepala memiliki 109.482.240 parameter, dan hampir 78% ada di encoder.
- Model buatan kita memiliki jumlah yang sama persis.
- Panjang teks paling menentukan kebutuhan memori saat training.
