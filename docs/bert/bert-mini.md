# Melatih BERT Mini

## Learning objectives

- Menjalankan pre-training MLM dari awal sampai akhir dalam skala kecil.
- Membandingkan tebakan sebelum dan sesudah training.
- Memahami batas dari percobaan kecil.

## Tujuannya

Kita tidak akan mendapat model yang berguna dari belasan kalimat. Yang dicari adalah bukti bahwa **seluruh rangkaian kode**
bekerja: data, masking, model, *loss*, dan training. Ukurannya cukup kecil untuk dijalankan di CPU.

## Korpus mini

```python
korpus = [
    "ayah minum kopi panas setiap pagi",
    "ibu minum teh hangat setiap sore",
    "adik minum susu dingin setiap malam",
    "ular punya bisa yang mematikan",
    "adik bisa berenang sejak kecil",
    "ibu membeli ikan di pasar",
    "ayah membeli kopi di warung",
    "kucing makan ikan di dapur",
]

khusus = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
kata = sorted({k for kalimat in korpus for k in kalimat.split()})
kosakata = khusus + kata
ke_id = {t: i for i, t in enumerate(kosakata)}

PANJANG = max(len(k.split()) for k in korpus) + 2
print("Ukuran vocabulary:", len(kosakata))
print("Panjang maksimum :", PANJANG)

def encode(kalimat):
    ids = [ke_id["[CLS]"]] + [ke_id.get(k, 1) for k in kalimat.split()] + [ke_id["[SEP]"]]
    return ids + [0] * (PANJANG - len(ids))

print(encode("ibu membeli ikan di pasar"))
```

```text title="Output"
Ukuran vocabulary: 35
Panjang maksimum : 8
[2, 13, 21, 14, 10, 25, 3, 0]
```

Demi kesederhanaan, satu kata menjadi satu token. Kita juga hanya memakai MLM tanpa NSP, seperti IndoBERT dari IndoLEM.

## Model kecil

```python
import torch

torch.manual_seed(42)
konfig_mini = KonfigBERT(
    vocab_size=len(kosakata), hidden_size=64, num_layers=2, num_heads=4,
    intermediate_size=256, max_position=PANJANG, dropout=0.0,
)
model = ModelPreTraining(konfig_mini)
data = torch.tensor([encode(k) for k in korpus])
print(data.shape)
```

```text title="Output"
torch.Size([8, 8])
```

Dropout dimatikan karena di sini kita memang ingin model **menghafal**. Menghafal data kecil adalah uji yang baik: jika model
tidak mampu melakukannya, pasti ada yang salah di kodenya.

## Fungsi untuk menebak

```python
def tebak(kalimat, k=3):
    model.eval()
    ids = torch.tensor([encode(kalimat)])
    posisi = (ids[0] == ke_id["[MASK]"]).nonzero()[0].item()
    with torch.inference_mode():
        _, skor, _ = model(ids)
    peluang = skor[0, posisi].softmax(dim=-1)
    nilai, indeks = peluang.topk(k)
    for p, i in zip(nilai.tolist(), indeks.tolist()):
        print(f"  {kosakata[i]:12} {p:.3f}")

print("Sebelum training:")
tebak("ayah minum [MASK] panas setiap pagi")
```

Sebelum dilatih, tebakannya acak dan peluangnya kecil, kira-kira 1 dibagi ukuran vocabulary.

## Training loop

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

model.train()
for langkah in range(1, 1001):
    masukan, label = buat_soal_mlm(
        data, mask_id=ke_id["[MASK]"], vocab_size=len(kosakata), id_khusus=[0, 2, 3])
    if (label != -100).sum() == 0:
        continue                                  # kebetulan tidak ada yang terpilih

    loss, _, _ = model(masukan, label_mlm=label)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if langkah % 200 == 0:
        print(f"langkah {langkah:4} | loss {loss.item():.3f}")
```

Polanya sama dengan [training loop](../pytorch-workflow/training-loop.md) yang sudah kamu kenal. Tambahannya ada tiga:

- **Soal dibuat ulang** pada setiap langkah, sehingga kata yang disembunyikan selalu berganti.
- **Langkah dilewati** jika tidak ada token terpilih, karena rata-rata dari nol token menghasilkan `nan`.
- **Gradient clipping** membatasi langkah yang terlalu besar.

*Loss* akan naik turun karena soalnya berubah-ubah, tetapi kecenderungannya menurun.

## Setelah training

```python
print("Sesudah training:")
tebak("ayah minum [MASK] panas setiap pagi")
tebak("ular punya [MASK] yang mematikan")
```

Yang diharapkan, "kopi" dan "bisa" muncul di urutan teratas dengan peluang besar. Angka persisnya bergantung pada versi
PyTorch dan perangkat.

## Coba kalimat yang tidak ada di korpus

```python
tebak("ibu minum [MASK] panas setiap pagi")
```

Korpus hanya memuat "ibu ... teh hangat" dan "ayah ... kopi panas". Model mungkin memilih "kopi" karena petunjuk "panas" dan
"pagi", atau "teh" karena "ibu". Amati hasilnya, lalu ubah satu kata dan coba lagi. Dengan begitu kamu bisa melihat petunjuk
mana yang paling diandalkan.

!!! warning "Ini hafalan, bukan pemahaman"
    Delapan kalimat tidak cukup untuk belajar bahasa. BERT memahami bahasa karena melihat miliaran kata dalam konteks yang
    sangat beragam. Kodenya sama, datanya yang membuat perbedaan.

## Jika tidak berhasil

| Gejala | Periksa |
| --- | --- |
| *Loss* tidak turun sama sekali | label sudah benar? *learning rate* terlalu kecil? |
| *Loss* `nan` | ada langkah tanpa token terpilih, atau kalimat yang seluruhnya isian |
| *Loss* rendah tetapi tebakan salah | `model.eval()` terlupa, atau mask ID saat menebak berbeda |

## Latihan

1. Tambahkan dua kalimat baru, lalu latih ulang dari awal.
2. Ubah `num_layers` menjadi 1. Apakah model masih bisa menghafal?
3. Ubah peluang masking menjadi 0,5. Apa pengaruhnya pada *loss*?

## Ringkasan

- Seluruh rangkaian pre-training bisa diuji dengan korpus kecil di CPU.
- Kemampuan menghafal data kecil adalah pemeriksaan pertama sebelum training besar.
- Kualitas BERT berasal dari skala datanya, bukan dari kode yang rumit.
