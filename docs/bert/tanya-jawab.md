# Tanya Jawab

## Learning objectives

- Memahami tanya jawab sebagai pencarian potongan teks.
- Memilih pasangan awal dan akhir terbaik.
- Menangani pertanyaan yang tidak ada jawabannya.

## Menunjuk, bukan menulis

BERT tidak menyusun kalimat jawaban. Ia **menunjuk** bagian paragraf yang menjadi jawaban:

> **Pertanyaan**: Di mana Ani bekerja?
>
> **Paragraf**: Ani lahir di Poso dan bekerja di **kota Palu** sejak 2020.

Keluarannya dua posisi: token **awal** dan token **akhir**. Ini disebut *extractive question answering*.

## Cara kerjanya

Dua vektor baru dilatih, $S$ untuk awal dan $E$ untuk akhir. Setiap token paragraf $T_i$ mendapat dua skor:

$$
\text{skor awal}_i = S \cdot T_i \qquad \text{skor akhir}_i = E \cdot T_i
$$

Jawabannya adalah pasangan $(i, j)$ dengan $j \ge i$ yang memiliki jumlah skor terbesar. Dalam kode, $S$ dan $E$ digabung
menjadi satu layer linear dengan dua keluaran:

```python
class BERTTanyaJawab(nn.Module):
    def __init__(self, bert: ModelBERT):
        super().__init__()
        self.bert = bert
        self.kepala = nn.Linear(bert.konfig.hidden_size, 2)

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        per_token, _, _ = self.bert(input_ids, token_type_ids, attention_mask)
        skor = self.kepala(per_token)                 # [B, L, 2]
        return skor[..., 0], skor[..., 1]             # masing-masing [B, L]

model = BERTTanyaJawab(ModelBERT(KonfigBERT()))
awal, akhir = model(torch.randint(1000, 30000, (2, 20)))
print(awal.shape, akhir.shape)
```

```text title="Output"
torch.Size([2, 20]) torch.Size([2, 20])
```

Saat training, ini menjadi dua klasifikasi dengan **posisi token** sebagai kelasnya:

```python
posisi_awal, posisi_akhir = torch.tensor([7, 3]), torch.tensor([8, 3])
loss = (nn.functional.cross_entropy(awal, posisi_awal)
        + nn.functional.cross_entropy(akhir, posisi_akhir)) / 2
```

## Memilih jawaban

Mengambil skor awal tertinggi dan skor akhir tertinggi secara terpisah bisa menghasilkan pasangan yang tidak masuk akal.
Skor di bawah dibuat sendiri untuk menunjukkannya:

```python
token = ["ani", "bekerja", "di", "kota", "palu", "sejak", "2020"]
awal  = [2.5, 0.1, 0.3, 3.3, 3.2, 0.0, 0.5]
akhir = [3.6, 0.0, 0.1, 0.8, 3.5, 0.1, 1.0]

def terbaik(awal, akhir, maks_panjang=5):
    calon = [(awal[i] + akhir[j], i, j)
             for i in range(len(awal))
             for j in range(i, min(i + maks_panjang, len(akhir)))]
    return max(calon)

i, j = awal.index(max(awal)), akhir.index(max(akhir))
print("Terpisah:", i, j, "-> tidak sah" if j < i else token[i:j + 1])

nilai, i, j = terbaik(awal, akhir)
print("Bersama :", i, j, "->", " ".join(token[i:j + 1]), "| skor", round(nilai, 1))
```

```text title="Output"
Terpisah: 3 0 -> tidak sah
Bersama : 3 4 -> kota palu | skor 6.8
```

Pemilihan terpisah menghasilkan akhir **sebelum** awal. Pemilihan bersama hanya mempertimbangkan pasangan yang sah.
`maks_panjang` mencegah jawaban yang terlalu panjang.

Pertanyaannya juga bagian dari input, sehingga dalam kode nyata posisi pertanyaan harus ditutup. Jawaban hanya boleh berasal
dari segmen 1, yaitu paragraf.

## Jika jawabannya tidak ada

Pada SQuAD 2.0, sebagian pertanyaan memang tidak terjawab oleh paragrafnya. BERT memperlakukan "tidak ada jawaban" sebagai
jawaban yang menunjuk ke **`[CLS]`**:

$$
s_{\text{kosong}} = S \cdot C + E \cdot C
$$

Jawaban baru diberikan jika skor terbaiknya melebihi skor kosong ditambah ambang $\tau$:

```python
def putuskan(skor_terbaik, skor_kosong, tau=0.0):
    return "jawab" if skor_terbaik > skor_kosong + tau else "tidak ada jawaban"

print(putuskan(6.8, 2.0))
print(putuskan(6.8, 6.0, tau=1.0))
```

```text title="Output"
jawab
tidak ada jawaban
```

Ambang $\tau$ dipilih dari data validasi. Makin besar nilainya, makin sering model memilih untuk tidak menjawab.

## Paragraf panjang

Paragraf yang melebihi 512 token dipotong menjadi beberapa **jendela** yang saling tumpang tindih, supaya jawaban yang berada
di perbatasan tidak terbelah:

```python
def jendela(n, ukuran, langkah):
    hasil, awal = [], 0
    while True:
        hasil.append((awal, min(awal + ukuran, n)))
        if awal + ukuran >= n:
            return hasil
        awal += langkah

print(jendela(900, ukuran=384, langkah=256))
```

```text title="Output"
[(0, 384), (256, 640), (512, 896), (768, 900)]
```

Setiap jendela dijalankan terpisah bersama pertanyaannya, lalu dipilih jawaban dengan skor tertinggi dari semuanya.

## Latihan

Bisakah model ini menjawab "Berapa lama Ani sudah bekerja di Palu?" dari paragraf di atas?

??? success "Jawaban"
    Tidak secara langsung. Jawabannya perlu dihitung dari tahun 2020, sedangkan model hanya bisa menunjuk teks yang ada,
    misalnya "sejak 2020".

## Ringkasan

- Tanya jawab BERT menunjuk posisi awal dan akhir di dalam paragraf.
- Pasangan dipilih bersama dengan syarat akhir tidak mendahului awal.
- "Tidak ada jawaban" diwakili oleh posisi `[CLS]`.
