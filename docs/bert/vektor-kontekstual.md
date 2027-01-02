# Vektor Kontekstual

## Learning objectives

- Mengambil vektor sebuah kata dari BERT.
- Membandingkan vektor dengan *cosine similarity*.
- Memahami mengapa vektor kalimat mentah perlu dipakai dengan hati-hati.

## Membuktikan janji BERT

Di awal bab, kita mengatakan bahwa kata yang sama mendapat vektor berbeda pada kalimat yang berbeda. Sekarang kita
memeriksanya.

## Cosine similarity

Untuk membandingkan dua vektor, kita melihat **arahnya**, bukan panjangnya:

$$
\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}
$$

```python
def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    panjang = lambda v: sum(x * x for x in v) ** 0.5
    return dot / (panjang(a) * panjang(b))

print("Searah       :", round(cosine([1, 2], [2, 4]), 3))
print("Tegak lurus  :", round(cosine([1, 0], [0, 3]), 3))
print("Berlawanan   :", round(cosine([1, 2], [-1, -2]), 3))
```

```text title="Output"
Searah       : 1.0
Tegak lurus  : 0.0
Berlawanan   : -1.0
```

`[1, 2]` dan `[2, 4]` berbeda panjang tetapi searah, sehingga nilainya 1.

## Mengambil vektor satu kata

Kata "bank" dalam bahasa Inggris bisa berarti lembaga keuangan atau tepi sungai:

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
bert = AutoModel.from_pretrained("bert-base-uncased").eval()

def vektor_kata(kalimat, kata):
    batch = tokenizer(kalimat, return_tensors="pt")
    token = tokenizer.convert_ids_to_tokens(batch["input_ids"][0].tolist())
    posisi = token.index(kata)                       # kata harus utuh satu token
    with torch.inference_mode():
        return bert(**batch).last_hidden_state[0, posisi]

uang_1 = vektor_kata("She deposited money at the bank.", "bank")
uang_2 = vektor_kata("The bank approved my loan.", "bank")
sungai = vektor_kata("We sat on the bank of the river.", "bank")

print("uang vs uang  :", F.cosine_similarity(uang_1, uang_2, dim=0).item())
print("uang vs sungai:", F.cosine_similarity(uang_1, sungai, dim=0).item())
```

Yang diharapkan, angka pertama lebih besar daripada angka kedua. Pada word2vec, keduanya pasti tepat 1 karena vektornya sama.

Perhatikan **selisihnya**, bukan besarnya. Angka kedua pun biasanya masih cukup tinggi, karena alasan yang dibahas di bawah.

## Coba dari lapisan berbeda

`hidden_states[0]` adalah keluaran embedding, sebelum ada *attention*. Di sana "bank" hanya berbeda karena posisinya. Makin
dalam lapisannya, makin besar pengaruh konteks. Ubah fungsi di atas agar menerima nomor lapisan, lalu amati perubahannya.

## Vektor kalimat: hati-hati

Menggoda untuk mengambil vektor `[CLS]` dua kalimat lalu menghitung kemiripannya. Masalahnya:

1. **Tidak pernah dilatih untuk itu.** Pre-training tidak pernah meminta kalimat bermakna mirip memiliki vektor berdekatan.
2. **Semua vektor cenderung searah.** Vektor BERT berkumpul di sebagian kecil ruang, sehingga kalimat yang tidak berhubungan
   pun bisa mendapat kemiripan tinggi.

Contoh kecil untuk masalah kedua. Dua vektor dengan arah berbeda menjadi tampak mirip jika keduanya memuat komponen bersama
yang besar:

```python
a, b = [1, 0], [0, 1]
bersama = 5
a2 = [x + bersama for x in a]
b2 = [x + bersama for x in b]
print("Asli            :", round(cosine(a, b), 3))
print("Plus komponen 5 :", round(cosine(a2, b2), 3))
```

```text title="Output"
Asli            : 0.0
Plus komponen 5 : 0.984
```

Jadi kemiripan 0,9 dari BERT mentah belum tentu berarti "mirip".

## Jalan keluarnya

| Kebutuhan | Saran |
| --- | --- |
| Mencari kalimat mirip, pengelompokan | model yang dilatih untuk itu, misalnya keluarga **Sentence-BERT** |
| Klasifikasi | *fine-tuning*; vektornya akan disesuaikan dengan tugas |
| Percobaan cepat | rata-rata vektor token, lalu bandingkan dengan *baseline* |

Sentence-BERT melatih BERT dengan pasangan kalimat, sehingga kedekatan vektornya memang mewakili kedekatan makna.

## Latihan

Fungsi `vektor_kata` gagal untuk kata yang pecah menjadi beberapa kepingan. Bagaimana memperbaikinya?

??? success "Jawaban"
    Cari posisi semua kepingan kata itu, misalnya dengan `batch.word_ids(0)`, lalu rata-ratakan vektornya.

## Ringkasan

- Vektor BERT untuk kata yang sama berubah sesuai kalimatnya.
- *Cosine similarity* membandingkan arah dua vektor.
- Vektor kalimat mentah tidak dirancang untuk mengukur kemiripan makna.
