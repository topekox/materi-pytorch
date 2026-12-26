# Tokenisasi

## Learning objectives

- Memahami token, vocabulary, dan ID.
- Memahami cara kerja WordPiece.
- Memeriksa cara tokenizer IndoBERT memecah teks Ledo.

## Token, vocabulary, ID

- **Token**: potongan teks, bisa berupa kata, potongan kata, atau tanda baca.
- **Vocabulary**: daftar semua token yang dikenal model.
- **ID**: nomor urut token di dalam vocabulary.

## Mengapa tidak per kata saja?

Bahasa memiliki sangat banyak bentuk kata. Jika tiap bentuk menjadi satu token, daftarnya sangat besar dan kata baru
tidak dikenali. **WordPiece** memecah kata yang tidak ada di vocabulary menjadi potongan yang ada. Tanda `##` berarti
potongan itu menyambung ke potongan sebelumnya.

Ilustrasi (hasil sebenarnya bergantung pada vocabulary):

```text
"membacakannya"  ->  "membaca", "##kan", "##nya"
```

WordPiece mencocokkan **potongan terpanjang** dari kiri. Jika tidak ada potongan yang cocok sama sekali, kata menjadi
token `[UNK]` (tidak dikenal).

## Token khusus

| Token | Fungsi |
| --- | --- |
| `[CLS]` | di awal kalimat, dipakai untuk klasifikasi |
| `[SEP]` | penanda akhir atau pemisah kalimat |
| `[PAD]` | isian agar panjang sama |
| `[MASK]` | kata yang disembunyikan saat *masked language modeling* |
| `[UNK]` | token tidak dikenal |

## Mencoba tokenizer

Pasang pustaka di lingkungan tersendiri: `pip install torch transformers datasets accelerate scikit-learn pandas`.

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("indolem/indobert-base-uncased")

teks = "Makanannya enak dan segar."
print(tokenizer.tokenize(teks))          # potongan token
print(tokenizer(teks)["input_ids"])      # ID, sudah termasuk [CLS] dan [SEP]
```

Model *uncased* menyamakan huruf besar dan kecil.

## Analisis untuk teks Ledo

Tokenizer IndoBERT dibuat untuk bahasa Indonesia. Ukur seberapa sering ia memecah kata:

```python
def token_per_kata(nama_berkas):
    with open(nama_berkas, encoding="utf-8") as f:
        kata = f.read().split()
    token = [t for k in kata for t in tokenizer.tokenize(k)]
    unk = token.count(tokenizer.unk_token)
    return len(token) / len(kata), unk / len(token)

print("Ledo     :", token_per_kata("ledo_train.txt"))
print("Indonesia:", token_per_kata("indonesia.txt"))
```

`indonesia.txt` adalah teks pembanding yang kamu siapkan sendiri dengan topik sebisa mungkin serupa. Angka yang jauh
lebih tinggi pada Ledo berarti kata-katanya lebih sering terpecah.

## Latihan

Tokenisasi lima kalimat Ledo dan minta penutur menilai apakah potongannya masuk akal.

## Ringkasan

- Teks menjadi token, lalu ID.
- WordPiece memecah kata asing menjadi potongan yang dikenal.
- Jumlah token per kata adalah analisis sederhana dan berguna.
