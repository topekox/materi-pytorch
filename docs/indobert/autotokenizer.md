# AutoTokenizer

## Learning objectives

- Memakai tokenizer IndoBERT.
- Membaca isi keluaran tokenizer.
- Melakukan tokenisasi seluruh dataset.

## Dari manual ke otomatis

Pada bagian Dasar NLP, kita menulis WordPiece, *padding*, *truncation*, dan mask sendiri. `AutoTokenizer` mengerjakan
semuanya dalam satu panggilan.

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("indolem/indobert-base-uncased")

kalimat = "Makanannya enak dan murah"
hasil = tokenizer(kalimat)

print(hasil["input_ids"])
print(tokenizer.convert_ids_to_tokens(hasil["input_ids"]))
print(tokenizer.decode(hasil["input_ids"]))
```

Jalankan dan perhatikan tiga hal:

1. `[CLS]` dan `[SEP]` ditambahkan otomatis.
2. Huruf besar menjadi kecil, karena modelnya *uncased*.
3. Sebagian kata mungkin terpecah dengan tanda `##`.

## Isi keluaran

| Kunci | Isi | Dibahas di |
| --- | --- | --- |
| `input_ids` | nomor token | [Teks Menjadi Angka](teks-menjadi-angka.md) |
| `token_type_ids` | nomor segmen | [Token CLS dan SEP](cls-sep.md) |
| `attention_mask` | token asli atau isian | [Attention Mask](attention-mask.md) |

## Memproses beberapa kalimat

```python
batch = tokenizer(
    ["Makanannya enak dan murah", "Kecewa"],
    padding=True,          # isi sampai kalimat terpanjang
    truncation=True,       # potong jika melebihi max_length
    max_length=128,
    return_tensors="pt",   # hasilnya tensor PyTorch
)
print(batch["input_ids"].shape)
print(batch["attention_mask"])
```

Baris kedua pada mask akan memuat angka 0, karena kalimatnya lebih pendek.

## Memilih max_length

```python
panjang = [len(tokenizer(t)["input_ids"]) for t in data["train"]["text"]]
panjang.sort()
print("Terpanjang  :", panjang[-1])
print("Persentil 95:", panjang[int(0.95 * len(panjang)) - 1])
```

Hitung dari data latih, lalu pilih `max_length` sedikit di atas persentil 95.

## Seluruh dataset

```python
def tokenisasi(contoh):
    return tokenizer(contoh["text"], truncation=True, max_length=128)

data_token = data.map(tokenisasi, batched=True)
```

*Padding* sengaja tidak dilakukan di sini. Nanti `DataCollatorWithPadding` mengerjakannya per batch, sehingga lebih hemat.

## Latihan

Coba tokenisasi kata "mempertanggungjawabkan" dan "gokil". Mana yang terpecah lebih banyak?

## Ringkasan

- Satu panggilan tokenizer menghasilkan ID, segmen, dan mask.
- Lakukan *truncation* saat `map`, dan *padding* saat batch dibuat.
- Pilih `max_length` dari data latih.
