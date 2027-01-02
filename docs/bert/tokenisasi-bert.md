# Tokenisasi BERT

## Learning objectives

- Mengikuti perjalanan teks dari kalimat mentah sampai ID.
- Membedakan model *cased* dan *uncased*.
- Membuat `input_ids`, `token_type_ids`, dan `attention_mask` sendiri.

## Empat langkah

```mermaid
flowchart LR
    A["Teks mentah"] --> B["1. Normalisasi<br/>huruf kecil, dsb."]
    B --> C["2. Pisah kata<br/>dan tanda baca"]
    C --> D["3. WordPiece"]
    D --> E["4. Token khusus<br/>dan ID"]
```

Langkah ketiga dibahas lengkap di [WordPiece](../indobert/wordpiece.md). Singkatnya, kata yang tidak ada di vocabulary dipecah
menjadi kepingan terpanjang yang tersedia. Kepingan sambungan diberi tanda `##`. Pada BERT bahasa Inggris, *embeddings*
dipecah menjadi `em`, `##bed`, `##ding`, `##s`.

## Cased dan uncased

| | `bert-base-uncased` | `bert-base-cased` |
| --- | --- | --- |
| Huruf besar | diubah menjadi kecil | dipertahankan |
| Tanda aksen | dihapus | dipertahankan |
| "Apple" dan "apple" | sama | berbeda |
| Cocok untuk | klasifikasi umum | tugas yang terbantu huruf besar, misalnya pengenalan nama |

Huruf besar sering menjadi petunjuk nama orang atau tempat. Di media sosial, pemakaiannya tidak beraturan, sehingga
*uncased* sering kali lebih aman.

## Token khusus dan ID-nya

Pada `bert-base-uncased`:

| Token | ID | Fungsi |
| --- | --- | --- |
| `[PAD]` | 0 | isian agar panjang sama |
| `[UNK]` | 100 | kata yang tidak bisa dipecah |
| `[CLS]` | 101 | posisi pertama, dipakai untuk klasifikasi |
| `[SEP]` | 102 | akhir kalimat atau pembatas |
| `[MASK]` | 103 | token yang disembunyikan saat pre-training |

!!! warning "ID berbeda di setiap model"
    Angka di atas hanya berlaku untuk model ini. IndoBERT punya vocabulary sendiri. Di kode, ambil dari tokenizer, misalnya
    `tokenizer.mask_token_id`, dan jangan menulis angkanya langsung.

## Membuatnya sendiri

Kode berikut menerima sepasang kalimat yang sudah menjadi token, lalu menghasilkan tiga input BERT.

```python
kosakata = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
            "siapa", "namamu", "saya", "ani", "dari", "palu"]
id_token = {t: i for i, t in enumerate(kosakata)}

def siapkan(a, b=None, panjang=10):
    token = ["[CLS]"] + a + ["[SEP]"]
    segmen = [0] * len(token)
    if b:
        token += b + ["[SEP]"]
        segmen += [1] * (len(b) + 1)

    ids = [id_token.get(t, id_token["[UNK]"]) for t in token]
    mask = [1] * len(ids)
    kurang = panjang - len(ids)
    return {
        "input_ids": ids + [0] * kurang,
        "token_type_ids": segmen + [0] * kurang,
        "attention_mask": mask + [0] * kurang,
    }

hasil = siapkan(["siapa", "namamu"], ["saya", "ani"])
for nama, isi in hasil.items():
    print(f"{nama:15}", isi)
```

```text title="Output"
input_ids       [2, 5, 6, 3, 7, 8, 3, 0, 0, 0]
token_type_ids  [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
attention_mask  [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
```

| Input | Menjawab pertanyaan |
| --- | --- |
| `input_ids` | token apa di posisi ini? |
| `token_type_ids` | milik kalimat pertama atau kedua? |
| `attention_mask` | token asli atau isian? |

Ketiganya selalu berbentuk sama, `[B, L]`.

## Dengan tokenizer sungguhan

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
hasil = tokenizer("Hello, my dog is cute")
print(hasil["input_ids"])
print(tokenizer.convert_ids_to_tokens(hasil["input_ids"]))
```

```text title="Output"
[101, 7592, 1010, 2026, 3899, 2003, 10140, 102]
['[CLS]', 'hello', ',', 'my', 'dog', 'is', 'cute', '[SEP]']
```

Perhatikan tiga hal: "Hello" menjadi huruf kecil, koma menjadi token sendiri, dan token khusus ditambahkan otomatis.

## Batas 512 token

BERT hanya punya 512 *position embedding*, sehingga teks tidak boleh lebih panjang dari itu. Dua token sudah terpakai untuk
`[CLS]` dan `[SEP]`, jadi satu kalimat mendapat paling banyak **510** token. Untuk pasangan kalimat, sisanya 509.

## Latihan

Jalankan `siapkan(["saya", "dari", "jakarta"])`. Apa ID untuk "jakarta", dan berapa jumlah angka 1 pada `attention_mask`?

??? success "Jawaban"
    ID-nya 1, yaitu `[UNK]`, karena "jakarta" tidak ada di kosakata mainan ini. Jumlah angka 1 ada 5: `[CLS]`, tiga kata,
    dan `[SEP]`. Token `[UNK]` tetap token asli, bukan isian.

## Ringkasan

- Teks dinormalkan, dipisah, dipecah dengan WordPiece, lalu diberi token khusus dan ID.
- BERT menerima `input_ids`, `token_type_ids`, dan `attention_mask`, semuanya `[B, L]`.
- Panjang maksimumnya 512 token, termasuk token khusus.
