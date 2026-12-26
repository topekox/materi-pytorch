# Token CLS dan SEP

## Learning objectives

- Memahami fungsi `[CLS]` dan `[SEP]`.
- Memahami bagaimana `[CLS]` dipakai untuk klasifikasi.
- Mengenal `token_type_ids`.

## Dua token tambahan

Sebelum masuk ke BERT, kalimat diberi dua token khusus:

```text
[CLS] makanannya enak [SEP]
```

- **`[CLS]`** (*classification*) selalu di posisi pertama.
- **`[SEP]`** (*separator*) menandai akhir kalimat, atau batas antara dua kalimat.

## Mengapa perlu CLS?

BERT mengeluarkan satu vektor **per token**. Untuk menentukan sentimen, kita butuh satu vektor **per kalimat**.

`[CLS]` menjawab kebutuhan itu. Ia bukan kata, sehingga tidak membawa makna sendiri. Karena bisa memperhatikan semua token
lain, vektornya dapat dilatih menjadi rangkuman kalimat. Bayangkan seorang notulen rapat: ia tidak ikut berpendapat, tetapi
mencatat inti pembicaraan semua orang.

```mermaid
flowchart LR
    A["[CLS]"] --> M["BERT"]
    B["makanannya"] --> M
    C["enak"] --> M
    D["[SEP]"] --> M
    M --> V["Vektor [CLS]<br/>768 angka"]
    V --> L["Layer linear"]
    L --> O["3 logit:<br/>negatif, netral, positif"]
```

!!! note "CLS perlu dilatih"
    Vektor `[CLS]` tidak otomatis menjadi rangkuman yang baik untuk tugasmu. Ia menjadi berguna untuk sentimen setelah
    *fine-tuning*.

## Dua kalimat dan token_type_ids

Beberapa tugas memakai pasangan kalimat, misalnya pertanyaan dan paragraf. BERT membedakannya dengan **segmen**: 0 untuk
kalimat pertama, 1 untuk kalimat kedua.

```python
a = ["siapa", "namamu"]
b = ["nama", "saya", "ani"]

token = ["[CLS]"] + a + ["[SEP]"] + b + ["[SEP]"]
segmen = [0] * (len(a) + 2) + [1] * (len(b) + 1)

print(token)
print(segmen)
```

```text title="Output"
['[CLS]', 'siapa', 'namamu', '[SEP]', 'nama', 'saya', 'ani', '[SEP]']
[0, 0, 0, 0, 1, 1, 1, 1]
```

Deretan 0 dan 1 inilah `token_type_ids`. Untuk klasifikasi satu kalimat, semuanya 0.

## Semua token khusus

| Token | Fungsi |
| --- | --- |
| `[CLS]` | tempat mengambil rangkuman kalimat |
| `[SEP]` | batas kalimat |
| `[PAD]` | isian |
| `[UNK]` | token tidak dikenal |
| `[MASK]` | token yang disembunyikan saat pre-training |

Kamu tidak perlu menulisnya sendiri di dalam teks. Tokenizer menambahkannya otomatis.

## Latihan

Untuk tugas NER, setiap kata perlu label. Apakah cukup memakai vektor `[CLS]`?

??? success "Jawaban"
    Tidak. NER memakai vektor **setiap token**, bukan hanya `[CLS]`.

## Ringkasan

- `[CLS]` dipakai untuk klasifikasi kalimat, `[SEP]` sebagai pembatas.
- Layer linear mengubah vektor `[CLS]` menjadi logit tiap kelas.
- Tokenizer menambahkan token khusus secara otomatis.
