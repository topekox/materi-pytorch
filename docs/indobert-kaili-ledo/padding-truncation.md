# Padding dan Truncation

## Learning objectives

- Memahami mengapa panjang input harus sama dalam satu batch.
- Memahami *padding*, *truncation*, dan *attention mask*.

## Masalahnya

Model memproses satu [batch](../pytorch-computer-vision/input-output.md) sekaligus dalam bentuk tensor. Tensor harus
persegi, padahal panjang kalimat berbeda-beda.

## Padding

**Padding** menambahkan `[PAD]` pada kalimat pendek.

```text
Kalimat 1: [CLS] saya suka kopi [SEP]           (5 token)
Kalimat 2: [CLS] enak [SEP] [PAD] [PAD]         (3 token + 2 isian)
```

## Attention mask

**Attention mask** memberi tahu model mana token asli (1) dan mana isian (0), sehingga isian diabaikan.

```text
Kalimat 1: 1 1 1 1 1
Kalimat 2: 1 1 1 0 0
```

## Truncation

**Truncation** memotong kalimat yang terlalu panjang. BERT menerima paling banyak 512 token, termasuk `[CLS]` dan `[SEP]`.
Pemotongan bisa membuang informasi, jadi periksa panjang datamu dulu.

```python
batch = tokenizer(
    ["saya suka kopi", "enak"],
    padding=True, truncation=True, max_length=128, return_tensors="pt",
)
print(batch["input_ids"].shape)     # [2, panjang kalimat terpanjang]
print(batch["attention_mask"])
```

## Padding dinamis

Lebih hemat jika tiap batch hanya diisi sampai kalimat terpanjang **di batch itu**. `DataCollatorWithPadding`
melakukannya saat training, sehingga saat tokenisasi cukup dipotong saja.

## Latihan

Sebuah batch berisi kalimat dengan 4, 9, dan 6 token. Apa bentuk `input_ids` dengan padding dinamis?

??? success "Jawaban"
    `[3, 9]`: tiga kalimat, masing-masing diisi sampai 9 token.

## Ringkasan

- *Padding* menyamakan panjang, *truncation* memotong yang terlalu panjang.
- *Attention mask* membuat model mengabaikan isian.
