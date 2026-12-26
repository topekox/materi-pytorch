# Masked Language Modeling

## Learning objectives

- Memahami cara BERT belajar tanpa label.
- Mengetahui mengapa cara ini dipakai untuk adaptasi ke Ledo.

## Gagasannya

**Masked language modeling (MLM)** menyembunyikan sebagian token, lalu model diminta menebaknya.

```text
Asli   : saya minum kopi setiap pagi
Input  : saya minum [MASK] setiap pagi
Target : kopi
```

Jawabannya berasal dari teks itu sendiri, sehingga tidak perlu pelabelan manual. Cara ini disebut
*self-supervised learning*.

## Aturan pada BERT

Sekitar **15%** token dipilih. Dari token yang dipilih:

| Porsi | Perlakuan |
| --- | --- |
| 80% | diganti `[MASK]` |
| 10% | diganti token acak |
| 10% | dibiarkan |

*Loss* hanya dihitung pada token yang dipilih. `DataCollatorForLanguageModeling` menerapkan aturan ini otomatis.

## Perplexity

*Loss* MLM berupa *cross-entropy*. Nilai $\exp(\text{loss})$ sering dilaporkan sebagai **perplexity**: makin kecil,
makin baik model menebak teks. Ini hanya ukuran tambahan. Bukti utama tetap hasil pada tugas sentimen.

## Kaitannya dengan penelitian

Dengan MLM pada korpus Ledo, IndoBERT berlatih menebak kata dalam konteks Ledo. Harapannya, pemahaman ini membantu saat
*fine-tuning*.

## Latihan

Mengapa kalimat data uji tidak boleh ada di korpus MLM, padahal MLM tidak memakai label?

??? success "Jawaban"
    Model tetap melihat kata dan susunan kalimat data uji, sehingga penilaiannya tidak lagi adil.

## Ringkasan

- MLM belajar dari teks tanpa label dengan menebak token tersembunyi.
- Cara ini menjadi dasar adaptasi IndoBERT ke Ledo.
