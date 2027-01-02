# Extra: BERT

!!! info "Extra"
    Bab ini adalah materi tambahan di luar materi utama PyTorch. Bacalah sebelum [IndoBERT](../indobert/index.md) jika kamu
    ingin memahami isi modelnya, bukan hanya memakainya.

Membedah **BERT** sampai ke dalam: menghitung *attention* dengan tangan, membangun modelnya dengan PyTorch, memahami cara
melatihnya, lalu memakainya untuk berbagai tugas.

## Sebelum mulai

Yang membantu adalah pemahaman tentang [perkalian matriks](../pytorch-fundamental/perkalian-matriks-1.md),
[training loop](../pytorch-workflow/training-loop.md), dan
[softmax](../pytorch-classification/logit-softmax.md). Bab [Paper Replicating](../pytorch-paper-replicating/index.md) tidak wajib,
tetapi banyak bagiannya serupa. Bacalah berurutan, karena kode di satu halaman dipakai lagi di halaman berikutnya.

## Isi bab

### Pengantar

1. [Rencana Bab](rencana-bab.md)
2. [Sebelum BERT](sebelum-bert.md)
3. [Encoder Transformer](encoder-transformer.md)

### Input BERT

4. [Tokenisasi BERT](tokenisasi-bert.md)
5. [Embedding Input](embedding-input.md)

### Attention

6. [Query, Key, dan Value](query-key-value.md)
7. [Menghitung Attention](menghitung-attention.md)
8. [Pembagi Akar d](pembagi-akar-d.md)
9. [Mask di Attention](mask-di-attention.md)
10. [Multi-Head Attention](multi-head.md)

### Isi encoder

11. [Feed-Forward dan GELU](feed-forward.md)
12. [Residual dan LayerNorm](residual-layernorm.md)

### Membangun BERT dengan PyTorch

13. [Konfigurasi BERT](konfigurasi.md)
14. [Kode Embedding](kode-embedding.md)
15. [Kode Self-Attention](kode-attention.md)
16. [Kode Encoder](kode-encoder.md)
17. [Kode Model BERT](kode-model.md)
18. [Menghitung Parameter](menghitung-parameter.md)
19. [Memuat Bobot Asli](bobot-asli.md)

### Pre-training

20. [Masked Language Modeling](masked-language-modeling.md)
21. [Kode Masking](kode-masking.md)
22. [Next Sentence Prediction](next-sentence-prediction.md)
23. [Loss Pre-Training](loss-pretraining.md)
24. [Resep Pre-Training](resep-pretraining.md)
25. [Melatih BERT Mini](bert-mini.md)

### Fine-tuning

26. [Pola Fine-Tuning](pola-fine-tuning.md)
27. [Klasifikasi Kalimat](klasifikasi-kalimat.md)
28. [Pengenalan Nama](pengenalan-nama.md)
29. [Tanya Jawab](tanya-jawab.md)
30. [Feature Extraction](feature-extraction.md)
31. [Hasil di Paper](hasil-paper.md)

### BERT dalam praktik

32. [BERT di Hugging Face](bert-hugging-face.md)
33. [Mengisi Kata Kosong](mengisi-kata.md)
34. [Vektor Kontekstual](vektor-kontekstual.md)
35. [Turunan BERT](turunan-bert.md)
36. [Batasan BERT](batasan-bert.md)
37. [Menuju IndoBERT](menuju-indobert.md)

### Penutup

38. [Latihan](latihan.md)
39. [Rangkuman](rangkuman.md)
