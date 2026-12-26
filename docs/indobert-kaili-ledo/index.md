# Extra: IndoBERT untuk Kaili Ledo

!!! info "Extra"
    Bab ini adalah materi tambahan di luar materi utama PyTorch. Kamu boleh melewatinya jika tidak sedang mempelajari
    NLP atau IndoBERT.

Menerapkan PyTorch dan Hugging Face pada sebuah penelitian: mengadaptasi **IndoBERT** ke bahasa **Kaili Ledo**, lalu
membandingkannya dengan IndoBERT tanpa adaptasi. Contoh tugasnya adalah analisis sentimen.

## Sebelum mulai

Baca dulu bab [Extra: IndoBERT](../indobert/index.md) untuk dasar NLP, BERT, dan Hugging Face yang lebih rinci.

Bab ini disusun untuk pemula di bidang NLP, tetapi menganggap kamu sudah memahami
[training loop](../pytorch-workflow/training-loop.md), [klasifikasi](../pytorch-classification/index.md), dan
[transfer learning](../pytorch-transfer-learning/apa-itu-transfer-learning.md). Bacalah berurutan, karena tiap sub-bab
memakai istilah dari sub-bab sebelumnya.

!!! note "Tentang hasil"
    Halaman ini tidak memuat skor model. Hasil bergantung pada datamu dan harus diisi setelah percobaan dijalankan.

## Isi bab

### Pengantar

1. [Pengantar NLP](pengantar-nlp.md)
2. [Bahasa Kaili Ledo](bahasa-kaili-ledo.md)
3. [Rancangan Penelitian](rancangan-penelitian.md)

### Menyiapkan data

4. [Mengumpulkan Data](mengumpulkan-data.md)
5. [Membersihkan Data](membersihkan-data.md)
6. [Pelabelan](pelabelan.md)
7. [Membagi Data](membagi-data.md)

### Dasar teks

8. [Tokenisasi](tokenisasi.md)
9. [Padding dan Truncation](padding-truncation.md)

### Konsep BERT

10. [Embedding](embedding.md)
11. [Self-Attention](self-attention.md)
12. [Arsitektur BERT](arsitektur-bert.md)
13. [Masked Language Modeling](masked-language-modeling.md)
14. [IndoBERT](indobert.md)

### Praktik

15. [Hugging Face](hugging-face.md)
16. [Baseline](baseline.md)
17. [Adaptasi IndoBERT](adaptasi-indobert.md)
18. [Fine-Tuning](fine-tuning.md)

### Evaluasi

19. [Metrik](metrik.md)
20. [Membandingkan Model](membandingkan-model.md)
21. [Analisis Kesalahan](analisis-kesalahan.md)
22. [Simpan dan Demo](simpan-demo.md)

### Penutup

23. [Latihan](latihan.md)
24. [Rangkuman](rangkuman.md)
