# Paper BERT

## Learning objectives

- Mengenal isi penting paper BERT.
- Mengetahui bagian yang perlu dibaca lebih dulu.
- Mengambil saran *fine-tuning* dari paper aslinya.

## Identitas

> Devlin, J., Chang, M.-W., Lee, K., dan Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for
> Language Understanding*. NAACL. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)

## Masalah yang diselesaikan

Model bahasa biasanya membaca satu arah, dari kiri ke kanan. Jika sebuah encoder dibuat membaca dua arah begitu saja, tiap
kata secara tidak langsung bisa "melihat dirinya sendiri", sehingga tugas menebak menjadi terlalu mudah. Solusi paper ini
adalah **menyembunyikan** token yang harus ditebak, yaitu MLM.

## Angka penting

| | BERT base | BERT large |
| --- | --- | --- |
| Jumlah encoder | 12 | 24 |
| Ukuran vektor | 768 | 1024 |
| Jumlah *attention head* | 12 | 16 |
| Parameter | 110 juta | 340 juta |

- **Data pre-training**: BooksCorpus (800 juta kata) dan Wikipedia bahasa Inggris (2.500 juta kata).
- **Vocabulary**: 30.000 token WordPiece.
- **Tugas pre-training**: MLM dan NSP.

## Saran fine-tuning dari paper

Lampiran paper menyebut rentang yang bekerja baik pada semua tugas mereka:

| Pengaturan | Nilai yang disarankan |
| --- | --- |
| Batch size | 16, 32 |
| Learning rate (Adam) | 5e-5, 3e-5, 2e-5 |
| Jumlah epoch | 2, 3, 4 |

Dari sinilah kebiasaan memakai *learning rate* sekitar `2e-5` berasal. Paper itu juga mencatat bahwa dataset besar (lebih dari
100 ribu contoh berlabel) tidak terlalu peka terhadap pilihan ini dibandingkan dataset kecil.

## Cara membaca untuk pemula

1. **Abstrak dan pendahuluan**: apa masalahnya dan apa idenya.
2. **Figure 1 dan Figure 2**: alur pre-training, *fine-tuning*, dan embedding input.
3. **Bagian 3**: BERT, MLM, dan NSP.
4. **Lampiran A.3**: pengaturan *fine-tuning*.
5. Tabel hasil dibaca terakhir.

Lewati dulu bagian yang belum dipahami. Langkah membaca paper secara umum ada di
[Apa itu Paper](../pytorch-paper-replicating/apa-itu-paper.md).

## Latihan

Baca abstraknya, lalu tulis dua kalimat: apa ide utamanya, dan apa buktinya.

## Ringkasan

- Ide utama BERT adalah pre-training dua arah dengan MLM.
- BERT base memiliki 12 encoder, vektor 768, dan 110 juta parameter.
- Paper menyarankan *learning rate* 5e-5, 3e-5, atau 2e-5 dengan 2 sampai 4 epoch.
