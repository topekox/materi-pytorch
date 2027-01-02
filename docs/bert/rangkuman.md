# Rangkuman

## Learning objectives

- Meninjau kembali seluruh alur bab.
- Menyimpan angka dan rumus penting di satu tempat.
- Mengetahui langkah berikutnya.

## Satu halaman

```mermaid
flowchart TD
    A["Teks"] --> B["WordPiece, CLS, SEP"]
    B --> C["Embedding token + segmen + posisi"]
    C --> D["12 × encoder"]
    D --> E["Vektor tiap token"]
    D --> F["Pooler dari CLS"]
    E --> G["MLM, NER, tanya jawab"]
    F --> H["NSP, klasifikasi"]
```

Isi satu encoder:

$$
\begin{aligned}
\text{Attention}(Q,K,V) &= \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \\
x' &= \text{LayerNorm}(x + \text{Attention}(x)) \\
x'' &= \text{LayerNorm}(x' + \text{FFN}(x'))
\end{aligned}
$$

## Yang perlu diingat

| Bagian | Inti |
| --- | --- |
| Latar | kata yang sama bisa berbeda arti, sehingga vektornya harus bergantung pada konteks dua arah |
| Embedding | token, segmen, dan posisi dijumlahkan |
| Attention | query dicocokkan dengan key, lalu value dicampur sesuai bobotnya |
| Feed-forward | tiap token mengolah informasinya sendiri; dua pertiga parameter encoder ada di sini |
| Residual dan LayerNorm | *post-norm* pada BERT, *pre-norm* pada ViT |
| MLM | 15% token dipilih, lalu 80/10/10 |
| NSP | berguna di paper BERT, ditinggalkan banyak model sesudahnya |
| Fine-tuning | ganti kepala, latih semuanya dengan *learning rate* kecil |

## Angka penting BERT base

| Hal | Nilai |
| --- | --- |
| Encoder, head, ukuran per head | 12, 12, 64 |
| Ukuran vektor, *feed-forward* | 768, 3.072 |
| Vocabulary, panjang maksimum | 30.522, 512 |
| Parameter embedding | 23.837.184 |
| Parameter satu encoder | 7.087.872 |
| Parameter badan BERT | 109.482.240 |
| Ditambah kepala MLM dan NSP | 110.106.428 |
| *Loss* pre-training awal | sekitar 11 |

## Daftar periksa

- [ ] Tokenizer dan model berasal dari nama yang sama.
- [ ] *Attention mask* diberikan ke model.
- [ ] `model.eval()` dipanggil sebelum prediksi.
- [ ] Label -100 dipakai pada posisi yang tidak dinilai.
- [ ] *Loss* awal dibandingkan dengan $\ln(\text{jumlah kelas})$.
- [ ] Hasil dibandingkan dengan *baseline* sederhana.
- [ ] Percobaan diulang dengan beberapa *seed* jika datanya sedikit.

## Rujukan

- Vaswani dkk. (2017). *Attention Is All You Need*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Devlin dkk. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*.
  [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- Liu dkk. (2019). *RoBERTa*. [arXiv:1907.11692](https://arxiv.org/abs/1907.11692)
- Lan dkk. (2019). *ALBERT*. [arXiv:1909.11942](https://arxiv.org/abs/1909.11942)
- Sanh dkk. (2019). *DistilBERT*. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- Clark dkk. (2020). *ELECTRA*. [arXiv:2003.10555](https://arxiv.org/abs/2003.10555)
- Reimers dan Gurevych (2019). *Sentence-BERT*. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
- Jain dan Wallace (2019). *Attention is not Explanation*. [arXiv:1902.10186](https://arxiv.org/abs/1902.10186)

## Langkah berikutnya

Lanjutkan ke bab [IndoBERT](../indobert/index.md): arsitektur yang sama, kini dengan bahasa Indonesia, Hugging Face, dan
*fine-tuning* sampai selesai.

## Ringkasan

- BERT adalah tumpukan encoder yang dilatih mengisi kata tersembunyi dari konteks dua arah.
- Satu badan yang sama melayani banyak tugas hanya dengan mengganti kepalanya.
- Semua isinya bisa ditulis sendiri dengan PyTorch, sampai jumlah parameternya sama persis.
