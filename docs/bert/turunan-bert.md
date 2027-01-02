# Turunan BERT

## Learning objectives

- Mengenal model yang mengembangkan gagasan BERT.
- Memahami kelemahan apa yang diperbaiki masing-masing.
- Memilih model sesuai kebutuhan.

## Satu gagasan, banyak perbaikan

```mermaid
flowchart TD
    B["BERT<br/>2018"] --> R["RoBERTa<br/>dilatih lebih matang"]
    B --> A["ALBERT<br/>parameter lebih sedikit"]
    B --> D["DistilBERT<br/>lebih kecil dan cepat"]
    B --> E["ELECTRA<br/>tugas pre-training lain"]
    B --> S["Sentence-BERT<br/>vektor kalimat"]
    B --> I["IndoBERT<br/>bahasa Indonesia"]
```

## RoBERTa: resepnya diperbaiki

Arsitekturnya hampir tidak berubah. Kesimpulan papernya: BERT **belum dilatih secara optimal**.

| | BERT | RoBERTa |
| --- | --- | --- |
| Data | 16 GB teks | lebih dari 160 GB teks |
| Batch | 256 | sampai 8.000 |
| Masking | dibuat sekali di awal | berubah setiap kali dibaca |
| NSP | ya | tidak |
| Vocabulary | 30 ribu, WordPiece | 50 ribu, BPE tingkat byte |

Pelajarannya berlaku umum: sebelum mengganti arsitektur, periksa dulu apakah model yang ada sudah dilatih dengan baik.

## ALBERT: parameter dipakai bersama

ALBERT memakai dua cara penghematan.

**Satu encoder dipakai berulang.** Dua belas lapisan memakai bobot yang sama. **Embedding difaktorkan.** Tabel V × 768 dipecah
menjadi V × 128 dan 128 × 768.

```python
V, H, E = 30000, 768, 128
print("Embedding biasa    :", V * H)
print("Embedding difaktor :", V * E + E * H)
print("12 encoder terpisah:", 12 * 7_087_872)
print("1 encoder bersama  :", 7_087_872)
```

```text title="Output"
Embedding biasa    : 23040000
Embedding difaktor : 3938304
12 encoder terpisah: 85054464
1 encoder bersama  : 7087872
```

Hasilnya, ALBERT base hanya memiliki 12 juta parameter dibandingkan 108 juta pada BERT base (menurut tabel di papernya).

!!! note "Parameter sedikit tidak berarti cepat"
    Input tetap melewati 12 lapisan, hanya saja bobotnya sama. Ukuran berkasnya kecil, tetapi jumlah perhitungannya hampir
    sama dengan BERT.

## DistilBERT: belajar dari guru

*Knowledge distillation* melatih model kecil (murid) agar meniru keluaran model besar (guru). Murid tidak hanya belajar jawaban
yang benar, tetapi juga **seberapa yakin** guru pada pilihan lain. Jika guru memberi "kopi" 0,6 dan "teh" 0,3, murid belajar
bahwa "teh" juga masuk akal.

DistilBERT memakai separuh jumlah encoder, yaitu 6. Papernya melaporkan model 40% lebih kecil, 60% lebih cepat, dan
mempertahankan 97% kemampuan memahami bahasa. Pilihan yang baik untuk perangkat terbatas.

## ELECTRA: mendeteksi kata palsu

MLM hanya belajar dari 15% token. ELECTRA mengganti tugasnya: sebagian token diganti oleh model kecil dengan kata yang
**masuk akal**, lalu model utama menentukan apakah tiap token **asli atau pengganti**.

```text
asli     : koki itu memasak makanan
diganti  : koki itu memakan makanan
jawaban  : asli asli pengganti asli
```

Setiap token memberi sinyal belajar, bukan hanya 15%. Dengan biaya hitung yang sama, belajarnya lebih efisien.

## Ringkasan perbandingan

| Model | Yang diubah | Pilih jika |
| --- | --- | --- |
| BERT | - | butuh acuan yang paling banyak dibahas |
| RoBERTa | resep dan data | mengutamakan hasil |
| ALBERT | berbagi parameter | ukuran berkas harus kecil |
| DistilBERT | jumlah lapisan | butuh cepat |
| ELECTRA | tugas pre-training | ingin pre-training dengan sumber daya terbatas |
| Sentence-BERT | tujuan *fine-tuning* | mencari kalimat yang mirip |
| IndoBERT | bahasa | teksnya bahasa Indonesia |

Hampir semuanya dipakai dengan kelas `Auto` yang sama. Mengganti model biasanya cukup dengan mengganti namanya.

!!! warning "Perbedaan kecil yang menjebak"
    RoBERTa memakai `<s>`, `</s>`, dan `<mask>`, bukan `[CLS]`, `[SEP]`, dan `[MASK]`. DistilBERT dan RoBERTa tidak memakai
    segmen. Gunakan `tokenizer.mask_token` dan `**batch`, jangan menulis token khusus sendiri.

## Latihan

Aplikasi di ponsel perlu mengklasifikasikan teks dengan cepat, dan ukuran berkas bukan masalah. ALBERT atau DistilBERT?

??? success "Jawaban"
    DistilBERT, karena lapisannya lebih sedikit sehingga perhitungannya berkurang. ALBERT menghemat ukuran berkas, bukan
    waktu hitung.

## Ringkasan

- RoBERTa memperbaiki cara melatih, ALBERT menghemat parameter, DistilBERT memangkas lapisan, dan ELECTRA mengganti tugas.
- Jumlah parameter dan kecepatan adalah dua hal yang berbeda.
- IndoBERT menerapkan gagasan yang sama untuk bahasa Indonesia.
