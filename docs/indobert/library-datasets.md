# Library datasets

## Learning objectives

- Membuat data latihan kecil dalam format CSV.
- Memuat dan membagi data dengan `datasets`.
- Memahami fungsi `map`.

## Format data

Klasifikasi teks hanya memerlukan dua kolom:

```text
text,label
makanan di warung ini enak sekali,2
```

Labelnya angka: 0 negatif, 1 netral, 2 positif.

## Membuat data mini

Supaya bisa langsung mencoba, kita buat data tiruan dari gabungan kata.

```python
import csv

tempat = ["warung ini", "kafe itu", "toko sebelah", "hotel kemarin", "kantin kampus",
          "restoran baru", "bengkel itu", "salon ini", "pasar lama", "apotek depan"]
pola = {
    0: ["pelayanan {} lambat sekali", "saya kecewa dengan {}", "{} kotor dan mahal"],
    1: ["{} buka pukul delapan", "saya lewat di depan {}", "alamat {} di jalan utama"],
    2: ["pelayanan {} ramah sekali", "saya puas dengan {}", "{} bersih dan murah"],
}

baris = [(p.format(t), label) for label, daftar in pola.items() for p in daftar for t in tempat]
with open("ulasan.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["text", "label"])
    w.writerows(baris)

print("Jumlah data:", len(baris))
print(baris[0])
```

```text title="Output"
Jumlah data: 90
('pelayanan warung ini lambat sekali', 0)
```

!!! warning "Data mini hanya untuk menguji kode"
    Kalimatnya berpola sama, sehingga skor tinggi pada data ini **tidak bermakna**. Untuk hasil sungguhan, ganti
    `ulasan.csv` dengan data nyata yang berlabel.

## Memuat dan membagi

```python
from datasets import load_dataset, DatasetDict

data = load_dataset("csv", data_files="ulasan.csv")["train"]
data = data.class_encode_column("label")     # agar bisa dibagi seimbang

a = data.train_test_split(test_size=0.2, seed=42, stratify_by_column="label")
b = a["test"].train_test_split(test_size=0.5, seed=42, stratify_by_column="label")
data = DatasetDict(train=a["train"], validation=b["train"], test=b["test"])
print(data)
```

Dari 90 data, hasilnya 72 latih, 9 validasi, dan 9 uji. `stratify_by_column` menjaga perbandingan kelas di setiap bagian.

`load_dataset` memberi nama "train" pada data CSV tunggal. Itu hanya nama bawaan, bukan tanda bahwa data sudah dibagi.

## Memproses dengan map

`map` menjalankan sebuah fungsi ke seluruh data dan menyimpan hasilnya sebagai kolom baru.

```python
data = data.map(lambda contoh: {"jumlah_kata": len(contoh["text"].split())})
print(data["train"][0])
```

Dengan `batched=True`, fungsi menerima banyak contoh sekaligus. Ini lebih cepat untuk tokenisasi, dan kita pakai di
sub-bab berikutnya.

## Selalu lihat datanya

Sebelum melatih, periksa hal berikut:

- beberapa contoh acak dari tiap label,
- jumlah data per kelas,
- teks kosong atau ganda,
- label yang jelas keliru.

## Ringkasan

- Data cukup berupa kolom `text` dan `label`.
- `load_dataset` memuat, `train_test_split` membagi, dan `map` memproses.
- Data mini berguna untuk menguji kode, bukan mengukur mutu model.
