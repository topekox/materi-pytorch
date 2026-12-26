# Membersihkan Data

## Learning objectives

- Menghapus bagian teks yang mengganggu.
- Menghapus duplikat.
- Menyimpan satu kalimat per baris.

## Apa yang dibersihkan?

| Masalah | Tindakan |
| --- | --- |
| Alamat web, tag HTML | dihapus |
| Nama pengguna dan nomor telepon | dihapus atau diganti penanda |
| Spasi berlebih | dirapikan |
| Baris berbahasa lain sepenuhnya | diperiksa penutur, lalu dibuang |
| Kalimat ganda | simpan satu saja |

Jangan "memperbaiki" ejaan Ledo tanpa aturan yang disepakati penutur. Catat setiap aturan pembersihan.

## Kode pembersihan

```python
import re
import unicodedata

def bersihkan(teks):
    teks = unicodedata.normalize("NFC", teks)      # samakan cara penulisan karakter
    teks = re.sub(r"<[^>]+>", " ", teks)           # tag HTML
    teks = re.sub(r"https?://\S+", " ", teks)      # alamat web
    teks = re.sub(r"@\w+", " ", teks)              # nama pengguna
    teks = re.sub(r"\+?\d[\d\s-]{8,}\d", " ", teks)  # nomor telepon
    return re.sub(r"\s+", " ", teks).strip()

terlihat, hasil = set(), []
with open("ledo_korpus_mentah.txt", encoding="utf-8") as f:
    for baris in f:
        teks = bersihkan(baris)
        kunci = teks.lower()
        if teks and kunci not in terlihat:
            terlihat.add(kunci)
            hasil.append(teks)

with open("ledo_korpus.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(hasil))
```

Kode ini menganggap satu baris berisi satu kalimat. Jika sumbernya berupa paragraf, pecah dulu menjadi kalimat dan
periksa hasilnya.

Setelah menjalankan kode, **baca sampel acak** hasilnya. Aturan otomatis bisa menghapus bagian yang penting.

## Ringkasan

- Bersihkan seperlunya dan catat aturannya.
- Duplikat harus dihapus **sebelum** data dibagi.
- Selalu periksa hasil secara manual.
