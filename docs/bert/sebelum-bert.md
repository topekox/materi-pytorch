# Sebelum BERT

## Learning objectives

- Mengenal cara mewakili kata sebelum BERT.
- Membedakan vektor statis dan vektor kontekstual.
- Memahami celah yang diisi BERT.

## Tahap 1: satu kata, satu vektor

Model seperti **word2vec** (2013) dan **GloVe** (2014) memberi setiap kata satu vektor. Kata yang sering muncul di
lingkungan serupa mendapat vektor berdekatan, sehingga "kucing" dekat dengan "anjing" dan jauh dari "obeng".

Ini kemajuan besar, tetapi ada kelemahannya: vektor dipilih dari **tabel tetap**, tanpa melihat kalimat.

- "Ular itu punya **bisa**." Artinya racun.
- "Dia **bisa** berenang." Artinya mampu.

Keduanya mendapat vektor yang sama persis, yaitu semacam campuran dari dua arti itu.

![Vektor statis memberi satu vektor untuk kata bisa, vektor kontekstual memberi vektor berbeda tiap kalimat](../assets/images/bert-vektor-kontekstual.svg)

## Tahap 2: membaca berurutan

Agar konteks ikut terbaca, kalimat diolah kata demi kata dengan jaringan **recurrent** seperti LSTM. Jaringan ini menyimpan
ingatan yang diperbarui setiap membaca satu kata.

| Kelebihan | Kekurangan |
| --- | --- |
| Urutan kata diperhitungkan | Harus menunggu kata sebelumnya, sulit dihitung paralel |
| Vektor bergantung pada konteks | Informasi dari kata yang jauh mudah memudar |

**ELMo** (2018) memakai LSTM dua arah yang sudah dilatih lebih dulu sebagai model bahasa. Vektornya kontekstual. Namun model
bahasa arah kiri dan arah kanannya dilatih **terpisah**, lalu hasilnya digabung.

## Tahap 3: Transformer

Paper *Attention Is All You Need* (2017) membuang jaringan recurrent. Setiap kata boleh melihat kata lain **secara
langsung** lewat *attention*, berapa pun jaraknya, dan semuanya dihitung bersamaan.

**GPT** (2018) memakai Transformer dan melatihnya sebagai model bahasa: menebak kata berikutnya dari kata-kata sebelumnya.
Setelah itu modelnya di-*fine-tune* untuk tugas lain. Karena tugasnya menebak kata berikutnya, GPT hanya boleh melihat ke
**kiri**.

## Celah yang tersisa

![Kata yang terlihat oleh model kiri ke kanan, dua model terpisah, dan BERT](../assets/images/bert-arah-konteks.svg)

Bandingkan ketiganya saat mengolah kata "bisa" pada "ular itu punya bisa yang mematikan":

- **Kiri ke kanan**: petunjuk terkuat, "mematikan", tidak terlihat.
- **Dua model terpisah**: kedua sisi terbaca, tetapi masing-masing model tidak pernah melihat kedua sisi sekaligus. Hasilnya
  baru dipertemukan di akhir.
- **BERT**: setiap lapisan melihat kiri dan kanan bersamaan. Paper BERT menyebutnya ***deeply* bidirectional**.

## Mengapa tidak dari dulu dua arah?

Karena tugas latihannya menjadi bocor. Andaikan model diminta menebak kata berikutnya, tetapi ia boleh melihat ke kanan.
Jawabannya sudah terlihat, sehingga tidak ada yang dipelajari.

Pada model berlapis, masalahnya lebih halus. Walaupun kata "bisa" tidak boleh melihat dirinya sendiri, di lapisan pertama
kata "punya" sudah menyerap informasi dari "bisa". Di lapisan kedua, "bisa" mengambil informasi dari "punya", dan dengan itu
melihat dirinya sendiri secara tidak langsung.

BERT mengatasinya dengan mengganti tugas: bukan menebak kata **berikutnya**, melainkan menebak kata yang **sudah
disembunyikan** dari input. Karena kata aslinya memang tidak ada di input, tidak ada yang bisa bocor.

## Perbandingan

| Model | Tahun | Kontekstual | Arah | Arsitektur |
| --- | --- | --- | --- | --- |
| word2vec | 2013 | tidak | - | jaringan dangkal |
| ELMo | 2018 | ya | dua arah, dilatih terpisah | LSTM |
| GPT | 2018 | ya | kiri ke kanan | decoder Transformer |
| BERT | 2018 | ya | dua arah di setiap lapisan | encoder Transformer |

## Latihan

Kata "apel" muncul pada "apel pagi dimulai pukul tujuh" dan "apel merah itu manis". Model mana di tabel yang memberi vektor
sama untuk keduanya? Lalu, untuk kalimat pertama, mengapa model kiri ke kanan kesulitan?

??? success "Jawaban"
    word2vec, karena vektornya dari tabel tetap. Pada kalimat pertama, "apel" ada di awal dan semua petunjuknya ada di
    kanan, sehingga model kiri ke kanan belum punya petunjuk apa pun saat mengolah kata itu.

## Ringkasan

- Vektor statis tidak bisa membedakan arti kata yang sama di kalimat berbeda.
- GPT melihat satu arah, ELMo menggabungkan dua arah yang terpisah.
- BERT melihat dua arah di setiap lapisan, dan itu dimungkinkan dengan menyembunyikan kata yang ditebak.
