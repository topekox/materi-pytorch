# Pengenalan Nama

## Learning objectives

- Memahami tugas NER dan skema label BIO.
- Menyelaraskan label kata dengan kepingan WordPiece.
- Menghitung *loss* hanya pada posisi yang tepat.

## Tugasnya

***Named entity recognition* (NER)** menandai nama orang, tempat, dan organisasi di dalam teks. Keputusannya dibuat untuk
**setiap kata**, bukan untuk seluruh kalimat.

| Kata | Siti | Aminah | tinggal | di | Palu |
| --- | --- | --- | --- | --- | --- |
| Label | B-PER | I-PER | O | O | B-LOC |

Skema **BIO**:

- **B-** (*begin*): kata pertama sebuah nama.
- **I-** (*inside*): lanjutan nama yang sama.
- **O** (*outside*): bukan nama.

Mengapa B dan I dibedakan? Agar dua nama yang berdampingan tetap terpisah. Pada "Ani Budi datang", label `B-PER B-PER` berarti
dua orang, sedangkan `B-PER I-PER` berarti satu orang.

## Masalah: kata pecah menjadi kepingan

Label diberikan per kata, tetapi BERT bekerja per kepingan. "Aminah" bisa saja menjadi `ami` dan `##nah`. Kepingan mana yang
diberi label?

Cara yang umum: label diberikan pada **kepingan pertama**, sedangkan sisanya diberi -100 agar diabaikan *loss*.

```python
kepingan = {"Siti": ["siti"], "Aminah": ["ami", "##nah"], "tinggal": ["tinggal"],
            "di": ["di"], "Palu": ["pal", "##u"]}        # contoh pemecahan
nomor = {"O": 0, "B-PER": 1, "I-PER": 2, "B-LOC": 3, "I-LOC": 4}

kata = ["Siti", "Aminah", "tinggal", "di", "Palu"]
label_kata = ["B-PER", "I-PER", "O", "O", "B-LOC"]

token, label = ["[CLS]"], [-100]
for k, l in zip(kata, label_kata):
    for i, p in enumerate(kepingan[k]):
        token.append(p)
        label.append(nomor[l] if i == 0 else -100)
token.append("[SEP]")
label.append(-100)

for t, l in zip(token, label):
    print(f"{t:8} {l}")
```

```text title="Output"
[CLS]    -100
siti     1
ami      2
##nah    -100
tinggal  0
di       0
pal      3
##u      -100
[SEP]    -100
```

Dengan tokenizer Hugging Face, kita tidak perlu menebak pemecahannya. Panggil dengan `is_split_into_words=True`, lalu
`word_ids()` memberi tahu setiap kepingan berasal dari kata ke berapa:

```python
def selaraskan(label_kata, word_ids):
    hasil, sebelumnya = [], None
    for w in word_ids:
        hasil.append(-100 if w is None or w == sebelumnya else label_kata[w])
        sebelumnya = w
    return hasil

# word_ids untuk contoh di atas. None berarti token khusus.
print(selaraskan([1, 2, 0, 0, 3], [None, 0, 1, 1, 2, 3, 4, 4, None]))
```

```text title="Output"
[-100, 1, 2, -100, 0, 0, 3, -100, -100]
```

Hasilnya sama dengan cara manual.

## Modelnya

```python
class BERTToken(nn.Module):
    def __init__(self, bert: ModelBERT, jumlah_label: int):
        super().__init__()
        self.bert = bert
        self.dropout = nn.Dropout(bert.konfig.dropout)
        self.kepala = nn.Linear(bert.konfig.hidden_size, jumlah_label)

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        per_token, _, _ = self.bert(input_ids, token_type_ids, attention_mask)
        return self.kepala(self.dropout(per_token))

model = BERTToken(ModelBERT(KonfigBERT()), jumlah_label=5)
logit = model(torch.randint(1000, 30000, (2, 9)))
print(logit.shape)
```

```text title="Output"
torch.Size([2, 9, 5])
```

Bedanya dengan klasifikasi kalimat hanya satu: yang dipakai adalah `per_token`, bukan `ringkasan`. Untuk *loss*, ratakan dulu:

```python
label = torch.tensor([[-100, 1, 2, -100, 0, 0, 3, -100, -100]] * 2)
loss = nn.functional.cross_entropy(logit.view(-1, 5), label.view(-1), ignore_index=-100)
```

## Metriknya bukan akurasi token

Sebagian besar kata berlabel O. Model yang selalu menebak O bisa mendapat akurasi token tinggi tanpa menemukan satu nama pun.
Karena itu NER dinilai dengan **F1 tingkat entitas**: sebuah nama dianggap benar hanya jika batas **dan** jenisnya tepat.

```python
def ambil_entitas(label):
    hasil, awal, jenis = set(), None, None
    for i, l in enumerate(label + ["O"]):
        lanjut = l.startswith("I-") and l[2:] == jenis
        if jenis and not lanjut:
            hasil.add((jenis, awal, i))
            jenis = None
        if l.startswith("B-"):
            awal, jenis = i, l[2:]
    return hasil

benar = ["B-PER", "I-PER", "O", "O", "B-LOC"]
tebakan = ["B-PER", "O", "O", "O", "B-LOC"]

b, t = ambil_entitas(benar), ambil_entitas(tebakan)
tepat = len(b & t)
presisi, recall = tepat / len(t), tepat / len(b)
akurasi = sum(x == y for x, y in zip(benar, tebakan)) / len(benar)
print("Akurasi token:", akurasi)
print("F1 entitas   :", 2 * presisi * recall / (presisi + recall))
```

```text title="Output"
Akurasi token: 0.8
F1 entitas   : 0.5
```

"Siti" saja tidak sama dengan "Siti Aminah", sehingga entitas itu dihitung salah. Dalam praktik, pakai pustaka seperti
`seqeval` agar hitungannya seragam dengan penelitian lain.

## Latihan

Model menebak `O I-LOC O`. Apa yang janggal?

??? success "Jawaban"
    `I-LOC` muncul tanpa `B-LOC` sebelumnya. BERT menebak tiap token sendiri-sendiri, sehingga urutan yang tidak sah bisa
    muncul. Fungsi `ambil_entitas` di atas mengabaikannya. Cara lain adalah menganggapnya sebagai B, atau menambahkan
    lapisan CRF yang mempelajari urutan label.

## Ringkasan

- NER memakai vektor setiap token dengan label BIO.
- Hanya kepingan pertama yang diberi label. Sisanya dan token khusus diberi -100.
- Nilailah dengan F1 entitas, bukan akurasi token.
