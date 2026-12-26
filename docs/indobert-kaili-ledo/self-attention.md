# Self-Attention

## Learning objectives

- Memahami gagasan *self-attention*.
- Menghitung contoh kecil *attention*.

## Gagasannya

Arti sebuah kata bergantung pada kata lain. Pada "ular itu punya bisa", kata "ular" membantu menentukan arti "bisa".
**Self-attention** membuat tiap token "melihat" semua token dalam kalimat, lalu mengambil informasi terbanyak dari yang
paling relevan.

## Query, key, value

Dari tiap embedding dibuat tiga vektor:

| Vektor | Analogi |
| --- | --- |
| Query ($Q$) | apa yang saya cari |
| Key ($K$) | label yang saya tawarkan |
| Value ($V$) | isi yang saya berikan |

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

## Contoh hitungan

Satu query $q = [1, 0]$, dua token dengan $k_1 = [1, 0]$, $k_2 = [0, 1]$, $v_1 = [2, 0]$, $v_2 = [0, 2]$, dan $d_k = 2$.

| Langkah | Token 1 | Token 2 |
| --- | --- | --- |
| Skor $q \cdot k$ | 1 | 0 |
| Dibagi $\sqrt{2}$ | 0,707 | 0 |
| Softmax | 0,670 | 0,330 |

Hasilnya $0{,}670 \cdot v_1 + 0{,}330 \cdot v_2 = [1{,}34,\ 0{,}66]$. Token 1 lebih mirip dengan query, sehingga
pengaruhnya lebih besar.

## Multi-head attention

BERT menjalankan beberapa *attention* sekaligus (*head*), sehingga tiap head bisa memperhatikan hubungan yang berbeda.
Penjelasan dan kodenya ada di [Multi-Head Attention](../pytorch-paper-replicating/multi-head-attention.md). Bagian
`attention mask` membuat token `[PAD]` mendapat bobot nol.

## Ringkasan

- *Self-attention* menghubungkan tiap token dengan token lain.
- Bobotnya didapat dari kecocokan query dan key, lalu dipakai untuk mencampur value.
