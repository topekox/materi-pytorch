# Fine-Tuning

## Learning objectives

- Menjalankan model B.
- Memahami pengaturan *fine-tuning*.
- Menangani kelas yang tidak seimbang.

## Menjalankan model B

```python
from latih import jalankan

for seed in [1, 2, 3]:
    print(jalankan("model/indobert-ledo", "model-b", seed))
```

Perhatikan peringatan saat model dimuat. Bagian `classifier` memang baru. Jika `bert.pooler` juga dilaporkan baru pada
salah satu model saja, perbandingan menjadi kurang adil dan perlu disamakan.

## Pengaturan penting

| Pengaturan | Nilai awal | Alasan |
| --- | --- | --- |
| Learning rate | 2e-5 | kecil agar pengetahuan lama tidak cepat tertimpa |
| Optimizer | AdamW (bawaan `Trainer`) | umum untuk transformer |
| Warmup | beberapa persen dari total langkah | learning rate naik bertahap di awal |
| Batch size | 16 | sesuaikan dengan memori GPU |
| Epoch | 3 sampai 5 | pantau data validasi |

Jumlah langkah per epoch adalah jumlah data latih dibagi *batch size*, dibulatkan ke atas. Untuk 800 data dan batch 16
ada 50 langkah, atau 250 langkah dalam 5 epoch.

## Kelas tidak seimbang

Jika satu kelas jauh lebih banyak, model cenderung menebaknya. Salah satu caranya memberi **bobot kelas**:

$$
w_c = \frac{N}{K \times n_c}
$$

$N$ jumlah data, $K$ jumlah kelas, dan $n_c$ jumlah data kelas $c$. Untuk 50 positif, 20 negatif, dan 30 netral,
bobotnya kira-kira 0,667, 1,667, dan 1,111.

```python
import torch
from torch.nn.functional import cross_entropy
from transformers import Trainer

class TrainerBerbobot(Trainer):
    def __init__(self, *args, bobot, **kwargs):
        super().__init__(*args, **kwargs)
        self.bobot = bobot   # tensor float, urut sesuai ID label

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        label = inputs.pop("labels")
        keluaran = model(**inputs)
        loss = cross_entropy(keluaran.logits, label,
                             weight=self.bobot.to(keluaran.logits.device))
        return (loss, keluaran) if return_outputs else loss
```

Hitung bobot dari data **latih** saja. Jika dipakai, terapkan pada model A dan B.

## Ringkasan

- Model B adalah IndoBERT teradaptasi yang di-*fine-tune* dengan skrip yang sama.
- Bobot kelas membantu saat data tidak seimbang.
