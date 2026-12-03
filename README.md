# ComputerVision-TrainingSeat

Proyek UAS Computer Vision: **deteksi kursi kosong dan kursi terisi** dengan YOLO26 (Ultralytics).

Kelas yang dideteksi:

| id | kelas | arti |
|---|---|---|
| 0 | `kursi_kosong` | kursi tanpa orang duduk (kursi berisi barang tanpa orang tetap dihitung kosong) |
| 1 | `kursi_terisi` | ada orang yang duduk di kursi |

## Tujuan: M0 vs M1 vs M2

| Model | Isi |
|---|---|
| **M0** | `yolo26s.pt` pra-latih COCO **apa adanya**. COCO cuma punya kelas `chair`, jadi M0 tidak bisa membedakan kosong dan terisi. |
| **M1** | Baseline hasil fine-tune di data kami: `yolo26s`, imgsz 640, 100 epoch, patience 30, batch 16, **2 seed** (0 dan 1). |
| **M2** | Model terbaik dari percobaan perbaikan (E1 tambah data publik, E2 imgsz 960, E3 model `yolo26m`, E4 gabungan yang membantu). M2 **dipilih dari val**, lalu diulang dengan seed ke-2. Test hanya dipakai **sekali** di akhir. |

## Isi repo

```
notebooks/
├── split_akhir_v3.ipynb    # 1. bagi dataset train / val / test (per video/foto, anti bocor)
├── training_uas_v3.ipynb   # 2. M0, M1 (2 seed), E1–E4, pilih M2, evaluasi test sekali
└── demo_uas_v2.ipynb       # 3. demo M0 vs M2 berdampingan, hitung manual, kecepatan, kesalahan M2
gambar/                     # beberapa gambar hasil yang disalin dari runs_uas_v3 di Drive
```

Hanya tiga notebook ini yang dipakai untuk hasil akhir. Notebook percobaan lama (versi split/training sebelumnya, auto-label, dsb.) sengaja tidak dimasukkan.

> **Catatan:** notebook di repo ini **tidak menyimpan output** (sel belum dijalankan). Hasil lengkap (bobot model, tabel, gambar, video) ada di Google Drive, folder `runs_uas_v3/` (lihat struktur di bawah). Ringkasan hasil dan beberapa gambar penting ada di bagian **Hasil** di bawah.

## ⚠️ Baca dulu sebelum menjalankan

Training di `training_uas_v3.ipynb` memakan waktu **berjam-jam** di GPU T4 Colab (M1 dua seed, tiga percobaan, E4 gabungan, dan M2 seed ke-2), dan kuota GPU Colab gratis bisa habis di tengah jalan.
**Kalau cuma mau lihat hasilnya, tidak perlu menjalankan ulang.** Cukup buka output yang sudah ada di folder `runs_uas_v3/` di Drive.

## Hasil (set test, dievaluasi sekali)

Angka dari `runs_uas_v3/tabel_test_M0_M1_M2.csv`. M1 dan M2 = rata-rata 2 seed (± std). M2 = `E4_gabungan` (yolo26m, imgsz 960, batch 8) yang dipilih dari val.

| Model | Kelas | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| M0 | semua kelas | 0.338 | 0.258 | 0.283 | 0.191 |
| M1 | semua kelas | 0.516 ± 0.010 | 0.325 ± 0.023 | 0.359 ± 0.012 | 0.198 ± 0.011 |
| M2 | semua kelas | 0.521 ± 0.019 | 0.381 ± 0.004 | **0.398 ± 0.006** | **0.240 ± 0.004** |
| M0 | kursi_kosong | 0.676 | 0.516 | 0.566 | 0.382 |
| M2 | kursi_kosong | 0.677 ± 0.014 | 0.500 ± 0.009 | 0.562 ± 0.004 | 0.356 ± 0.001 |
| M0 | kursi_terisi | 0 | 0 | 0 | 0 |
| M1 | kursi_terisi | 0.375 ± 0.008 | 0.217 ± 0.015 | 0.218 ± 0.019 | 0.106 ± 0.015 |
| M2 | kursi_terisi | 0.364 ± 0.025 | 0.262 ± 0.000 | 0.235 ± 0.007 | 0.124 ± 0.010 |
| M0 | kursi (gabungan) | 0.712 | 0.504 | 0.585 | 0.392 |
| M2 | kursi (gabungan) | 0.662 ± 0.005 | 0.499 ± 0.006 | 0.555 ± 0.005 | 0.345 ± 0.001 |

M0 tidak bisa mendeteksi `kursi_terisi` sama sekali (COCO cuma punya `chair`). Kalau cuma menghitung "ada kursi atau tidak" (gabungan), M0 masih sedikit lebih baik dari M2.

### Kurva training

| M1 (seed 0) | M2 (E4_gabungan) |
|---|---|
| ![M1 results](gambar/M1_results.png) | ![M2 results](gambar/M2_results.png) |

### Confusion matrix di test (normalisasi)

| M1 (seed 0) | M2 (E4_gabungan) |
|---|---|
| ![M1 confusion matrix](gambar/M1_test_confusion_matrix.png) | ![M2 confusion matrix](gambar/M2_test_confusion_matrix.png) |

### Kurva Precision-Recall M2 di test

![M2 PR curve](gambar/M2_test_PR_curve.png)

### Demo M0 vs M2 (video baru, belum pernah dilihat model)

Kiri M0 (COCO, kelas `chair`), kanan M2 (hijau = kosong, merah = terisi).

![Demo 1](gambar/demo_M0_vs_M2_1.jpg)
![Demo 2](gambar/demo_M0_vs_M2_2.jpg)

### Contoh kesalahan M2 di test

Dikelompokkan per jenis: terlewat, salah_kelas, kotak_tidak_pas, deteksi_palsu (kotak putih = label).

![Galeri kesalahan M2](gambar/galeri_kesalahan_M2.jpg)

## Kebutuhan

- **Google Colab** dengan **GPU T4** (Runtime → Change runtime type → T4 GPU). `split_akhir_v3` cukup pakai CPU.
- **Google Drive** (notebook me-mount Drive dan membaca/menulis ke `MyDrive`).
- Library: **Ultralytics 8.4.225** dan **PyTorch 2.14.1** (CUDA 13.0, Tesla T4). Ini versi yang tercatat di `runs_uas_v3/versi.txt` saat training final.
  Notebook menjalankan `pip install -q ultralytics` (versi terbaru). Kalau mau hasil yang sama persis, ganti jadi `pip install -q ultralytics==8.4.225`.
- Library lain yang dipasang di notebook: `pyyaml`, `pillow`, `tabulate`, `pillow-heif` (untuk foto HEIC di demo).
- Export dataset dari **Roboflow** (format YOLOv8) yang labelnya sudah dicek.
- (Opsional) paket tutorial dosen `cv-yolo-tutorial` di My Drive, untuk `06_dataset/periksa_dataset.py` di `split_akhir_v3`.

## Struktur folder di Google Drive

```
MyDrive/
├── data_kampus/
│   ├── batch_2/foto_baru.csv          # tanggal tiap foto batch 2 (dipakai untuk menentukan test)
│   ├── final/
│   │   ├── roboflow_export.zip        # export Roboflow (kalau tidak pakai link)
│   │   ├── dataset.zip                # HASIL split_akhir_v3 → dipakai training & demo
│   │   ├── pembagian_final.csv        # daftar gambar per split
│   │   └── data_card.md               # draf data card
│   └── demo/                          # video/foto demo baru (belum pernah dilihat model)
├── cv-yolo-tutorial/                  # paket dosen (opsional)
└── runs_uas_v3/                       # SEMUA hasil training & demo
    ├── versi.txt                      # versi ultralytics / torch / GPU
    ├── M0_test.csv, M0_gagal/         # hasil M0 di test + contoh gagal
    ├── M1_seed0/, M1_seed1/           # baseline
    ├── E1_data_publik/, E2_imgsz960/, E3_model_m/, E4_gabungan/
    ├── M2_seed1/                      # M2 diulang dengan seed ke-2
    ├── M2_pilihan.json                # run mana yang jadi M2
    ├── tabel_percobaan.csv            # tabel semua percobaan (val)
    ├── tabel_test_M0_M1_M2.csv        # hasil test M0 vs M1 vs M2
    ├── selisih_test.csv               # selisih absolut & relatif
    ├── ambang_demo.json               # confidence demo (puncak F1 di val)
    ├── sumber_publik_E1.csv           # daftar foto publik tambahan E1 + lisensi
    ├── test_*/                        # plot evaluasi test per model
    └── demo/                          # hasil demo_uas_v2
        ├── berdampingan/              # gambar M0 vs M2
        ├── video_M0_vs_M2_*.mp4       # video hasil
        ├── hitung_manual.csv, ringkasan_hitung_manual.csv
        ├── kecepatan.csv
        └── kesalahan_M2/              # contoh kesalahan M2 per jenis
```

Tiap folder run berisi `weights/best.pt`, `results.csv`, plot Ultralytics, dan `_selesai.json` (penanda run sudah selesai).

## Urutan menjalankan

### 1. `split_akhir_v3.ipynb` (CPU cukup)
1. Runtime → CPU → buka Sel 2.
2. Isi `LINK_ROBOFLOW` dengan link export Roboflow **atau** upload zip export ke `MyDrive/data_kampus/final/roboflow_export.zip` dan biarkan `LINK_ROBOFLOW = ""`.
3. Run all.

Hasilnya `MyDrive/data_kampus/final/dataset.zip`. Notebook juga mengecek kebocoran antar split dan syarat UAS (≥1000 gambar, ≥300 objek per kelas, ≥70% data primer, test ≥150 gambar dan hanya data primer).

### 2. `training_uas_v3.ipynb` (GPU T4, lama)
1. Runtime → T4 GPU.
2. Untuk percobaan **E1** (tambah data publik), isi dua link export Roboflow di sel E1 (`ISI_LINK_EXPORT_ROBOFLOW_RJ` dan `ISI_LINK_EXPORT_ROBOFLOW_EMPTY_SEAT`). Link aslinya dihapus dari repo karena berisi key Roboflow.
3. Run all.

Urutannya: A. M0 di test → B. M1 dua seed → C. E1, E2, E3 → D. E4 gabungan (kalau ≥2 percobaan membantu), pilih M2 dari val, M2 seed ke-2 → E. evaluasi test sekali.
Kalau Colab putus, cukup **Run all lagi**: run yang sudah selesai dilewati, yang setengah jalan dilanjutkan dari `last.pt`.

### 3. `demo_uas_v2.ipynb` (GPU T4)
1. Taruh video 1–2 menit atau minimal 30 foto baru di `MyDrive/data_kampus/demo/`.
2. Runtime → T4 GPU → Run all.
3. Isi `hitung_manual.csv` (benar / terlewat / salah untuk M0 dan M2), upload ulang dengan nama yang sama, lalu jalankan sel ringkasannya.

Hasil masuk ke `runs_uas_v3/demo/`.

## Catatan

- Split dataset sempat direvisi (v3): split pertama memakai video kelas sebagai val/test sehingga train hampir tidak punya kondisi kelas. Semua model dilatih ulang dengan split v3.
- Data publik (Roboflow Universe, CC BY 4.0) hanya masuk **train**; val dan test hanya data primer.
