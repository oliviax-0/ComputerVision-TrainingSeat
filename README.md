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
```

Hanya tiga notebook ini yang dipakai untuk hasil akhir. Notebook percobaan lama (versi split/training sebelumnya, auto-label, dsb.) sengaja tidak dimasukkan.

> **Catatan:** notebook di repo ini **tidak menyimpan output** (sel belum dijalankan). Semua hasil (bobot model, tabel, gambar, video) ada di Google Drive, folder `runs_uas_v3/` (lihat struktur di bawah).

## ⚠️ Baca dulu sebelum menjalankan

Training di `training_uas_v3.ipynb` memakan waktu **berjam-jam** di GPU T4 Colab (M1 dua seed, tiga percobaan, E4 gabungan, dan M2 seed ke-2), dan kuota GPU Colab gratis bisa habis di tengah jalan.
**Kalau cuma mau lihat hasilnya, tidak perlu menjalankan ulang.** Cukup buka output yang sudah ada di folder `runs_uas_v3/` di Drive.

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
