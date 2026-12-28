# Hasil penelitian DETECTAI Indonesia

Delapan eksperimen selesai. Skor di bawah berasal dari data uji setelah konfigurasi dikunci. Tidak ada pemilihan ulang epoch berdasarkan skor uji. CSV test_metrics memuat akurasi, precision, recall, macro-F1, confusion matrix, waktu dan parameter. Semua skor agregat kelas menggunakan rata-rata makro. Positif berarti Gemma.

## Rancangan dan hasil utama

Dari 2.240 teks, seleksi 145 topik dengan dua kelas menyisakan 2.199 teks. Setiap skenario memiliki 1.540 contoh latih, 330 validasi, 329 uji. Total uji per skenario 168 Wikipedia dan 161 Gemma. Seed 42. Dua set uji memiliki komposisi sumber sama dan anggota berbeda. Analisis ini bersifat deskriptif. Jangan menjumlahkan dua set uji sebagai sampel independen.

| Model | F1 acak | F1 lintas label topik | Penurunan (poin) | Salah acak / lintas | Detik acak / lintas |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 99,09 | 96,35 | 2,74 | 3 / 12 | 2,33 / 1,24 |
| CNN | 97,26 | 94,83 | 2,43 | 9 / 17 | 61,61 / 41,96 |
| BiLSTM | 98,18 | 96,96 | 1,22 | 6 / 10 | 371,01 / 181,21 |
| CNN-BiLSTM | 95,44 | 96,05 | -0,61 | 15 / 13 | 313,90 / 144,96 |

Pada uji lintas topik, BiLSTM benar pada dua dokumen lebih banyak daripada LR. Perbedaan 0,61 poin belum cukup untuk menyimpulkan keunggulan umum. BiLSTM menggunakan 1.873.345 parameter dibandingkan 31.060 koefisien termasuk intersep LR. Waktu jaringan mencakup pengukuran tiap epoch. Waktu LR mencakup fit TF-IDF dan klasifikasi. Waktu satu eksekusi CPU bukan benchmark biaya inferensi. Untuk keterbatasan komputasi, LR adalah pilihan yang masuk akal.

## Arsitektur dan ablasi

Urutan 256 token. PAD 0, UNK 1. Kosakata dilatih per skenario. Embedding 128, konvolusi valid tiga token dengan 64 filter, BiLSTM 32 unit per arah, max pooling atas posisi valid, dense 32 ReLU, dropout 0,3 dan satu logit. Panjang valid dikurangi dua setelah konvolusi. BiLSTM memakai packed sequence. Sigmoid saat prediksi dengan ambang 0,5. Adam 0,001, batch 32, BCEWithLogitsLoss, maksimal 15 epoch, patience 3. Model dipilih saat loss validasi minimum.

| Lapisan model hybrid | Bentuk per teks | Aktivasi | Parameter acak / lintas |
|---|---|---|---:|
| Embedding | 256 x 128 | lookup | 1.825.408 / 1.829.760 |
| Conv1D | 254 x 64 | ReLU | 24.640 |
| BiLSTM | hingga 254 x 64 | sigmoid dan tanh internal | 25.088 |
| Max pooling | 64 | maksimum | 0 |
| Dense | 32 | ReLU | 2.080 |
| Dropout | 32 | - | 0 |
| Output | 1 | sigmoid saat inferensi | 33 |
| Total | | | 1.877.249 / 1.881.601 |

CNN tanpa BiLSTM memakai pooling tepat setelah konvolusi. BiLSTM tanpa CNN menerima embedding 128 secara langsung. Dengan demikian, ablasi juga mengubah dimensi input rekuren dan jumlah parameter. Selisih di bawah mengukur perubahan konfigurasi secara keseluruhan.

- Menambahkan CNN sebelum BiLSTM berkaitan dengan perubahan F1 -2,74 poin pada acak dan -0,91 pada lintas topik.
- Menambahkan BiLSTM sesudah CNN berkaitan dengan -1,82 poin pada acak dan +1,22 pada lintas topik. Pada lintas topik, hybrid membetulkan 10 kesalahan CNN tetapi membuat 6 kesalahan baru.
- Selisih hybrid lintas topik terhadap acak +0,61 poin hanya setara selisih dua kesalahan. OOV uji 4,672% acak dan 6,831% lintas. Satu seed dan contoh berbeda membatasi interpretasi.

## Pembelajaran dan overfitting

Epoch terpilih acak / lintas adalah 7 / 5 untuk CNN, 14 / 5 untuk BiLSTM dan 10 / 3 untuk hybrid. Lihat loss_curves.png. Pada hybrid lintas topik, loss latih dari epoch 3 ke 6 turun dari 0,0370 ke 0,0025 sementara loss validasi naik dari 0,2693 ke 0,4237. Ini indikasi overfitting. BiLSTM lintas topik juga memperlihatkan kenaikan loss validasi dari 0,2129 ke 0,3171 antara epoch 5 dan 8. Pada acak, loss BiLSTM membaik hingga epoch 14. Tidak ada bukti kuat underfitting dari kurva latih. Skor validasi hybrid lintas topik 89,98% lebih rendah dari skor uji 96,05%. Kedua kelompok topik berbeda, dan model tidak dilatih ulang pada validasi.

## Telaah kesalahan hybrid lintas topik

Enam Wikipedia dianggap AI dan tujuh Gemma dianggap Wikipedia. ID mengacu pada posisi rekaman CSV asli mulai satu. Contoh dipilih untuk menunjukkan variasi pola. Probabilitas adalah keluaran model, tidak dikalibrasi. Dugaan berikut perlu diuji secara terpisah.

| ID | Aktual | P(AI) | Observasi dan hipotesis |
|---|---|---:|---|
| 1261 | Gemma | 0,060 | Definisi kota pintar menyertakan padanan Inggris dan singkatan dalam kurung. Format ensiklopedis mungkin mengarahkan ketiga jaringan ke Wikipedia. LR benar. |
| 682 | Gemma | 0,158 | Penjelasan atmosfer berurutan dari troposfer menyerupai paparan faktual buku ajar. Hanya BiLSTM yang benar. |
| 198 | Gemma | 0,298 | Definisi atmosfer dan rincian lapisan memakai istilah teknis. CNN dan hybrid salah. Kemiripan dengan 682 menunjukkan perlunya meninjau keluarga contoh ini. |
| 2025 | Wikipedia | 0,986 | Definisi abstrak teori pembelajaran disusul daftar konsep umum. Semua model salah dengan hybrid sangat yakin. Label topiknya justru teori empati sosial. |
| 79 | Wikipedia | 0,884 | Pengantar manajemen mutu merinci tiga komponen secara paralel. Struktur daftar mungkin menyerupai jawaban generatif. Hanya BiLSTM benar. |
| 1074 | Wikipedia | 0,502 | Uraian mangrove hanya sedikit melewati ambang. Model lain benar. Label konsumerisme tidak cocok dengan isi. |
| 1998 | Wikipedia | 0,877 | Daftar kegunaan tumbuhan bergaya rangkuman. Ketiga jaringan salah. Label mitologi Nordik tidak sesuai isi. |

## Batasan dan tindak lanjut

Pemisahan 139 kelompok menjamin label topik dan padanan terdaftar tidak tumpang tindih. Sebagian label topik kurang sesuai dengan isi. Frasa label topik persis muncul pada 15/168 Wikipedia dan 113/161 Gemma di uji lintas topik. Ini pemeriksaan deskriptif, bukan ukuran validitas semantik. Metadata tidak dimasukkan ke model. Sumber juga melekat pada kelas. Jangan gunakan hasil untuk menuduh seseorang memakai AI.

Tiga ide skripsi yang layak diuji secara independen adalah (1) anotasi ulang topik oleh dua penilai dan pengujian ulang lintas topik, (2) evaluasi lintas keluarga LLM dengan pasangan sumber manusia yang sebanding, (3) kalibrasi ambang dan opsi abstain untuk mengurangi salah tuduh pada tulisan manusia. Pengulangan dengan beberapa seed dan kelompok uji diperlukan untuk mengukur ketidakpastian.

OpenAI Codex membantu penelusuran literatur, perancangan penelitian, pengolahan data, penulisan dan perbaikan kode, pelatihan dan evaluasi model, interpretasi hasil, pembuatan gambar, dokumentasi repositori, serta penyusunan dan penyuntingan naskah.
