# Clustering Ulasan Tokopedia

**Hasil Skripsi** membuka agregat run penelitian tanpa unggahan: rating mentah dan bersih, alasan 361 ulasan tidak dipakai, WCSS, Silhouette, dan evaluasi setiap klaster untuk K = 2–6. K = 6 tetap skenario sementara, bukan keputusan final. Pemilih K hanya mengganti tampilan. Silhouette per klaster adalah rata-rata koefisien anggotanya, bukan akurasi.

**Eksplorasi CSV** punya demo sintetis. Untuk teks mentah, tampilkan token awal, hasil penyaringan stopword Sastrawi, stemming, dan alasan baris disimpan atau dikeluarkan. Untuk CSV berkolom `cluster_id`, lihat label yang sudah ada atau pilih hitung ulang terpisah. Teks `clean_text` tidak perlu dibersihkan dua kali. TF-IDF dibatasi 1.000 fitur, K-Means memakai seed 42 dan 10 inisialisasi. Hasil eksperimen baru dapat berbeda antar data atau versi scikit-learn. CSV UTF-8 berkoma, maksimal 2 MB, 6.500 baris, 40 kolom, dan 8.000 karakter per sel. Pakai CSV sintetis untuk demo di web, bukan data pribadi. Saat file K6 yang cocok dengan lampiran diunggah, app langsung menghitung ulang dari `clean_text` untuk K = 3. Ubah K sesuai kebutuhan, atau pilih **Lihat label dari CSV** untuk membuka pembagian lama. Perhitungan memakai teks yang sudah bersih, tanpa mengulang Sastrawi. Teks, contoh ulasan, dan kata berbobot dari file itu tidak ditampilkan. Unduhan hitung ulang hanya memuat nomor rekaman, label baru, dan koefisien Silhouette. Berkas tetap dikirim ke server saat diunggah.

## Jalankan lokal

Dari direktori repo, gunakan Python 3.10–3.12:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Untuk hitung ulang CSV penelitian, pakai Python 3.10–3.12 (scikit-learn 1.6.1) di komputer sendiri: `DAFFA_ALLOW_PRIVATE_CSV=1 python -m streamlit run app.py --server.address=127.0.0.1`. Di Windows CMD, jalankan `set DAFFA_ALLOW_PRIVATE_CSV=1` sebelum perintah Streamlit. Jangan set opsi ini di Cloud. Untuk memperlihatkan angka acuan, buka **Hasil Skripsi**, bukan hasil hitung ulang Cloud. Pengecekan berkas dikenal dan nama kolom identitas di dasbor publik berjalan setelah unggahan diterima, bukan jaminan penyaringan informasi pribadi dalam teks.

Di Streamlit Community Cloud, gunakan `app.py` sebagai entry point; tidak perlu secrets atau dataset. Simpan `hasil_skripsi.json` dan `preprocessing.py` di samping `app.py`.

## Tes

```sh
python -m unittest discover -s tests -v
```
