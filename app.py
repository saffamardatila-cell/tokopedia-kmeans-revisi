import csv
import io
import json
import os
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn import __version__ as sklearn_version, config_context
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_samples
from threadpoolctl import threadpool_limits

from preprocessing import DROPS, KEPT, MISSING, prepare_raw

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_ROWS = 6500
MAX_COLUMNS = 40
MAX_CELL_CHARS = 8000
K6_UPLOAD_SHA256 = '0c2424d48c130c564f93f3798c5287b42350566055c643ef97a95774f6fba60a'
PRIVATE_UPLOADS = {
    '1433f2e2d659bbe7680a7cb76fc5df6d711bab3bf7ea08d8532742893efd68fd',
    '537f4b50fbe6d93988d37deb768ba5b86a252cfb0c35e1b3cc3cf2bc7c85b4f7',
}
DEMO = b'''ulasan,rating
Paket yang dikirim cepat!,5
Pengiriman paket tepat waktu,5
Kurir paket datang cepat,4
Barang diterima aman,5
Promo diskon belanja menarik,4
Diskon belanja hemat,4
Voucher promo mudah dipakai,5
Kupon diskon belanja gagal,3
Aplikasi mengalami gangguan login,1
Gagal masuk akun aplikasi,1
Akun aplikasi sering keluar,2
Gangguan login aplikasi berulang,2
Paket yang dikirim cepat!,5
Barang,3
!!!,1
'''


def load_summary():
    try:
        return json.loads(Path(__file__).with_name("hasil_skripsi.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fmt(n):
    return f"{n:,}".replace(",", ".")


def pct(n, total):
    return n / total * 100 if total else 0


def chart(frame, x, y, *, line=False, height=180, group=None, target=st):
    # Inline small aggregate datasets; avoid named-data races on chart reruns.
    fields = {"x": {"field": x, "type": "ordinal", "sort": None},
              "y": {"field": y, "type": "quantitative"}}
    if group:
        fields["color"] = {"field": group, "type": "nominal"}
        fields["xOffset"] = {"field": group, "type": "nominal"}
    target.vega_lite_chart(spec={"data": {"values": frame.to_dict("records")}, "height": height,
                                 "mark": {"type": "line", "point": True, "tooltip": True} if line else {"type": "bar", "tooltip": True},
                                 "encoding": fields}, use_container_width=True)


def read_csv(uploaded):
    content = uploaded.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Ukuran CSV melebihi 2 MB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Simpan CSV dengan encoding UTF-8.") from None
    empty = "CSV harus punya header dan setidaknya satu baris data."
    try:
        if "\x00" in text:
            raise csv.Error
        records = (row for row in csv.reader(io.StringIO(text, newline=""), strict=True) if row)
        header = [name.strip() for name in next(records, [])]
        if not header:
            raise ValueError(empty)
        if len(header) > MAX_COLUMNS:
            raise ValueError("CSV dibatasi 40 kolom.")
        if not all(header) or len({name.casefold() for name in header}) != len(header):
            raise ValueError("Gunakan nama kolom yang tidak kosong dan tidak berulang.")
        if any(len(name) > MAX_CELL_CHARS for name in header):
            raise ValueError("Maksimal 8.000 karakter per sel atau nama kolom.")
        rows = []
        for row in records:
            if len(rows) >= MAX_ROWS:
                raise ValueError("CSV dibatasi 6.500 baris data.")
            if len(row) != len(header):
                raise ValueError("Setiap baris harus punya jumlah kolom yang sama dengan header. Pakai pemisah koma.")
            if any(len(value) > MAX_CELL_CHARS for value in row):
                raise ValueError("Maksimal 8.000 karakter per sel atau nama kolom.")
            rows.append([value if value else None for value in row])
    except csv.Error:
        raise ValueError("Berkas tidak bisa dibaca: format CSV tidak valid. Periksa kutip dan pemisah koma.") from None
    if not rows:
        raise ValueError(empty)
    if os.getenv('DAFFA_ALLOW_PRIVATE_CSV') != '1':
        private_headers = {'username', 'nama', 'email', 'phone', 'nomor_telepon', 'review_id', 'raw_record'}
        digest = sha256(content).hexdigest()
        if private_headers.intersection(name.casefold() for name in header) or digest in PRIVATE_UPLOADS:
            raise ValueError('CSV mentah penelitian atau kolom identitas tidak diproses di dasbor publik. Gunakan Hasil Skripsi atau jalankan app lokal.')
    return pd.DataFrame(rows, columns=header)


def show_thesis():
    summary = load_summary()
    if summary is None:
        st.error("Ringkasan hasil skripsi tidak tersedia. Pastikan hasil_skripsi.json ada di samping app.py.")
        return

    st.header("Hasil Skripsi")
    st.caption("Ringkasan agregat dari hasil analisis skripsi. K = 6 adalah skenario visual sementara, bukan K optimal atau keputusan final.")

    raw = summary["raw"]
    clean = summary["clean"]
    k = summary["selected_k"]
    excluded = raw - clean
    evaluation = pd.DataFrame(summary["comparison"]).rename(columns={"k": "K", "inertia": "WCSS", "silhouette": "Silhouette"})
    sil = evaluation.loc[evaluation["K"] == k, "Silhouette"].iloc[0]

    # --- METRICS ---
    a, b, c, d, e = st.columns(5)
    a.metric("Ulasan mentah", fmt(raw))
    b.metric("Setelah preprocessing", fmt(clean))
    c.metric("Dikeluarkan", fmt(excluded))
    d.metric("K skenario", k)
    e.metric("Silhouette", f"{sil:.6f}".replace(".", ","))
    st.caption("Silhouette mendekati nol pada seluruh K yang diuji: pemisahan klaster lemah. Tema adalah interpretasi kelompok, bukan label setiap ulasan.")

    # --- RATING DISTRIBUTION ---
    st.subheader("Distribusi Rating Bintang")
    tab_raw, tab_clean = st.tabs(["Data mentah (6.316)", "Data bersih (5.955)"])
    rating_labels = {"1": "Bintang 1", "2": "Bintang 2", "3": "Bintang 3", "4": "Bintang 4", "5": "Bintang 5"}
    for tab, key, total in ((tab_raw, "rating_raw", raw), (tab_clean, "rating_clean", clean)):
        with tab:
            dist = summary.get(key, {})
            if dist:
                rdf = pd.DataFrame([
                    {"Rating": rating_labels.get(s, s), "Jumlah": v, "Persentase (%)": pct(v, total)}
                    for s, v in sorted(dist.items(), key=lambda x: int(x[0]))
                ])
                chart(rdf, 'Rating', 'Jumlah', height=200)
                st.dataframe(rdf, hide_index=True, column_config={"Persentase (%)": st.column_config.NumberColumn(format="%.2f")})
            else:
                st.info("Data rating tidak tersedia.")

    # --- PREPROCESSING BREAKDOWN ---
    st.subheader("Rincian Preprocessing")
    labels_map = {
        "empty_after_stem": "Kosong setelah stemming",
        "duplicate_clean_text": "Duplikat teks bersih",
        "fewer_than_2_tokens": "Kurang dari dua token",
    }
    steps = pd.DataFrame(summary["dropped"]).rename(columns={"stage": "Tahap", "dropped": "Baris dikeluarkan"})
    steps["Tahap"] = steps["Tahap"].map(labels_map)
    steps["Persentase dari dikeluarkan (%)"] = steps["Baris dikeluarkan"] / excluded * 100
    st.dataframe(steps, hide_index=True, column_config={"Persentase dari dikeluarkan (%)": st.column_config.NumberColumn(format="%.2f")})
    st.caption(f"Total dikeluarkan: {fmt(excluded)} dari {fmt(raw)} ulasan mentah. Sisa {fmt(clean)} ulasan dianalisis.")

    # --- CLUSTER DISTRIBUTION ---
    distribution = pd.DataFrame(summary["clusters"]).rename(columns={"id": "Klaster", "theme": "Tema", "count": "Jumlah ulasan"})
    distribution["Persentase (%)"] = distribution["Jumlah ulasan"] / clean * 100
    st.subheader(f"Distribusi klaster · K = {k}")
    chart(distribution, 'Klaster', 'Jumlah ulasan')
    st.dataframe(distribution, hide_index=True, height=247, column_order=["Klaster", "Tema", "Jumlah ulasan", "Persentase (%)"],
                 column_config={"Persentase (%)": st.column_config.NumberColumn(format="%.2f")})

    # --- K COMPARISON ---
    st.subheader("Perbandingan K = 2–6")
    st.dataframe(evaluation, hide_index=True, height=212, column_config={
        "WCSS": st.column_config.NumberColumn(format="%.2f"),
        "Silhouette": st.column_config.NumberColumn(format="%.6f"),
    })
    left, right = st.columns(2)
    left.caption('Silhouette · lebih tinggi menandakan pemisahan yang lebih baik')
    chart(evaluation, 'K', 'Silhouette', line=True, target=left)
    right.caption('WCSS · cenderung turun saat K bertambah')
    chart(evaluation, 'K', 'WCSS', line=True, target=right)

    partitions = summary.get('partitions')
    if partitions:
        show_saved_evaluation(partitions, evaluation, clean, k)
        st.caption(f"Sumber agregat: run {summary['run_id']}. Tanggal ulasan: {summary['date_range']['start']} sampai {summary['date_range']['end']}, bukan tanggal pengambilan.")


def show_saved_evaluation(partitions, evaluation, total, baseline_k):
    st.subheader('Evaluasi per klaster · hasil tersimpan')
    keys = sorted(map(int, partitions))
    selected = st.selectbox('Lihat pembagian klaster untuk K', keys, index=keys.index(baseline_k), key='saved-k')
    source = partitions[str(selected)]
    score = evaluation.loc[evaluation['K'] == selected].iloc[0]
    st.caption(f"K = {selected}: WCSS {score['WCSS']:.2f} · Silhouette {score['Silhouette']:.6f}. Pilihan ini hanya mengubah tampilan, bukan pilihan K penelitian.")
    if 3 in keys:
        s3 = evaluation.loc[evaluation['K'] == 3, 'Silhouette'].iloc[0]
        best = evaluation.loc[evaluation['Silhouette'].idxmax()]
        st.caption(f"K = 3 memberi tiga grup dengan Silhouette {s3:.6f}. Nilai tertinggi dalam K yang diuji adalah {best['Silhouette']:.6f} pada K = {int(best['K'])}. K = 3 tidak unggul menurut Silhouette; bila dipilih karena tiga grup lebih praktis, jelaskan alasannya terpisah.")
    detail = pd.DataFrame({'Klaster': [r['id'] for r in source], 'Jumlah ulasan': [r['count'] for r in source],
                           'Rata-rata Silhouette': [r['silhouette_mean'] for r in source],
                           'Silhouette negatif': [r['negative'] for r in source],
                           'Kata berbobot': [', '.join(r['terms']) for r in source]})
    detail['Persentase (%)'] = detail['Jumlah ulasan'] / total * 100
    st.dataframe(detail, hide_index=True, column_config={'Rata-rata Silhouette': st.column_config.NumberColumn(format='%.6f'),
                                                       'Persentase (%)': st.column_config.NumberColumn(format='%.2f')})
    st.download_button('Unduh evaluasi per klaster (CSV)', detail.to_csv(index=False), 'evaluasi_klaster.csv', 'text/csv', on_click='ignore')
    cluster = st.selectbox('Lihat distribusi rating klaster', [r['id'] for r in source], key='saved-cluster')
    row = next(r for r in source if r['id'] == cluster)
    ratings = pd.DataFrame({'Rating': [f'Bintang {i}' for i in range(1, 6)], 'Jumlah': row['ratings']})
    chart(ratings, 'Rating', 'Jumlah', height=170)
    st.caption('Rating berasal dari kolom bintang asli. Bukan label sentimen. Silhouette negatif menghitung anggota dengan koefisien di bawah nol.')


def show_ratings(df, kept, columns):
    name = next((columns[key] for key in ('rating', 'bintang', 'score', 'skor') if key in columns), None)
    if name is None:
        return
    valid = pd.to_numeric(df[name], errors='coerce')
    valid = valid.where(valid.isin(range(1, 6)))
    before = valid.value_counts().reindex(range(1, 6), fill_value=0)
    after = valid.loc[kept].value_counts().reindex(range(1, 6), fill_value=0)
    with st.expander('Rating pada CSV yang dibuka'):
        counts = pd.DataFrame({'Rating': range(1, 6), 'Semua baris': before.tolist(), 'Baris dipakai': after.tolist()})
        plot = counts.melt(id_vars='Rating', var_name='Cakupan', value_name='Jumlah')
        chart(plot, 'Rating', 'Jumlah', group='Cakupan', height=165)
        st.dataframe(counts, hide_index=True)
        st.caption(f'Rating kosong atau bukan bilangan bulat 1–5: {int(valid.isna().sum())} baris. Bintang bukan label sentimen.')


def show_saved_labels(df, columns):
    label = df[columns['cluster_id']].fillna('').str.strip()
    keep = label.str.fullmatch(r'(?:0|[1-9][0-9]{0,3})')
    st.subheader('Distribusi label dari CSV')
    st.caption('Klaster diambil apa adanya, bukan hasil hitung ulang. Tidak ada WCSS atau Silhouette resmi dari file ini saja.')
    if not keep.all():
        st.warning(f'{int((~keep).sum())} baris dengan ID klaster tidak valid tidak dimasukkan.')
    if not keep.any():
        st.error('Tidak ada ID klaster bilangan bulat nonnegatif yang valid.')
        return
    labels = label[keep].astype(int)
    counts = labels.value_counts().sort_index()
    if len(counts) > 40:
        st.error('Pratinjau label dibatasi 40 klaster berbeda.')
        return
    table = pd.DataFrame({'Klaster CSV': counts.index, 'Jumlah ulasan': counts.values})
    table['Persentase (%)'] = table['Jumlah ulasan'] / len(labels) * 100
    chart(table, 'Klaster CSV', 'Jumlah ulasan')
    st.dataframe(table, hide_index=True)
    show_ratings(df, labels.index.tolist(), columns)
    st.download_button('Unduh distribusi label (CSV)', table.to_csv(index=False), 'distribusi_label.csv', 'text/csv', on_click='ignore')


def show_exploration():
    st.header('Eksplorasi CSV')
    st.caption('Percobaan terpisah. CSV mentah mengikuti urutan skripsi dengan Sastrawi. Hasil baru tidak mengganti Hasil Skripsi.')
    if sklearn_version != '1.6.1':
        st.caption(f'Skripsi memakai scikit-learn 1.6.1. Runtime ini memakai {sklearn_version}; hitung ulang bisa menghasilkan klaster dan skor berbeda walaupun langkahnya sama.')
    st.warning('CSV dikirim ke server Streamlit. Jangan unggah data pribadi. Untuk demo teks mentah, pakai CSV sintetis. File K6 Daffa bisa dihitung ulang tanpa menampilkan teks ulasannya.')
    demo = st.toggle('Pakai CSV demo sintetis')
    uploaded = None if demo else st.file_uploader('Unggah CSV ulasan', type=['csv'], help='UTF-8, pemisah koma; 2 MB, 6.500 baris, 40 kolom, 8.000 karakter per sel.')
    slot = 'preprocessing-session'
    if demo:
        content = DEMO
    elif uploaded is None:
        st.session_state.pop(slot, None)
        return
    else:
        content = uploaded.read(MAX_UPLOAD_BYTES + 1)
    # Guard processing after receipt; use non-sensitive inputs on public hosting.
    try:
        df = read_csv(io.BytesIO(content))
    except ValueError as exc:
        st.session_state.pop(slot, None)
        st.error(str(exc))
        return

    st.write('### 1. Data masuk')
    st.caption(f'{fmt(len(df))} baris · {len(df.columns)} kolom. Data akun dan kolom lain tidak ditampilkan atau diekspor.')
    columns = {name.casefold(): name for name in df.columns}
    known_k6 = sha256(content).hexdigest() == K6_UPLOAD_SHA256
    if 'cluster_id' in columns:
        action = st.radio('CSV sudah punya label', ('Lihat label dari CSV', 'Hitung klaster baru'),
                          index=int(known_k6), key='k6-action' if known_k6 else 'labeled-action')
        if action == 'Lihat label dari CSV':
            st.session_state.pop(slot, None)
            show_saved_labels(df, columns)
            return
    if known_k6:
        name, already_clean = columns['clean_text'], True
    else:
        preferred = ('ulasan', 'review', 'teks', 'text', 'content', 'clean_text')
        default = next((columns[name] for name in preferred if name in columns), df.columns[0])
        name = st.selectbox('Pilih kolom teks ulasan', list(df.columns), index=list(df.columns).index(default))
        already_clean = st.radio('Jenis teks', ('Mentah', 'Sudah bersih'), index=int(name.casefold() == 'clean_text'), key='text-mode-' + str(list(df.columns).index(name))) == 'Sudah bersih'
    text = df[name]
    st.write('### 2. Preprocessing')
    if already_clean:
        st.session_state.pop(slot, None)
        st.caption('Teks bersih dipakai tanpa stemming atau deduplikasi ulang. Token awal dari teks mentah tidak dapat dipulihkan.')
        kept = [(i, value) for i, value in enumerate(text) if value is not None and value not in MISSING and value.strip()]
        stage = pd.DataFrame({'Rekaman': [i + 1 for i, _ in kept]})
        if not known_k6:
            stage['Teks bersih'] = [v for _, v in kept]
    else:
        stamp = (sha256(content).digest(), name)
        cached = st.session_state.get(slot)
        if cached is None or cached[0] != stamp:
            with st.spinner('Memproses teks dengan Sastrawi…'):
                cached = (stamp, prepare_raw(text))
            st.session_state[slot] = cached
        kept, stages, reasons = cached[1]
        stage = pd.DataFrame(stages, columns=['Rekaman', 'Normalisasi', 'Token awal', 'Setelah stopword', 'Teks bersih', 'Keputusan'])
        choice = st.selectbox('Lihat contoh tahap', ['Semua', KEPT, *DROPS])
        if choice != 'Semua':
            stage = stage.loc[stage['Keputusan'] == choice]
        st.caption('Huruf kecil, buang tautan/karakter nonhuruf, rapikan spasi, pecah kata, hapus stopword Sastrawi, lalu stemming. Baris dinilai kosong, duplikat, lalu kurang dari dua token secara berurutan.')
        st.dataframe(pd.DataFrame({'Alasan tidak dipakai': DROPS, 'Jumlah': [reasons[d] for d in DROPS]}), hide_index=True)
    if not known_k6:
        st.dataframe(stage.head(12), hide_index=True)
    indices = [i for i, _ in kept]
    texts = [v for _, v in kept]
    st.caption(f'{fmt(len(kept))} dipakai · {fmt(len(df) - len(kept))} tidak dipakai. Nomor rekaman dihitung dari 1 setelah header.')
    show_ratings(df, indices, columns)
    if not texts:
        st.error('Pilih kolom yang berisi teks ulasan; tidak ada kata yang dapat dipakai setelah pembersihan.')
        return

    st.write('### 3. TF-IDF dan K-Means')
    vectorizer = TfidfVectorizer(max_features=1000)
    try:
        matrix = vectorizer.fit_transform(texts).tocsr()
    except ValueError:
        st.error('Pilih kolom yang berisi teks ulasan; tidak ada kosakata untuk TF-IDF.')
        return
    zero = int((matrix.getnnz(axis=1) == 0).sum())
    st.caption(f'{fmt(matrix.shape[0])} dokumen × {fmt(matrix.shape[1])} fitur · {fmt(zero)} vektor nol tetap disertakan, sesuai skripsi. scikit-learn {sklearn_version}.')
    if known_k6:
        tokens = vectorizer.build_analyzer()
        token_count = sum(len(tokens(value)) for value in texts)
        accepted = sum(sum(word in vectorizer.vocabulary_ for word in tokens(value)) for value in texts)
        st.caption(f'{fmt(accepted)} dari {fmt(token_count)} token masuk kosakata TF-IDF (dihitung per kemunculan). Teks dan token tidak ditampilkan.')
    # Count unique sparse vectors on a sorted copy; keep fit input unchanged.
    ordered = matrix.sorted_indices()
    max_k = min(6, len({(ordered.indices[a:b].tobytes(), ordered.data[a:b].round(12).tobytes())
                        for a, b in zip(ordered.indptr, ordered.indptr[1:])}))
    if max_k < 2:
        st.error('Clustering butuh minimal 2 vektor TF-IDF berbeda. Tambah variasi ulasan.')
        return
    k = 2 if max_k == 2 else st.slider('Pilih jumlah klaster (K)', 2, max_k, min(3, max_k),
                                     key='k6-refit-k' if known_k6 else 'experiment-k')
    with threadpool_limits(limits=1), config_context(working_memory=32):
        model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(matrix)
        labels = model.labels_
        count = pd.Series(labels).value_counts().sort_index()
        if len(count) != k:
            st.error('Jumlah klaster yang terbentuk kurang dari K. Turunkan K atau tambah variasi ulasan.')
            return
        scores = silhouette_samples(matrix, labels, metric='euclidean') if k < len(kept) else None
    st.success(f'Clustering selesai! Total data: {len(kept)}, K = {k}')
    st.subheader('Evaluasi Klaster')
    a, b = st.columns(2)
    a.metric('WCSS (inertia)', f'{model.inertia_:.4f}')
    b.metric('Silhouette (Euclidean)', f'{scores.mean():.4f}' if scores is not None else 'Tidak terdefinisi')
    if scores is None:
        st.info('Silhouette tidak dihitung jika setiap ulasan berada di klaster tersendiri.')
    st.caption('WCSS dan Silhouette menilai pengelompokan, bukan akurasi. Silhouette tiap klaster adalah rata-rata koefisien anggotanya.')
    grouped = pd.DataFrame({'Klaster': count.index, 'Jumlah ulasan': count.values})
    grouped['Persentase (%)'] = grouped['Jumlah ulasan'] / len(kept) * 100
    if scores is not None:
        grouped['Rata-rata Silhouette'] = pd.Series(scores).groupby(labels).mean().reindex(count.index).to_numpy()
        grouped['Silhouette negatif'] = pd.Series(scores < 0).groupby(labels).sum().reindex(count.index).to_numpy()
    chart(grouped, 'Klaster', 'Jumlah ulasan', height=200)
    st.dataframe(grouped, hide_index=True)
    terms = [] if known_k6 else vectorizer.get_feature_names_out().tolist()
    result = pd.DataFrame({'Rekaman': [i + 1 for i in indices], 'Klaster baru': labels})
    if not known_k6:
        result['Teks bersih'] = texts
    if scores is not None:
        result['Silhouette sampel'] = scores
    for cluster, size in count.items():
        with st.expander(f'Klaster {cluster} · {size} ulasan'):
            if scores is not None:
                detail = grouped.loc[grouped['Klaster'] == cluster].iloc[0]
                st.caption(f"Rata-rata Silhouette {detail['Rata-rata Silhouette']:.6f} · {int(detail['Silhouette negatif'])} anggota dengan Silhouette negatif")
            if not known_k6:
                center = model.cluster_centers_[cluster]
                top = [terms[i] for i in center.argsort()[-8:][::-1] if center[i] > 0]
                st.write('Kata berbobot: ' + (', '.join(top) or 'tidak ada'))
                st.dataframe(result.loc[result['Klaster baru'] == cluster].head(), hide_index=True)
    # CSV excludes uploaded text and identifiers, including formula-like cells.
    export = result.drop(columns='Teks bersih', errors='ignore')
    st.download_button('Unduh Hasil Clustering (CSV)', export.to_csv(index=False), 'hasil_clustering.csv', 'text/csv', on_click='ignore')


st.set_page_config(page_title="K-Means Ulasan Tokopedia", layout="wide")
st.title("Clustering Ulasan Tokopedia")
view = st.radio("Tampilan", ("Hasil Skripsi", "Eksplorasi CSV"), horizontal=True, label_visibility="collapsed")
if view == "Hasil Skripsi":
    show_thesis()
else:
    show_exploration()
