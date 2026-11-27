import io
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def explore(csv_bytes):
    # AppTest 1.47 has no upload widget driver. Only replace browser transport.
    with patch("streamlit.file_uploader", side_effect=lambda *args, **kwargs: io.BytesIO(csv_bytes)):
        app = AppTest.from_file(str(APP)).run()
        if app.radio:
            app.radio[0].set_value("Eksplorasi CSV").run()
    return app


class AppTests(unittest.TestCase):
    def test_stages_expose_initial_tokens_and_first_match_filter(self):
        app = explore(b'ulasan,rating\nPaket yang dikirim cepat!,5\nPaket kirim cepat,4\nBarang,1\nBarang,2\n!!!,3\nPengiriman tiba aman,5\n')
        self.assertFalse(app.exception, [e.message for e in app.exception])
        frames = [e.value for e in app.dataframe]
        witness = next((t for t in frames if 'Token awal' in t), None)
        assert witness is not None
        self.assertEqual(witness.iloc[0]['Token awal'], 'paket · yang · dikirim · cepat')
        self.assertEqual(witness.iloc[0]['Setelah stopword'], 'paket · dikirim · cepat')
        self.assertEqual(witness.iloc[0]['Teks bersih'], 'paket kirim cepat')
        self.assertEqual(witness['Keputusan'].tolist(), ['Dipakai', 'Duplikat teks bersih', 'Kurang dari dua token', 'Duplikat teks bersih', 'Kosong setelah stemming', 'Dipakai'])

    def test_default_shows_actual_thesis_aggregates_without_upload(self):
        app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertTrue(app.radio and app.radio[0].value == "Hasil Skripsi")
        self.assertEqual([metric.value for metric in app.metric], ["6.316", "5.955", "361", "6", "0,016276"])
        self.assertFalse(app.get("file_uploader"))
        tables = [element.value for element in app.dataframe]
        distribution = next(table for table in tables if "Tema" in table.columns)
        self.assertEqual(distribution["Jumlah ulasan"].tolist(), [324, 3647, 215, 669, 243, 857])
        evaluation = next(table for table in tables if "K" in table.columns)
        self.assertEqual(evaluation["K"].tolist(), [2, 3, 4, 5, 6])
        self.assertEqual(evaluation.iloc[-1]["Silhouette"], 0.016275929555052648)
        self.assertTrue(any("sementara" in element.value for element in app.caption))

    def test_saved_k3_detail_does_not_change_thesis_summary(self):
        app = AppTest.from_file(str(APP)).run()
        select = app.selectbox(key='saved-k')
        select.set_value(3).run()
        self.assertFalse(app.exception or app.error or app.get('file_uploader'))
        self.assertEqual([m.value for m in app.metric], ['6.316', '5.955', '361', '6', '0,016276'])
        detail = next(e.value for e in app.dataframe if 'Silhouette negatif' in e.value.columns)
        self.assertEqual(detail['Klaster'].tolist(), [0, 1, 2])
        self.assertEqual(detail['Jumlah ulasan'].tolist(), [928, 4087, 940])
        self.assertTrue(all(detail['Kata berbobot'].str.len() > 0))
        weighted = (detail['Rata-rata Silhouette'] * detail['Jumlah ulasan']).sum() / 5955
        self.assertAlmostEqual(weighted, 0.011025101291224151, places=10)

    def test_invalid_ratings_do_not_round_into_valid_bins(self):
        app = explore(b'ulasan,rating\npaket cepat,2.5\nbarang tiba,3\nbarang aman,6\nvoucher murah,\n')
        table = next(e.value for e in app.dataframe if 'Semua baris' in e.value.columns)
        self.assertEqual(table['Semua baris'].tolist(), [0, 0, 1, 0, 0])
        self.assertTrue(any('3 baris' in c.value for c in app.caption))

    def test_empty_vocabulary_shows_actionable_error(self):
        for sample in (b"rating\n4\n5\n", b"ulasan\n!!!\nyang dan\n", b"ulasan,rating\n,4\n,5\n"):
            with self.subTest(sample=sample):
                app = explore(sample)
                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertIn("Pilih kolom yang berisi teks ulasan", app.error[0].value)

    def test_fewer_vectors_than_default_k_still_clusters(self):
        app = explore(b"ulasan\npaket cepat\npaket tiba cepat\nvoucher diskon\npotongan voucher\n")
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertIn("K = 3", app.success[0].value)
        with patch('streamlit.file_uploader', side_effect=lambda *a, **kw: io.BytesIO(b'ulasan\npaket cepat\npaket tiba cepat\nvoucher diskon\npotongan voucher\n')):
            app.slider[0].set_value(4).run()
        self.assertIn("K = 4", app.success[0].value)
        self.assertIn("Silhouette tidak dihitung", app.info[0].value)
        self.assertTrue(app.get("download_button"))

    def test_duplicate_tfidf_vectors_limit_k_even_with_different_text(self):
        app = explore(b"ulasan\npaket cepat\ncepat paket\npaket cepat\nvoucher diskon\ndiskon voucher\nvoucher diskon\n")
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertIn("K = 2", app.success[0].value)
        self.assertEqual(len(app.metric), 2)
        self.assertEqual(app.metric[1].value, "1.0000")
        table = next(x.value for x in app.dataframe if 'Rata-rata Silhouette' in x.value.columns)
        self.assertEqual(table['Rata-rata Silhouette'].tolist(), [1.0, 1.0])

    def test_one_distinct_vector_cannot_cluster(self):
        app = explore(b"ulasan\npaket cepat\ncepat paket\npaket paket paket cepat cepat cepat\n")
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertIn("minimal 2 vektor", app.error[0].value)

    def test_null_unusable_and_tfidf_empty_rows_not_in_output(self):
        app = explore(b"ulasan,rating\n,5\nNaN,3\nNULL,4\n<NA>,5\n1234,4\n!!!a,4\npaket cepat,5\ncepat paket,4\nbarang tiba,3\nbarang datang,5\n")
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertIn("Total data: 4", app.success[0].value)
        witness = next(t for t in (e.value for e in app.dataframe) if 'Keputusan' in t)
        self.assertEqual(witness.loc[witness['Keputusan'] == 'Dipakai', 'Rekaman'].tolist(), [7, 8, 9, 10])

    def test_labeled_upload_preserves_ids_and_supports_separate_refit(self):
        data = b"rating,clean_text,cluster_id\n4,paket cepat,0\n5,cepat paket,0\n3,barang tiba,1\n4,barang datang,1\n4,voucher diskon,2\n5,potongan voucher,2\n3,murah belanja,3\n4,mudah belanja,3\n"
        app = explore(data)
        self.assertFalse(app.exception or app.error)
        saved = next((e.value for e in app.dataframe if 'Klaster CSV' in e.value.columns), None)
        assert saved is not None
        self.assertEqual(saved['Jumlah ulasan'].tolist(), [2, 2, 2, 2])
        self.assertFalse(app.metric)
        with patch('streamlit.file_uploader', side_effect=lambda *a, **kw: io.BytesIO(data)):
            app.radio(key='labeled-action').set_value('Hitung klaster baru').run()
        self.assertFalse(app.exception or app.error)
        self.assertEqual(app.selectbox[0].value, 'clean_text')
        self.assertIn('Total data: 8, K = 3', app.success[0].value)
        self.assertEqual(len(app.metric), 2)
        self.assertTrue(app.get('download_button'))

    def test_recognized_k6_refits_without_exposing_text(self):
        from hashlib import sha256
        from unittest.mock import Mock

        data = (b'clean_text,rating,tanggal,cluster_id\nprivate canary,5,2026-11-05,0\n'
                b'private model,4,2026-11-05,0\nsecond parcel,3,2026-11-05,1\n'
                b'second cargo,2,2026-11-05,1\n')
        known = Mock()
        known.hexdigest.return_value = '0c2424d48c130c564f93f3798c5287b42350566055c643ef97a95774f6fba60a'
        with patch.dict('os.environ', {'DAFFA_ALLOW_PRIVATE_CSV': ''}), patch(
            'hashlib.sha256', side_effect=lambda value=b'', **kw: known if value == data else sha256(value, **kw)
        ), patch('streamlit.file_uploader', side_effect=lambda *a, **kw: io.BytesIO(data)):
            app = AppTest.from_file(str(APP)).run()
            app.radio[0].set_value('Eksplorasi CSV').run()
            self.assertFalse(app.exception or app.error or app.selectbox)
            self.assertIn('Total data: 4, K = 3', app.success[0].value)
            self.assertEqual(app.radio(key='k6-action').value, 'Hitung klaster baru')
            app.radio(key='k6-action').set_value('Lihat label dari CSV').run()
            self.assertFalse(app.exception or app.error or app.metric)
            table = next(e.value for e in app.dataframe if 'Klaster CSV' in e.value)
            self.assertEqual(table['Jumlah ulasan'].tolist(), [2, 2])
            app.radio(key='k6-action').set_value('Hitung klaster baru').run()
            self.assertFalse(app.exception or app.error or app.selectbox)
            app.slider(key='k6-refit-k').set_value(2).run()
        self.assertEqual([m.label for m in app.metric], ['WCSS (inertia)', 'Silhouette (Euclidean)'])
        self.assertIn('Total data: 4, K = 2', app.success[0].value)
        self.assertTrue(any('8 token masuk kosakata TF-IDF' in c.value for c in app.caption))
        table = next(e.value for e in app.dataframe if 'Rata-rata Silhouette' in e.value)
        self.assertEqual(table['Jumlah ulasan'].tolist(), [2, 2])
        self.assertAlmostEqual((table['Jumlah ulasan'] * table['Rata-rata Silhouette']).sum() / 4,
                               float(app.metric[1].value), places=4)
        self.assertTrue(app.get('download_button'))
        self.assertFalse(any('canary' in e.value.to_string() for e in app.dataframe))
        self.assertFalse(any('canary' in e.value for e in app.markdown))

    def test_public_identity_columns_rejected(self):
        with patch.dict('os.environ', {'DAFFA_ALLOW_PRIVATE_CSV': ''}):
            app = explore(b'username,ulasan\nexample-account,paket cepat\n')
        self.assertFalse(app.exception or app.dataframe)
        self.assertIn('kolom identitas', app.error[0].value)

    def test_csv_errors_are_handled_without_disclosing_input(self):
        for sample, message in (
            (b"", "header dan setidaknya satu baris"),
            (b"ulasan\n", "header dan setidaknya satu baris"),
            (b"ulasan\n\xff", "UTF-8"),
            (b'ulasan\n"contoh belum tertutup\n', "format CSV tidak valid"),
            (b"ulasan,rating\npaket datang,4,lebih\n", "jumlah kolom"),
            (b"ulasan,rating\npaket datang\n", "jumlah kolom"),
            (b"ulasan,ulasan\npaket datang,4\n", "nama kolom"),
        ):
            with self.subTest(sample=sample):
                app = explore(sample)
                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertIn(message, app.error[0].value)

    def test_csv_resource_limits_reject_oversized_input(self):
        for sample, message in (
            (b"x" * (2 * 1024 * 1024 + 1), "2 MB"),
            (b"ulasan\n" + b"paket tiba\n" * 6501, "6.500 baris"),
            (b",".join(f"c{i}".encode() for i in range(41)) + b"\n", "40 kolom"),
            (b"ulasan\n" + b"x" * 8001 + b"\n", "8.000 karakter"),
        ):
            with self.subTest(message=message):
                app = explore(sample)
                self.assertFalse(app.exception, [e.message for e in app.exception])
                self.assertIn(message, app.error[0].value)

    def test_utf8_bom_and_quoted_commas_work(self):
        app = explore('\ufeffUlasan,Skor\r\n"paket, cepat",5\r\n"barang, tiba",4\r\n'.encode())
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertIn("K = 2", app.success[0].value)
        witness = next(e.value for e in app.dataframe if 'Token awal' in e.value.columns)
        self.assertEqual(witness['Token awal'].tolist(), ['paket · cepat', 'barang · tiba'])
