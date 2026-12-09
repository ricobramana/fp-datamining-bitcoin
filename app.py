"""
Dashboard Streamlit - Final Project Data Mining
Prediksi Arah Pergerakan Harga Harian Bitcoin (Naik/Turun) dengan Decision Tree

Semua angka dibaca dari 4 file CSV hasil notebook Colab:
  data_siap_model.csv, hasil_prediksi_uji.csv, metrik_evaluasi.csv, feature_importance.csv
Taruh keempat file itu di folder yang SAMA dengan app.py.

Angka yang tidak ada di keempat CSV (statistik data mentah, hasil GridSearchCV, uji binomial)
diambil dari laporan Bab III dan ditandai "sesuai laporan".
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="FP Data Mining - Bitcoin", page_icon="📈", layout="wide")

BASE = Path(__file__).parent
TANGGAL_AWAL_UJI = "2025-02-19"  # batas data latih | data uji (sesuai Tabel 3.4 laporan)
FITUR = ["return_1d", "RSI_14", "MACD_pct", "MACD_signal_pct",
         "MACD_hist_pct", "jarak_MA_7", "jarak_MA_30"]


# ---------------------------------------------------------------- pembantu
def idn(x, d=2):
    """Angka berformat Indonesia: koma desimal."""
    return f"{x:.{d}f}".replace(".", ",")


def tabel(df):
    """Tabel statis kecil, kolom pertama jadi penanda baris."""
    st.table(df.set_index(df.columns[0]))


def jelaskan(tujuan=None, baca=None, makna=None):
    """Deskripsi standar di bawah setiap grafik: tujuan, cara membaca, makna untuk kasus."""
    if tujuan:
        st.markdown(f"**Tujuan:** {tujuan}")
    if baca:
        st.markdown(f"**Cara membaca:** {baca}")
    if makna:
        st.markdown(f"**Makna untuk kasus Bitcoin:** {makna}")


# ---------------------------------------------------------------- load data
def cari_file(nama):
    """Cari file CSV di folder app.py. Tetap ketemu walau namanya
    bertambah angka dari browser, misal 'metrik_evaluasi (1).csv'."""
    persis = BASE / f"{nama}.csv"
    if persis.exists():
        return persis
    kandidat = sorted(BASE.glob(f"{nama}*.csv"))
    if not kandidat:
        raise FileNotFoundError(2, "File tidak ada", f"{nama}.csv")
    return kandidat[0]


@st.cache_data
def muat_data():
    data = pd.read_csv(cari_file("data_siap_model"), parse_dates=["Tanggal"])
    pred = pd.read_csv(cari_file("hasil_prediksi_uji"), parse_dates=["Tanggal"])
    metrik = pd.read_csv(cari_file("metrik_evaluasi"), index_col=0)
    fi = pd.read_csv(cari_file("feature_importance"), index_col=0)
    return data, pred, metrik, fi


try:
    data, pred, metrik, fi = muat_data()
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {e.filename}. Pastikan 4 file CSV satu folder dengan app.py.")
    st.stop()

latih = data[data["Tanggal"] < TANGGAL_AWAL_UJI]
uji = data[data["Tanggal"] >= TANGGAL_AWAL_UJI]

# ---- angka turunan yang dipakai di beberapa tab (semua dihitung dari CSV)
acc_latih = float(metrik.loc["Latih", "Accuracy"])
acc_uji = float(metrik.loc["Uji", "Accuracy"])
label_baseline = latih["target"].mode()[0]
baseline_acc = float((uji["target"] == label_baseline).mean() * 100)
cm = pd.crosstab(pred["target"], pred["prediksi"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
tn, fp, fn, tp = int(cm.loc[0, 0]), int(cm.loc[0, 1]), int(cm.loc[1, 0]), int(cm.loc[1, 1])
recall_naik = tp / (tp + fn) * 100
recall_turun = tn / (tn + fp) * 100
persen_prediksi_naik = (tp + fp) / len(pred) * 100
autokor = float(data["return_1d"].autocorr(lag=1))
naik_per_tahun = data.groupby(data["Tanggal"].dt.year)["target"].mean() * 100
fi_urut = fi.sort_values("Impurity importance", ascending=False)

# ------------------------------------------------------------------ header
st.title("📈 Prediksi Arah Harga Harian Bitcoin dengan Decision Tree")
st.caption("Final Project Data Mining | Task: Klasifikasi | Kerangka: CRISP-DM")

tab0, tab1, tab2, tab_dp, tab3, tab4, tab5 = st.tabs([
    "📘 Latar Belakang", "🏠 Ringkasan", "🔍 EDA", "🧹 Data Preparation",
    "🤖 Hasil Model", "📋 Data Prediksi", "✅ Kesimpulan & Saran"])

# =============================================================== tab latar belakang
with tab0:
    st.subheader("Latar belakang kasus")
    st.write(
        "Bitcoin adalah aset kripto yang sangat banyak diperdagangkan dan dikenal memiliki volatilitas harga tinggi. "
        "Bagi pelaku pasar, informasi **arah** harga (naik atau turun) sudah cukup relevan sebagai dasar pengambilan "
        "keputusan, sehingga masalah ini dirumuskan sebagai **klasifikasi**, bukan memprediksi nilai harga (regresi). "
        "Analisis teknikal memakai indikator yang dihitung dari harga historis, seperti RSI, MACD, dan Moving Average (MA). "
        "Penelitian ini menguji apakah indikator tersebut cukup untuk memprediksi arah harga Bitcoin hari berikutnya."
    )

    col_rm, col_tj = st.columns(2)
    with col_rm:
        st.subheader("Rumusan masalah")
        st.markdown(
            "1. Bagaimana karakteristik data historis harga harian Bitcoin dan distribusi arah pergerakannya (naik/turun)?\n"
            "2. Bagaimana membangun model klasifikasi Decision Tree untuk memprediksi arah pergerakan harga harian Bitcoin "
            "menggunakan indikator teknikal (RSI, MACD, dan Moving Average)?\n"
            "3. Bagaimana kinerja model berdasarkan accuracy, precision, recall, dan F1-score dibandingkan dengan baseline "
            "kelas mayoritas?\n"
            "4. Indikator teknikal apa yang paling berpengaruh terhadap prediksi arah harga Bitcoin?"
        )
    with col_tj:
        st.subheader("Tujuan")
        st.markdown(
            "1. Menganalisis karakteristik data historis harga harian Bitcoin dan distribusi label naik/turun.\n"
            "2. Membangun model Decision Tree untuk memprediksi arah harga harian Bitcoin berdasarkan indikator teknikal.\n"
            "3. Mengevaluasi kinerja model dengan accuracy, precision, recall, F1-score, dan confusion matrix, serta "
            "membandingkannya dengan baseline.\n"
            "4. Mengidentifikasi indikator teknikal yang paling berpengaruh melalui feature importance."
        )

    st.subheader("Batasan masalah")
    st.markdown(
        "- Data berupa harga harian Bitcoin (OHLCV) dari satu sumber, yaitu Investing.com. Kolom volume diperiksa pada "
        "Data Understanding tetapi **tidak dipakai** sebagai fitur.\n"
        "- Target hanya dua kelas: naik dan turun, tanpa kelas sideways.\n"
        "- Algoritma yang digunakan hanya Decision Tree, dengan pembagian data kronologis.\n"
        "- Fitur hanya berasal dari indikator teknikal yang dihitung dari harga penutupan, tanpa data sentimen, "
        "blockchain, atau makro-finansial.\n"
        "- Penelitian ini tidak memodelkan strategi perdagangan maupun keuntungan finansial."
    )

    st.subheader("Dataset")
    st.markdown(
        "**Sumber:** Investing.com, *Data Historis Bitcoin* (harian), diunduh pada 25 November 2026. "
        "Ini data nyata dari sumber yang jelas, bukan data sintetis, dan bukan data yang sudah diolah. "
        "Berkas yang dikumpulkan adalah dataset mentah (CSV) sebelum Data Preparation."
    )
    tabel(pd.DataFrame({
        "Kolom": ["Tanggal", "Pembukaan", "Tertinggi", "Terendah", "Terakhir", "Vol.", "Perubahan%"],
        "Keterangan": [
            "Tanggal perdagangan (format dd/mm/yyyy)",
            "Harga pembukaan (Open)",
            "Harga tertinggi (High)",
            "Harga terendah (Low)",
            "Harga penutupan (Close)",
            "Volume perdagangan, akhiran K/M/B (satuan tidak konsisten antarwaktu)",
            "Persentase perubahan harga penutupan harian"]}))

    st.subheader("Alur pengerjaan (CRISP-DM) dan alasan pemilihan metode")
    tabel(pd.DataFrame({
        "Tahap": ["Business Understanding", "Data Understanding", "Data Preparation", "Modeling", "Evaluation", "Deployment"],
        "Yang dikerjakan": [
            "Merumuskan masalah sebagai klasifikasi biner: kelas 1 (naik) dan 0 (turun/tetap)",
            "Memeriksa kualitas data, karakteristik return, satuan volume, proporsi hari naik, dan autokorelasi",
            "Konversi tipe, pengurutan, pembuatan 7 fitur dan label, pembersihan, cek data leakage, pembagian 80:20",
            "Decision Tree, disetel dengan GridSearchCV + TimeSeriesSplit",
            "Accuracy, precision, recall, F1-score, confusion matrix, baseline, uji binomial, stabilitas per blok waktu",
            "Dashboard Streamlit ini"],
        "Ditampilkan di tab": ["Latar Belakang", "EDA", "Data Preparation", "Hasil Model", "Hasil Model", "Seluruh dashboard"]}))

    with st.expander("Mengapa task, algoritma, dan metrik ini dipilih?", expanded=True):
        st.markdown(
            "- **Task klasifikasi.** Keluaran yang dibutuhkan pengamat pasar berupa kategori arah (naik/turun), bukan nilai harga.\n"
            "- **Decision Tree.** Hasilnya mudah ditafsirkan: aturan pohon dan feature importance bisa dibaca langsung untuk "
            "mengetahui indikator mana yang berpengaruh. Algoritma ini juga tidak memerlukan normalisasi, sehingga pembahasan "
            "dapat difokuskan pada kualitas proses data mining (pemahaman data, penyiapan data tanpa kebocoran, dan evaluasi "
            "yang jujur terhadap baseline).\n"
            "- **Pembagian data kronologis.** Ini data deret waktu. Bila diacak, model bisa belajar dari masa depan untuk "
            "menebak masa lalu (data leakage).\n"
            "- **TimeSeriesSplit.** Setiap lipatan validasi hanya dilatih dengan data sebelum periode validasinya.\n"
            "- **Accuracy, precision, recall, F1-score.** Label relatif seimbang, sehingga accuracy masih layak, tetapi accuracy "
            "saja dapat menyembunyikan ketidakseimbangan prediksi. Karena itu precision, recall, F1-score, dan confusion matrix "
            "dilaporkan bersama.\n"
            "- **Baseline kelas mayoritas data latih.** Model naif yang valid tidak boleh memakai informasi data uji."
        )

# =============================================================== tab ringkasan
with tab1:
    st.subheader("Ringkasan proyek")
    st.write(
        "Model Decision Tree memprediksi apakah harga penutupan Bitcoin **besok naik (1)** "
        "atau **turun/tetap (0)** memakai 7 indikator teknikal (return, RSI, MACD, jarak ke MA). "
        "Data dibagi kronologis 80:20 tanpa pengacakan agar tidak terjadi kebocoran data."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah data siap model", f"{len(data):,}")
    c2.metric("Data latih / uji", f"{len(latih):,} / {len(uji):,}")
    c3.metric("Akurasi uji", f"{acc_uji:.2f}%")
    c4.metric("Baseline (mayoritas data latih)", f"{baseline_acc:.2f}%",
              delta=f"{acc_uji - baseline_acc:+.2f} poin", delta_color="normal")

    st.info(
        "Akurasi model tidak berbeda bermakna dari tebakan acak maupun baseline "
        "(uji binomial p = 0,24 terhadap baseline; selang kepercayaan 95% = 47,7%–55,6%). "
        "Hasil ini jujur menunjukkan bahwa memprediksi arah harian Bitcoin dari indikator "
        "teknikal saja sangat sulit."
    )
    st.markdown(
        f"**Periode data:** {data['Tanggal'].min():%d %b %Y} – {data['Tanggal'].max():%d %b %Y}  \n"
        f"**Periode latih:** {latih['Tanggal'].min():%d %b %Y} – {latih['Tanggal'].max():%d %b %Y}  \n"
        f"**Periode uji:** {uji['Tanggal'].min():%d %b %Y} – {uji['Tanggal'].max():%d %b %Y}"
    )
    jelaskan(
        tujuan="Memberi gambaran cepat tentang data, pembagian data, dan hasil utama model sebelum masuk ke detail.",
        baca=f"Angka 'Akurasi uji' adalah persentase hari uji yang tebakannya benar. 'Baseline' adalah akurasi jika selalu "
             f"menebak kelas mayoritas data latih. Selisih {acc_uji - baseline_acc:+.2f} poin menunjukkan seberapa jauh model "
             f"melampaui tebakan sederhana itu.",
        makna="Selisih tersebut kecil dan masih berada dalam ketidakpastian akibat ukuran data uji (643 hari), sehingga "
              "model belum terbukti lebih baik dari tebakan acak. Temuan ini bukan kegagalan prosedur, melainkan konsisten "
              "dengan sulitnya memprediksi arah harian Bitcoin.")

# ------------------------------------------------------------------ tab EDA
with tab2:
    st.subheader("Exploratory Data Analysis (Data Understanding)")
    st.write(
        "Tahap ini memeriksa kualitas dan karakteristik data sebelum dimodelkan. Hasilnya dipakai untuk memutuskan "
        "langkah Data Preparation dan untuk memperkirakan tingkat akurasi yang realistis."
    )

    with st.expander("Hasil pemeriksaan kualitas data mentah (sesuai laporan, Tabel 3.1)", expanded=True):
        tabel(pd.DataFrame({
            "Pemeriksaan": ["Dimensi data", "Rentang tanggal", "Hari yang tidak tercatat", "Nilai hilang", "Baris duplikat",
                            "Konsistensi OHLC", "Volume ≤ 0", "Konsistensi satuan Volume", "Konsistensi kolom Perubahan%",
                            "Urutan data pada berkas"],
            "Hasil": ["3.251 baris, 7 kolom", "1 Januari 2018 – 25 November 2026", "0 (seluruh hari kalender ada)",
                      "0 pada semua kolom", "0", "0 baris tidak wajar", "0 baris",
                      "Tidak konsisten: 2.986 baris berakhiran K, 249 baris M, 16 baris B",
                      "Selisih maksimum 0,007 poin persen terhadap hitungan dari Close",
                      "Terbaru ke terlama"],
            "Tindak lanjut": ["-", "-", "-", "-", "-", "-", "-",
                              "Volume tidak dipakai sebagai fitur",
                              "Selisih akibat pembulatan sumber; tidak dipakai",
                              "Diurutkan ulang dari lama ke baru"]}))
        st.caption("Data lengkap tanpa hari hilang, nilai kosong, maupun duplikat. Temuan terpenting adalah satuan volume "
                   "yang bercampur (K/M/B), sehingga volume tidak sebanding antarwaktu.")

    st.markdown("**1. Harga penutupan Bitcoin**")
    skala = st.radio("Skala sumbu Y", ["Linear", "Logaritmik"], horizontal=True)
    fig = px.line(data, x="Tanggal", y="Close", labels={"Close": "Harga penutupan (USD)"})
    fig.add_vline(x=pd.Timestamp(TANGGAL_AWAL_UJI), line_dash="dash", line_color="red")
    fig.add_annotation(x=pd.Timestamp(TANGGAL_AWAL_UJI), y=1, yref="paper",
                       text="Awal data uji", showarrow=False, xanchor="left", font_color="red")
    if skala == "Logaritmik":
        fig.update_yaxes(type="log")
    st.plotly_chart(fig)
    jelaskan(
        tujuan="Melihat pola jangka panjang harga dan di mana data dibagi menjadi latih dan uji.",
        baca="Garis merah putus-putus memisahkan data latih (kiri) dan data uji (kanan). Skala logaritmik membuat "
             "perubahan persentase yang sama tampak sama jauhnya.",
        makna=f"Harga naik dari ribuan hingga lebih dari US$ {data['Close'].max():,.0f}. Karena itu fitur berbasis harga "
              f"mentah akan didominasi oleh level harga, bukan pola pergerakan. Inilah alasan indikator dinyatakan "
              f"dalam bentuk persentase (relatif) pada Data Preparation.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**2. Distribusi label (naik vs turun)**")
        label = data["target"].map({1: "Naik (1)", 0: "Turun/tetap (0)"}).value_counts().reset_index()
        label.columns = ["Label", "Jumlah"]
        fig = px.bar(label, x="Label", y="Jumlah", text="Jumlah", color="Label")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig)
        st.caption(f"Hari naik: {data['target'].mean()*100:.2f}% dari {len(data):,} hari.")
        jelaskan(
            tujuan="Memeriksa apakah kelas target seimbang.",
            baca="Tinggi batang adalah jumlah hari untuk tiap label.",
            makna="Kedua kelas hampir sama banyak, sehingga accuracy masih layak dipakai. Namun, justru karena seimbang, "
                  "tebakan acak pun sudah menghasilkan akurasi sekitar 50%, dan itulah patokan yang harus dilampaui model.")

    with col_b:
        st.markdown("**3. Persentase hari naik per tahun**")
        per_tahun = (data.groupby(data["Tanggal"].dt.year)["target"].mean() * 100).reset_index()
        per_tahun.columns = ["Tahun", "Persen naik"]
        fig = px.bar(per_tahun, x="Tahun", y="Persen naik", text=per_tahun["Persen naik"].round(1))
        fig.add_hline(y=50, line_dash="dash")
        fig.update_yaxes(range=[0, 70])
        st.plotly_chart(fig)
        st.caption("Garis putus-putus = 50%. Proporsi bergeser antartahun.")
        jelaskan(
            tujuan="Memeriksa apakah karakter pasar stabil dari tahun ke tahun.",
            baca="Batang di atas garis 50% berarti tahun itu lebih banyak hari naik.",
            makna=f"Proporsi hari naik berkisar {naik_per_tahun.min():.1f}% (tahun {naik_per_tahun.idxmin()}) sampai "
                  f"{naik_per_tahun.max():.1f}% (tahun {naik_per_tahun.idxmax()}). Karakter pasar berubah, sehingga pola dari "
                  f"periode latih belum tentu berlaku pada periode uji.")

    st.markdown("**4. Distribusi return harian (%)**")
    fig = px.histogram(data, x="return_1d", nbins=80, labels={"return_1d": "Return harian (%)"})
    st.plotly_chart(fig)
    st.caption(f"Autokorelasi return lag-1 = {autokor:.3f}. Mendekati nol, artinya arah hari ini "
               "hampir tidak memberi informasi tentang arah besok.")
    jelaskan(
        tujuan="Memahami sebaran perubahan harga harian dan seberapa besar hari ini memengaruhi besok.",
        baca="Sumbu X adalah return harian (%), sumbu Y jumlah hari. Puncak di sekitar nol berarti sebagian besar hari "
             "bergerak kecil.",
        makna=f"Sebaran berekor tebal: ada hari dengan perubahan sangat besar (terburuk {data['return_1d'].min():.1f}%, "
              f"terbaik +{data['return_1d'].max():.1f}%). Autokorelasi lag-1 sebesar {autokor:.3f} menandakan arah hari ini "
              f"nyaris tidak memberi petunjuk arah besok, sehingga akurasi model diperkirakan tidak jauh dari 50%.")

    st.markdown("**5. Distribusi fitur menurut label**")
    fitur_pilih = st.selectbox("Pilih fitur", FITUR)
    tmp = data.assign(Label=data["target"].map({1: "Naik", 0: "Turun/tetap"}))
    fig = px.box(tmp, x="Label", y=fitur_pilih, color="Label", points=False)
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig)
    jelaskan(
        tujuan="Melihat apakah suatu fitur berbeda antara hari yang diikuti kenaikan dan hari yang diikuti penurunan.",
        baca="Kotak adalah rentang tengah data (kuartil 1–3), garis di dalamnya adalah median. Bila kotak kedua label "
             "hampir menumpuk, fitur itu sulit membedakan keduanya.",
        makna="Pada sebagian besar fitur, kedua kotak tumpang tindih. Artinya tidak ada satu indikator pun yang memisahkan "
              "hari naik dan hari turun secara tegas, sejalan dengan akurasi model yang rendah.")

    st.markdown("**6. Korelasi antarfitur (data latih)**")
    kor = latih[FITUR].corr().round(2)
    fig = px.imshow(kor, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(fig)
    st.caption("Korelasi tinggi (misal MACD_pct vs MACD_signal_pct = 0,96) membuat "
               "feature importance terbagi antarfitur.")
    jelaskan(
        tujuan="Mengetahui fitur yang informasinya saling tumpang tindih. Korelasi dihitung hanya pada data latih.",
        baca="Angka mendekati 1 berarti dua fitur bergerak hampir sama. Angka mendekati 0 berarti tidak berhubungan.",
        makna="Ketujuh fitur dihitung dari harga penutupan yang sama, sehingga informasi sebenarnya lebih sedikit daripada "
              "tujuh. Tiga pasangan berkorelasi di atas 0,8: MACD_pct dengan MACD_signal_pct (0,96), RSI_14 dengan "
              "jarak_MA_30 (0,92), dan MACD_pct dengan jarak_MA_30 (0,88). Ini perlu diingat saat menafsirkan feature importance.")

    with st.expander("Statistik deskriptif fitur"):
        st.dataframe(data[["Close"] + FITUR].describe().T.round(3))

# =============================================================== tab data preparation
with tab_dp:
    st.subheader("Data Preparation")
    st.write(
        "Berikut langkah penyiapan data beserta alasannya. Seluruh langkah dapat ditelusuri pada file notebook "
        "(FP-DM-[KELAS]-[NO]-KODEPROGRAM.ipynb)."
    )

    st.markdown("**1. Perubahan jumlah baris selama persiapan data (sesuai laporan, Tabel 3.2)**")
    tabel(pd.DataFrame({
        "Tahap": ["Dataset mentah", "Setelah membuang 25/11/2026 (belum final)",
                  "Setelah membuang baris terakhir tanpa label (24/11/2026)",
                  "Setelah membuang 34 baris awal (warm-up indikator)"],
        "Jumlah baris": ["3.251", "3.250", "3.249", f"{len(data):,}".replace(",", ".")]}))
    st.caption(f"Data akhir untuk pemodelan: {len(data):,} baris dari {data['Tanggal'].min():%d %b %Y} "
               f"sampai {data['Tanggal'].max():%d %b %Y}, tanpa nilai hilang.")

    st.markdown("**2. Langkah-langkah dan alasannya**")
    tabel(pd.DataFrame({
        "No": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "Langkah": [
            "Konversi tipe dan pengurutan kronologis",
            "Membuang hari terakhir yang belum final",
            "Feature engineering (7 fitur)",
            "Pembuatan label",
            "Pembersihan 34 baris awal",
            "Pemeriksaan data leakage",
            "Pembagian data kronologis 80:20",
            "Penentuan baseline",
            "Pemeriksaan korelasi antarfitur"],
        "Alasan": [
            "Format angka Indonesia (titik ribuan, koma desimal) diubah menjadi numerik, dan data diurutkan lama ke baru "
            "karena indikator dan label bergantung pada urutan waktu.",
            "Data 25 November 2026 diunduh saat hari berjalan, sehingga harga penutupnya belum final. Dibuang agar hasil "
            "dapat direproduksi.",
            "Fitur hanya dihitung dari data hari ini dan sebelumnya. MACD dan jarak MA dinyatakan relatif (persen terhadap "
            "harga) karena harga berubah dari ribuan hingga ratusan ribu USD. Fitur volume tidak dipakai karena satuannya "
            "tidak konsisten.",
            "Label 1 bila harga penutupan besok lebih tinggi dari hari ini, 0 untuk selainnya. Baris terakhir dibuang "
            "karena tidak punya data hari esok.",
            "Indikator belum punya riwayat cukup (MA 30 hari, EMA 26 hari + sinyal 9 hari, RSI 14 hari). Baris dibuang, "
            "tidak diisi nilai buatan.",
            "Fitur dihitung ulang hanya dari data sampai hari tersebut pada 40 titik acak dan hasilnya identik dengan "
            "perhitungan data penuh. Label dicocokkan ulang dengan implementasi terpisah.",
            "Model hanya belajar dari masa lalu dan diuji pada periode yang lebih baru. Normalisasi tidak diperlukan karena "
            "Decision Tree tidak sensitif terhadap skala fitur.",
            "Dihitung dari kelas mayoritas data latih yang diterapkan pada data uji, karena model naif yang valid tidak "
            "boleh memakai informasi data uji.",
            "Dihitung hanya pada data latih untuk mengetahui fitur yang saling tumpang tindih, karena memengaruhi "
            "penafsiran feature importance."]}))

    st.markdown("**3. Fitur yang digunakan (sesuai laporan, Tabel 3.3)**")
    tabel(pd.DataFrame({
        "Fitur": FITUR,
        "Penjelasan": [
            "Perubahan harga penutupan hari ini terhadap kemarin (%)",
            "Relative Strength Index 14 hari (metode Wilder)",
            "Selisih EMA 12 dan EMA 26, dalam % dari harga penutupan",
            "Garis sinyal (EMA 9 dari MACD), dalam % dari harga penutupan",
            "Selisih MACD dan garis sinyal, dalam % dari harga penutupan",
            "Jarak harga penutupan terhadap rata-rata bergerak sederhana 7 hari (%)",
            "Jarak harga penutupan terhadap rata-rata bergerak sederhana 30 hari (%)"]}))

    st.markdown("**4. Pembagian data latih dan data uji (kronologis, 80:20)**")
    tabel(pd.DataFrame({
        "Himpunan": ["Data latih", "Data uji"],
        "Jumlah baris": [f"{len(latih):,}".replace(",", "."), f"{len(uji):,}".replace(",", ".")],
        "Periode": [f"{latih['Tanggal'].min():%d %b %Y} – {latih['Tanggal'].max():%d %b %Y}",
                    f"{uji['Tanggal'].min():%d %b %Y} – {uji['Tanggal'].max():%d %b %Y}"],
        "Naik": [f"{latih['target'].mean()*100:.2f}%".replace(".", ","), f"{uji['target'].mean()*100:.2f}%".replace(".", ",")],
        "Turun": [f"{(1-latih['target'].mean())*100:.2f}%".replace(".", ","),
                  f"{(1-uji['target'].mean())*100:.2f}%".replace(".", ",")]}))
    st.markdown(
        f"**Baseline:** kelas mayoritas data latih adalah **{'naik' if label_baseline == 1 else 'turun'}** "
        f"({idn(latih['target'].mean()*100 if label_baseline == 1 else (1-latih['target'].mean())*100)}%). "
        f"Bila terus ditebak pada data uji, hasilnya benar pada **{idn(baseline_acc)}%** hari. "
        f"Proporsi label data uji sedikit berbeda dari data latih, wajar pada data deret waktu karena karakter pasar "
        f"berubah dari waktu ke waktu."
    )

# --------------------------------------------------------------- tab model
with tab3:
    st.subheader("Hasil Modeling dan Evaluation")
    st.markdown(
        "**Model akhir:** `DecisionTreeClassifier(criterion='entropy', max_depth=6, "
        "min_samples_leaf=10, random_state=42)` hasil GridSearchCV + TimeSeriesSplit (5 lipatan)."
    )

    st.markdown("**0. Proses modeling: dari pohon tanpa batasan sampai model akhir**")
    tabel(pd.DataFrame({
        "Tahap": ["Pohon tanpa batasan (pembanding)", "Model akhir (hasil tuning)"],
        "Kedalaman": ["28 tingkat", "6 tingkat"],
        "Jumlah daun": ["629", "23"],
        "Akurasi latih": ["100,00%", f"{idn(acc_latih)}%"],
        "Akurasi uji": ["46,35%", f"{idn(acc_uji)}%"],
        "Selisih latih-uji": ["53,65 poin", f"{idn(acc_latih - acc_uji)} poin"]}))
    jelaskan(
        tujuan="Menunjukkan mengapa pohon harus dibatasi dan bagaimana parameter dipilih tanpa memakai data uji.",
        baca="Pohon tanpa batasan mencapai 100% di data latih tetapi turun tajam di data uji. Itu tanda overfitting "
             "(menghafal data latih). Model akhir mempersempit selisih tersebut.",
        makna="Pohon tanpa batasan bahkan lebih rendah dari baseline, jadi tidak dipakai. Pembatasan kedalaman dan ukuran "
              "daun mengurangi overfitting, tetapi masih tersisa selisih ringan.")

    with st.expander("Hasil penyetelan hyperparameter GridSearchCV + TimeSeriesSplit (sesuai laporan, Tabel 3.5)"):
        st.markdown(
            "Ruang pencarian: `max_depth` {2, 3, 4, 5, 6, 8}, `min_samples_leaf` {10, 20, 50, 100}, `criterion` "
            "{gini, entropy} = 48 kombinasi. Metrik pemilihan: accuracy (label relatif seimbang). Setiap lipatan hanya "
            "dilatih dengan data sebelum periode validasinya, dan seluruh proses hanya memakai data latih."
        )
        tabel(pd.DataFrame({
            "Peringkat": [1, 2, 3, 4, 5],
            "Criterion": ["entropy", "gini", "gini", "gini", "entropy"],
            "max_depth": [6, 3, 3, 6, 6],
            "min_samples_leaf": [10, 10, 20, 50, 50],
            "Akurasi latih (%)": ["62,88", "58,98", "59,02", "62,33", "62,33"],
            "Akurasi validasi (%)": ["53,13", "52,94", "52,90", "52,80", "52,80"],
            "Simpangan baku": ["3,00", "1,00", "1,29", "1,14", "1,14"]}))
        st.caption("Selisih peringkat 1 dan 5 hanya 0,33 poin, jauh lebih kecil daripada simpangan baku antarlipatan "
                   "(sampai 3,00 poin), sehingga pemilihan parameter terbaik tidak tegas.")

    st.markdown("**1. Metrik evaluasi (kelas positif: naik)**")
    st.dataframe(metrik.round(2).style.format("{:.2f}"))
    m_long = metrik.reset_index().rename(columns={"index": "Himpunan"})
    m_long = m_long.melt(id_vars=m_long.columns[0], var_name="Metrik", value_name="Nilai (%)")
    m_long.columns = ["Himpunan", "Metrik", "Nilai (%)"]
    fig = px.bar(m_long, x="Metrik", y="Nilai (%)", color="Himpunan", barmode="group",
                 text=m_long["Nilai (%)"].round(1))
    st.plotly_chart(fig)
    st.caption("Selisih latih dan uji (accuracy 58,28 vs 51,63) menunjukkan overfitting ringan.")
    jelaskan(
        tujuan="Menilai kinerja model dari beberapa sudut, bukan hanya accuracy.",
        baca="Accuracy: proporsi tebakan benar. Precision: dari semua tebakan 'naik', berapa yang benar. Recall: dari semua "
             "hari yang benar-benar naik, berapa yang berhasil ditangkap. F1-score: gabungan precision dan recall.",
        makna=f"Pada data uji, precision {idn(metrik.loc['Uji', 'Precision'])}% tetapi recall hanya "
              f"{idn(metrik.loc['Uji', 'Recall'])}%, sehingga F1-score ({idn(metrik.loc['Uji', 'F1-score'])}%) jauh di bawah "
              f"accuracy. Accuracy saja menyembunyikan kelemahan ini, itulah sebabnya semua metrik dilaporkan.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**2. Confusion matrix (data uji)**")
        fig = px.imshow(cm.values, text_auto=True, color_continuous_scale="Blues",
                        x=["Prediksi turun", "Prediksi naik"],
                        y=["Aktual turun", "Aktual naik"])
        st.plotly_chart(fig)
        st.caption(f"Recall naik = {recall_naik:.2f}% | Recall turun = {recall_turun:.2f}%")
        jelaskan(
            tujuan="Melihat jenis kesalahan yang dibuat model.",
            baca="Diagonal (kiri atas dan kanan bawah) adalah tebakan benar. Sel lainnya adalah kesalahan.",
            makna=f"Model menebak 'turun' pada {tn + fn} hari dan 'naik' hanya pada {tp + fp} hari "
                  f"({idn(persen_prediksi_naik, 1)}%), padahal hari naik sekitar setengahnya. Dari {tp + fn} hari yang "
                  f"benar-benar naik, hanya {tp} yang tertangkap. Bagi pengamat pasar, model ini akan melewatkan sekitar "
                  f"{idn(100 - recall_naik, 0)}% hari naik.")

    with col2:
        st.markdown("**3. Baseline vs model (data uji)**")
        bandingan = pd.DataFrame({
            "Model": ["Baseline (mayoritas data latih)", "Decision Tree"],
            "Akurasi (%)": [baseline_acc, acc_uji]})
        fig = px.bar(bandingan, x="Model", y="Akurasi (%)", text=bandingan["Akurasi (%)"].round(2))
        fig.update_yaxes(range=[40, 60])
        st.plotly_chart(fig)
        st.caption("Selisih kecil dan tidak signifikan secara statistik.")
        jelaskan(
            tujuan="Menguji apakah model lebih baik daripada tebakan paling sederhana.",
            baca="Bila batang model tidak jauh lebih tinggi dari baseline, model belum menambah nilai.",
            makna=f"Model unggul {acc_uji - baseline_acc:.2f} poin. Dengan 643 hari uji, ketidakpastian akurasi sekitar "
                  f"±3,9 poin. Uji binomial dua sisi memberi p = 0,430 terhadap tebakan acak dan p = 0,237 terhadap "
                  f"baseline, dan selang kepercayaan 95% (47,7%–55,6%) mencakup 50% maupun baseline. Jadi keunggulan "
                  f"model tidak signifikan pada taraf 5%.")

    st.markdown("**4. Tingkat kepentingan fitur**")
    fi_plot = fi.copy()
    fi_plot.index.name = "Fitur"
    fi_plot = fi_plot.reset_index()
    fig = go.Figure()
    fig.add_bar(y=fi_plot["Fitur"], x=fi_plot["Impurity importance"] * 100,
                orientation="h", name="Impurity importance (%) - data latih")
    fig.add_bar(y=fi_plot["Fitur"], x=fi_plot["Permutation (poin akurasi)"],
                orientation="h", name="Permutation (poin akurasi) - data uji",
                error_x=dict(type="data", array=fi_plot["Std"]))
    fig.update_layout(barmode="group", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig)
    st.caption("Impurity importance menunjukkan fitur yang paling sering dipakai pohon. "
               "Permutation importance kecil dan tidak stabil (simpangan baku sebanding nilainya).")
    top3 = fi_urut.head(3)
    jelaskan(
        tujuan="Menjawab rumusan masalah 4: indikator teknikal mana yang paling berpengaruh.",
        baca="Impurity importance (data latih) menunjukkan seberapa besar fitur dipakai pohon untuk memisahkan kelas. "
             "Permutation importance (data uji) menunjukkan seberapa turun akurasi bila nilai fitur diacak; garis tipis "
             "adalah simpangan baku.",
        makna=f"Menurut struktur pohon, tiga fitur teratas adalah {', '.join(top3.index)} dengan total "
              f"{idn(top3['Impurity importance'].sum() * 100)}%. Namun dampaknya pada akurasi data uji kecil dan tidak stabil, "
              f"dan urutan kedua ukuran berbeda. Nilai 0 pada MACD_pct dan jarak_MA_30 tidak berarti keduanya tidak "
              f"informatif: keduanya berkorelasi tinggi dengan fitur lain sehingga perannya diambil fitur tersebut.")
    st.markdown(
        "**Struktur pohon (sesuai laporan):** pemisahan akar memakai `return_1d ≤ -2,40%`. Pada 409 hari latih dengan "
        "penurunan harian sebesar itu, 258 hari (63,1%) diikuti kenaikan, sehingga cabang ini memprediksi naik. Cabang "
        "lainnya (2.163 hari) hampir seimbang (1.053 naik dan 1.110 turun) dan memprediksi turun. Aturan ini sejalan "
        "dengan autokorelasi negatif kecil yang ditemukan pada EDA."
    )
    with st.expander("Tabel feature importance"):
        st.dataframe(fi.round(4))

    st.markdown("**5. Akurasi per blok waktu (data uji dibagi 4)**")
    urut = pred.sort_values("Tanggal").reset_index(drop=True)
    batas = np.array_split(np.arange(len(urut)), 4)
    blok = [urut.iloc[idx] for idx in batas]
    base_label = label_baseline
    baris = []
    for i, b in enumerate(blok, 1):
        baris.append({
            "Blok": i,
            "Periode": f"{b['Tanggal'].min():%d %b %Y} – {b['Tanggal'].max():%d %b %Y}",
            "n": len(b),
            "Akurasi model (%)": round((b["target"] == b["prediksi"]).mean() * 100, 2),
            "Baseline (%)": round((b["target"] == base_label).mean() * 100, 2)})
    st.dataframe(pd.DataFrame(baris), hide_index=True)
    jelaskan(
        tujuan="Memeriksa apakah hasil model konsisten antarperiode.",
        baca="Data uji dibagi empat blok berurutan, lalu akurasi model dibandingkan dengan baseline di tiap blok.",
        makna="Model lebih tinggi dari baseline pada tiga blok dan lebih rendah pada satu blok, tanpa pola yang konsisten. "
              "Tiap blok hanya sekitar 160 hari (selang kepercayaan sekitar ±7,7 poin), sehingga selisih per blok tidak "
              "dapat dibaca sebagai keunggulan model.")

    st.warning(
        "**Interpretasi:** model cenderung menebak 'turun' (hanya ±29% prediksi naik), sehingga "
        "melewatkan sekitar 69% hari naik. Model belum layak dijadikan dasar keputusan trading."
    )

    with st.expander("Mengapa akurasinya rendah? Tiga penjelasan dari hasil EDA"):
        st.markdown(
            f"1. **Sinyalnya lemah.** Autokorelasi return lag-1 hanya {autokor:.3f}, sehingga arah hari ini hampir tidak "
            f"memberi informasi tentang arah besok.\n"
            f"2. **Fitur saling tumpang tindih.** Semua fitur dihitung dari harga penutupan yang sama, dengan korelasi sampai 0,96.\n"
            f"3. **Karakter pasar berubah.** Simpangan baku return harian {latih['return_1d'].std():.2f}% pada data latih "
            f"dan {uji['return_1d'].std():.2f}% pada data uji, sehingga pola lama belum tentu berlaku pada periode uji."
        )
    with st.expander("Perbandingan dengan penelitian rujukan (sesuai laporan, Bab IV)"):
        st.markdown(
            "- Kalinić dan Marasović (2023) melaporkan akurasi uji 48,94%–55,17% untuk model dengan seluruh variabel, dan "
            "58,18% setelah jumlah variabel dipilih berdasarkan akurasi pada data uji itu sendiri (berpotensi optimistis). "
            "Akurasi 51,63% pada penelitian ini berada dalam rentang yang sama dengan hasil tanpa seleksi berbasis data uji.\n"
            "- Hafid dkk. (2024) melaporkan akurasi di atas 92%, tetapi sinyal beli dan jual pada penelitian itu dibentuk "
            "dari perbandingan dua rata-rata bergerak (MA 10 dan MA 60) pada data 15 menit, bukan dari arah harga periode "
            "berikutnya, sehingga tugasnya berbeda dan angkanya tidak dapat dibandingkan langsung.\n"
            "- Perbandingan ini kasar karena data, periode, fitur, dan algoritmanya berbeda."
        )

# ------------------------------------------------------------- tab prediksi
with tab4:
    st.subheader("Prediksi pada data uji")
    st.write(
        "Tabel ini memuat hasil prediksi model untuk setiap hari pada data uji. Kolom `target` adalah arah sebenarnya "
        "(1 = naik, 0 = turun/tetap), `prediksi` adalah tebakan model, dan kolom `Benar?` menandai apakah tebakannya tepat."
    )
    ada = pred.copy()
    ada["Benar?"] = np.where(ada["target"] == ada["prediksi"], "✅", "❌")
    pilihan = st.multiselect("Filter hasil", ["✅", "❌"], default=["✅", "❌"])
    tampil = ada[ada["Benar?"].isin(pilihan)]
    st.dataframe(tampil, hide_index=True)
    st.caption(f"Menampilkan {len(tampil)} dari {len(ada)} baris. "
               f"Tebakan tepat: {int((ada['Benar?'] == '✅').sum())} hari ({idn((ada['Benar?'] == '✅').mean() * 100)}%).")
    st.download_button("⬇️ Unduh hasil prediksi (CSV)",
                       pred.to_csv(index=False).encode("utf-8"),
                       file_name="hasil_prediksi_uji.csv", mime="text/csv")

# =============================================================== tab kesimpulan
with tab5:
    st.subheader("Kesimpulan (menjawab rumusan masalah)")
    st.markdown(
        f"**1. Karakteristik data.** Data terdiri dari 3.251 hari (1 Januari 2018 sampai 25 November 2026) yang lengkap, "
        f"tanpa nilai hilang dan duplikat. Return harian berekor tebal dengan autokorelasi lag-1 sebesar {autokor:.3f}. "
        f"Proporsi hari naik {data['target'].mean()*100:.2f}% secara keseluruhan tetapi bergeser antartahun "
        f"({naik_per_tahun.min():.1f}%–{naik_per_tahun.max():.1f}%), dan satuan volume pada sumber tidak konsisten "
        f"sehingga volume tidak dipakai."
    )
    st.markdown(
        f"**2. Model.** Decision Tree dibangun dari tujuh fitur teknikal relatif (return_1d, RSI_14, tiga turunan MACD, "
        f"serta jarak ke MA 7 dan MA 30) dengan label arah harga besok. Data dibagi kronologis 80:20 "
        f"({len(latih):,} latih, {len(uji):,} uji) dan lolos pemeriksaan kebocoran data, sedangkan parameter disetel "
        f"dengan TimeSeriesSplit pada data latih. Parameter terbaik: criterion entropy, max_depth 6, min_samples_leaf 10 (23 daun)."
    )
    st.markdown(
        f"**3. Kinerja.** Pada {len(uji):,} hari uji, model memperoleh accuracy {idn(metrik.loc['Uji', 'Accuracy'])}%, "
        f"precision {idn(metrik.loc['Uji', 'Precision'])}%, recall {idn(metrik.loc['Uji', 'Recall'])}%, dan F1-score "
        f"{idn(metrik.loc['Uji', 'F1-score'])}% (kelas naik), dibandingkan baseline {idn(baseline_acc)}%. Selisih "
        f"{acc_uji - baseline_acc:+.2f} poin tidak signifikan (p = 0,24; selang kepercayaan 95% 47,7%–55,6%). Model "
        f"cenderung memprediksi turun (recall kelas turun {idn(recall_turun)}%)."
    )
    st.markdown(
        f"**4. Indikator berpengaruh.** {', '.join(fi_urut.head(3).index)} paling banyak dipakai pohon "
        f"(total {idn(fi_urut.head(3)['Impurity importance'].sum() * 100)}% impurity importance), tetapi pengaruhnya "
        f"terhadap akurasi pada data uji kecil dan tidak stabil."
    )
    st.info(
        "**Secara keseluruhan,** indikator teknikal harian yang dihitung dari harga penutupan saja belum cukup untuk "
        "memprediksi arah harga Bitcoin hari berikutnya secara andal. Proses data mining dilakukan tanpa kebocoran data "
        "dan hasilnya dievaluasi secara jujur terhadap baseline."
    )

    st.subheader("Implikasi untuk kasus")
    st.markdown(
        "Bagi pengamat pasar yang menjadi sasaran masalah bisnis, model ini **belum layak** dijadikan dasar keputusan "
        "karena akurasinya tidak lebih baik daripada tebakan acak, dan penelitian ini tidak menghitung keuntungan maupun "
        "biaya transaksi."
    )

    st.subheader("Keterbatasan")
    st.markdown(
        "- Data uji hanya 643 hari pada satu periode, sehingga ketidakpastian akurasi sekitar ±3,9 poin.\n"
        "- Hanya satu algoritma yang diuji. Decision Tree tunggal sensitif terhadap perubahan kecil pada data.\n"
        "- Fitur hanya berasal dari harga penutupan, tanpa volume, sentimen, maupun data blockchain.\n"
        "- Data berasal dari satu sumber, dengan satuan volume yang tidak konsisten antarwaktu."
    )

    st.subheader("Saran")
    st.markdown(
        "- Menambah fitur non-harga yang dipakai penelitian rujukan, seperti data blockchain, sentimen, dan variabel "
        "makro-finansial, karena fitur dari harga penutupan saling tumpang tindih.\n"
        "- Mengatasi kecenderungan menebak turun, misalnya dengan `class_weight='balanced'` atau penyesuaian ambang "
        "probabilitas, lalu memeriksa apakah recall kelas naik membaik tanpa menurunkan akurasi.\n"
        "- Memakai evaluasi walk-forward dengan banyak periode uji untuk mengurangi ketidakpastian akibat satu periode uji, "
        "serta mencoba model ensemble seperti Random Forest yang lebih stabil daripada pohon tunggal.\n"
        "- Memakai data volume dari sumber yang satuannya konsisten agar fitur volume dapat digunakan.\n"
        "- Jika hasil akan dipakai untuk keputusan trading, menghitung keuntungan dan biaya transaksi, yang berada di "
        "luar batasan penelitian ini."
    )

st.divider()
st.caption("Sumber data: Investing.com (data historis harian Bitcoin). Model dilatih dan dievaluasi di notebook Google Colab; "
           "dashboard ini membaca hasilnya dari empat berkas CSV tanpa melatih ulang, sehingga angkanya sama dengan laporan "
           "dan dapat ditelusuri pada file Python.")
