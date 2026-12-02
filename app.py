"""
Dashboard Streamlit - Final Project Data Mining
Prediksi Arah Pergerakan Harga Harian Bitcoin (Naik/Turun) dengan Decision Tree

Semua angka dibaca dari 4 file CSV hasil notebook Colab:
  data_siap_model.csv, hasil_prediksi_uji.csv, metrik_evaluasi.csv, feature_importance.csv
Taruh keempat file itu di folder yang SAMA dengan app.py.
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

# ------------------------------------------------------------------ header
st.title("📈 Prediksi Arah Harga Harian Bitcoin dengan Decision Tree")
st.caption("Final Project Data Mining | Task: Klasifikasi | Kerangka: CRISP-DM")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🏠 Ringkasan", "🔍 EDA", "🤖 Hasil Model", "📋 Data Prediksi"])

# ------------------------------------------------------------- tab ringkasan
with tab1:
    st.subheader("Ringkasan proyek")
    st.write(
        "Model Decision Tree memprediksi apakah harga penutupan Bitcoin **besok naik (1)** "
        "atau **turun/tetap (0)** memakai 7 indikator teknikal (return, RSI, MACD, jarak ke MA). "
        "Data dibagi kronologis 80:20 tanpa pengacakan agar tidak terjadi kebocoran data."
    )
    acc_uji = metrik.loc["Uji", "Accuracy"]
    baseline = latih["target"].mode()[0]
    baseline_acc = (uji["target"] == baseline).mean() * 100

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

# ------------------------------------------------------------------ tab EDA
with tab2:
    st.subheader("Exploratory Data Analysis")

    st.markdown("**1. Harga penutupan Bitcoin**")
    skala = st.radio("Skala sumbu Y", ["Linear", "Logaritmik"], horizontal=True)
    fig = px.line(data, x="Tanggal", y="Close", labels={"Close": "Harga penutupan (USD)"})
    fig.add_vline(x=pd.Timestamp(TANGGAL_AWAL_UJI), line_dash="dash", line_color="red")
    fig.add_annotation(x=pd.Timestamp(TANGGAL_AWAL_UJI), y=1, yref="paper",
                       text="Awal data uji", showarrow=False, xanchor="left", font_color="red")
    if skala == "Logaritmik":
        fig.update_yaxes(type="log")
    st.plotly_chart(fig)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**2. Distribusi label (naik vs turun)**")
        label = data["target"].map({1: "Naik (1)", 0: "Turun/tetap (0)"}).value_counts().reset_index()
        label.columns = ["Label", "Jumlah"]
        fig = px.bar(label, x="Label", y="Jumlah", text="Jumlah", color="Label")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig)
        st.caption(f"Hari naik: {data['target'].mean()*100:.2f}% dari {len(data):,} hari.")

    with col_b:
        st.markdown("**3. Persentase hari naik per tahun**")
        per_tahun = (data.groupby(data["Tanggal"].dt.year)["target"].mean() * 100).reset_index()
        per_tahun.columns = ["Tahun", "Persen naik"]
        fig = px.bar(per_tahun, x="Tahun", y="Persen naik", text=per_tahun["Persen naik"].round(1))
        fig.add_hline(y=50, line_dash="dash")
        fig.update_yaxes(range=[0, 70])
        st.plotly_chart(fig)
        st.caption("Garis putus-putus = 50%. Proporsi bergeser antartahun.")

    st.markdown("**4. Distribusi return harian (%)**")
    fig = px.histogram(data, x="return_1d", nbins=80, labels={"return_1d": "Return harian (%)"})
    st.plotly_chart(fig)
    ac = data["return_1d"].autocorr(lag=1)
    st.caption(f"Autokorelasi return lag-1 = {ac:.3f}. Mendekati nol, artinya arah hari ini "
               "hampir tidak memberi informasi tentang arah besok.")

    st.markdown("**5. Distribusi fitur menurut label**")
    fitur_pilih = st.selectbox("Pilih fitur", FITUR)
    tmp = data.assign(Label=data["target"].map({1: "Naik", 0: "Turun/tetap"}))
    fig = px.box(tmp, x="Label", y=fitur_pilih, color="Label", points=False)
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig)

    st.markdown("**6. Korelasi antarfitur (data latih)**")
    kor = latih[FITUR].corr().round(2)
    fig = px.imshow(kor, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(fig)
    st.caption("Korelasi tinggi (misal MACD_pct vs MACD_signal_pct = 0,96) membuat "
               "feature importance terbagi antarfitur.")

    with st.expander("Statistik deskriptif fitur"):
        st.dataframe(data[["Close"] + FITUR].describe().T.round(3))

# --------------------------------------------------------------- tab model
with tab3:
    st.subheader("Hasil Modeling dan Evaluation")
    st.markdown(
        "**Model akhir:** `DecisionTreeClassifier(criterion='entropy', max_depth=6, "
        "min_samples_leaf=10, random_state=42)` hasil GridSearchCV + TimeSeriesSplit (5 lipatan)."
    )

    st.markdown("**1. Metrik evaluasi (kelas positif: naik)**")
    st.dataframe(metrik.round(2).style.format("{:.2f}"))
    m_long = metrik.reset_index().rename(columns={"index": "Himpunan"})
    m_long = m_long.melt(id_vars=m_long.columns[0], var_name="Metrik", value_name="Nilai (%)")
    m_long.columns = ["Himpunan", "Metrik", "Nilai (%)"]
    fig = px.bar(m_long, x="Metrik", y="Nilai (%)", color="Himpunan", barmode="group",
                 text=m_long["Nilai (%)"].round(1))
    st.plotly_chart(fig)
    st.caption("Selisih latih dan uji (accuracy 58,28 vs 51,63) menunjukkan overfitting ringan.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**2. Confusion matrix (data uji)**")
        cm = pd.crosstab(pred["target"], pred["prediksi"]).reindex(
            index=[0, 1], columns=[0, 1], fill_value=0)
        fig = px.imshow(cm.values, text_auto=True, color_continuous_scale="Blues",
                        x=["Prediksi turun", "Prediksi naik"],
                        y=["Aktual turun", "Aktual naik"])
        st.plotly_chart(fig)
        tn, fp, fn, tp = cm.loc[0, 0], cm.loc[0, 1], cm.loc[1, 0], cm.loc[1, 1]
        st.caption(f"Recall naik = {tp/(tp+fn)*100:.2f}% | Recall turun = {tn/(tn+fp)*100:.2f}%")

    with col2:
        st.markdown("**3. Baseline vs model (data uji)**")
        base = (uji["target"] == latih["target"].mode()[0]).mean() * 100
        bandingan = pd.DataFrame({
            "Model": ["Baseline (mayoritas data latih)", "Decision Tree"],
            "Akurasi (%)": [base, metrik.loc["Uji", "Accuracy"]]})
        fig = px.bar(bandingan, x="Model", y="Akurasi (%)", text=bandingan["Akurasi (%)"].round(2))
        fig.update_yaxes(range=[40, 60])
        st.plotly_chart(fig)
        st.caption("Selisih kecil dan tidak signifikan secara statistik.")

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
    with st.expander("Tabel feature importance"):
        st.dataframe(fi.round(4))

    st.markdown("**5. Akurasi per blok waktu (data uji dibagi 4)**")
    urut = pred.sort_values("Tanggal").reset_index(drop=True)
    batas = np.array_split(np.arange(len(urut)), 4)
    blok = [urut.iloc[idx] for idx in batas]
    base_label = latih["target"].mode()[0]
    baris = []
    for i, b in enumerate(blok, 1):
        baris.append({
            "Blok": i,
            "Periode": f"{b['Tanggal'].min():%d %b %Y} – {b['Tanggal'].max():%d %b %Y}",
            "n": len(b),
            "Akurasi model (%)": round((b["target"] == b["prediksi"]).mean() * 100, 2),
            "Baseline (%)": round((b["target"] == base_label).mean() * 100, 2)})
    st.dataframe(pd.DataFrame(baris), hide_index=True)

    st.warning(
        "**Interpretasi:** model cenderung menebak 'turun' (hanya ±29% prediksi naik), sehingga "
        "melewatkan sekitar 69% hari naik. Model belum layak dijadikan dasar keputusan trading."
    )

# ------------------------------------------------------------- tab prediksi
with tab4:
    st.subheader("Prediksi pada data uji")
    ada = pred.copy()
    ada["Benar?"] = np.where(ada["target"] == ada["prediksi"], "✅", "❌")
    pilihan = st.multiselect("Filter hasil", ["✅", "❌"], default=["✅", "❌"])
    tampil = ada[ada["Benar?"].isin(pilihan)]
    st.dataframe(tampil, hide_index=True)
    st.caption(f"Menampilkan {len(tampil)} dari {len(ada)} baris.")
    st.download_button("⬇️ Unduh hasil prediksi (CSV)",
                       pred.to_csv(index=False).encode("utf-8"),
                       file_name="hasil_prediksi_uji.csv", mime="text/csv")
