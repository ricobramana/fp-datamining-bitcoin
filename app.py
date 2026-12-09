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

st.set_page_config(
    page_title="BTC Direction | Decision Tree",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE = Path(__file__).parent
TANGGAL_AWAL_UJI = "2025-02-19"  # batas data latih | data uji (sesuai Tabel 3.4 laporan)
FITUR = [
    "return_1d",
    "RSI_14",
    "MACD_pct",
    "MACD_signal_pct",
    "MACD_hist_pct",
    "jarak_MA_7",
    "jarak_MA_30",
]

# Palet warna terukur: netral abu-abu kebiruan + slate/teal + amber lembut
C_INK = "#0F172A"
C_MUTED = "#475569"
C_BORDER = "#E2E8F0"
C_SURFACE = "#FFFFFF"
C_BG = "#F8FAFC"
C_PRIMARY = "#0F766E"    # teal gelap (naik / model / aksen utama)
C_SECONDARY = "#334155"  # slate gelap (turun / baseline)
C_ACCENT = "#B45309"     # amber gelap (peringatan / garis batas)
C_SOFT_TEAL = "#CCFBF1"
C_SOFT_AMBER = "#FEF3C7"


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                color: {C_INK};
            }}

            code, pre, [data-testid="stMetricValue"] {{
                font-family: 'JetBrains Mono', monospace;
            }}

            .stApp {{
                background-color: {C_BG};
            }}

            .block-container {{
                padding-top: 2rem;
                padding-bottom: 3rem;
                max-width: 1200px;
            }}

            /* Header block */
            .app-header {{
                background: {C_SURFACE};
                border: 1px solid {C_BORDER};
                border-radius: 10px;
                padding: 1.25rem 1.5rem;
                margin-bottom: 1.25rem;
            }}
            .app-kicker {{
                font-size: 0.75rem;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: {C_PRIMARY};
                margin-bottom: 0.35rem;
            }}
            .app-title {{
                font-size: 1.55rem;
                font-weight: 700;
                letter-spacing: -0.02em;
                color: {C_INK};
                margin: 0 0 0.3rem 0;
                line-height: 1.25;
            }}
            .app-subtitle {{
                font-size: 0.9rem;
                color: {C_MUTED};
                margin: 0;
            }}

            /* Metric cards */
            [data-testid="stMetric"] {{
                background-color: {C_SURFACE};
                border: 1px solid {C_BORDER};
                border-radius: 10px;
                padding: 0.9rem 1.1rem;
            }}
            [data-testid="stMetricLabel"] {{
                font-size: 0.78rem;
                font-weight: 500;
                color: {C_MUTED};
            }}
            [data-testid="stMetricValue"] {{
                font-size: 1.45rem;
                font-weight: 600;
                color: {C_INK};
            }}

            /* Tabs styling */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.5rem;
                border-bottom: 1px solid {C_BORDER};
                padding-bottom: 0.25rem;
                margin-bottom: 1rem;
            }}
            .stTabs [data-baseweb="tab"] {{
                background-color: transparent;
                border-radius: 8px 8px 0 0;
                padding: 0.55rem 1rem;
                font-weight: 500;
                font-size: 0.9rem;
                color: {C_MUTED};
            }}
            .stTabs [aria-selected="true"] {{
                color: {C_PRIMARY} !important;
                font-weight: 600;
                background-color: {C_SURFACE} !important;
                border: 1px solid {C_BORDER};
                border-bottom-color: {C_SURFACE} !important;
            }}

            /* Chart card wrapper */
            .chart-card {{
                background-color: {C_SURFACE};
                border: 1px solid {C_BORDER};
                border-radius: 10px;
                padding: 1rem 1.1rem 0.4rem 1.1rem;
                margin-bottom: 1rem;
            }}
            .chart-title {{
                font-size: 0.95rem;
                font-weight: 600;
                color: {C_INK};
                margin: 0 0 0.25rem 0;
            }}
            .chart-note {{
                font-size: 0.8rem;
                color: {C_MUTED};
                margin: 0.2rem 0 0.6rem 0;
            }}

            /* Period strip */
            .period-box {{
                background-color: {C_SURFACE};
                border: 1px solid {C_BORDER};
                border-left: 3px solid {C_PRIMARY};
                border-radius: 8px;
                padding: 0.85rem 1.1rem;
                font-size: 0.88rem;
                line-height: 1.65;
            }}

            /* Dataframe border */
            [data-testid="stDataFrame"] {{
                border: 1px solid {C_BORDER};
                border-radius: 8px;
                overflow: hidden;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 380, legend_top: bool = False) -> go.Figure:
    """Samakan tampilan grafik Plotly agar bersih, kontras, dan menyatu dengan tema."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color=C_INK),
        margin=dict(l=12, r=12, t=36 if legend_top else 24, b=12),
        hovermode="x unified" if len(fig.data) > 0 and fig.data[0].type == "scatter" else "closest",
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=C_BORDER,
        tickfont=dict(color=C_MUTED, size=11),
        title_font=dict(color=C_MUTED, size=12),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EEF2F6",
        zeroline=False,
        linecolor=C_BORDER,
        tickfont=dict(color=C_MUTED, size=11),
        title_font=dict(color=C_MUTED, size=12),
    )
    if legend_top:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11),
            )
        )
    return fig


# ---------------------------------------------------------------- load data
def cari_file(nama: str) -> Path:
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


inject_css()

try:
    data, pred, metrik, fi = muat_data()
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {e.filename}. Pastikan 4 file CSV satu folder dengan app.py.")
    st.stop()

latih = data[data["Tanggal"] < TANGGAL_AWAL_UJI]
uji = data[data["Tanggal"] >= TANGGAL_AWAL_UJI]

# ------------------------------------------------------------------ header
st.markdown(
    """
    <div class="app-header">
        <div class="app-kicker">Final Project Data Mining · Klasifikasi · CRISP-DM</div>
        <h1 class="app-title">Prediksi Arah Harga Harian Bitcoin dengan Decision Tree</h1>
        <p class="app-subtitle">Evaluasi model klasifikasi pergerakan harga penutupan harian (naik vs turun/tetap) berbasis indikator teknikal.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Ringkasan", "EDA", "Hasil Model", "Data Prediksi"]
)

# ------------------------------------------------------------- tab ringkasan
with tab1:
    st.markdown("### Ringkasan proyek")
    st.write(
        "Model Decision Tree memprediksi apakah harga penutupan Bitcoin **besok naik (1)** "
        "atau **turun/tetap (0)** memakai 7 indikator teknikal (return, RSI, MACD, jarak ke MA). "
        "Pembagian data dilakukan secara kronologis (80:20) tanpa pengacakan untuk mencegah kebocoran informasi waktu."
    )

    acc_uji = metrik.loc["Uji", "Accuracy"]
    baseline = latih["target"].mode()[0]
    baseline_acc = (uji["target"] == baseline).mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah data siap model", f"{len(data):,}")
    c2.metric("Data latih / uji", f"{len(latih):,} / {len(uji):,}")
    c3.metric("Akurasi uji", f"{acc_uji:.2f}%")
    c4.metric(
        "Baseline (mayoritas data latih)",
        f"{baseline_acc:.2f}%",
        delta=f"{acc_uji - baseline_acc:+.2f} poin",
        delta_color="normal",
    )

    st.write("")
    st.info(
        "Akurasi model tidak berbeda bermakna dari tebakan acak maupun baseline "
        "(uji binomial p = 0,24 terhadap baseline; selang kepercayaan 95% = 47,7%–55,6%). "
        "Temuan ini menunjukkan bahwa memprediksi arah harian Bitcoin dari indikator "
        "teknikal saja sangat terbatas."
    )

    st.markdown(
        f"""
        <div class="period-box">
            <strong>Periode data:</strong> {data['Tanggal'].min():%d %b %Y} – {data['Tanggal'].max():%d %b %Y}<br>
            <strong>Periode latih:</strong> {latih['Tanggal'].min():%d %b %Y} – {latih['Tanggal'].max():%d %b %Y}<br>
            <strong>Periode uji:</strong> {uji['Tanggal'].min():%d %b %Y} – {uji['Tanggal'].max():%d %b %Y}
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------ tab EDA
with tab2:
    st.markdown("### Exploratory Data Analysis")

    # 1. Harga penutupan
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<p class="chart-title">1. Harga penutupan Bitcoin (USD)</p>', unsafe_allow_html=True)
    skala = st.radio("Skala sumbu Y", ["Linear", "Logaritmik"], horizontal=True, label_visibility="collapsed")
    fig = px.line(data, x="Tanggal", y="Close", labels={"Close": "Harga penutupan (USD)"})
    fig.update_traces(line=dict(color=C_PRIMARY, width=1.8))
    fig.add_vline(x=pd.Timestamp(TANGGAL_AWAL_UJI), line_dash="dash", line_color=C_ACCENT, line_width=1.5)
    fig.add_annotation(
        x=pd.Timestamp(TANGGAL_AWAL_UJI),
        y=0.96,
        yref="paper",
        text="Awal data uji",
        showarrow=False,
        xanchor="left",
        xshift=6,
        font=dict(color=C_ACCENT, size=11, weight="bold"),
    )
    if skala == "Logaritmik":
        fig.update_yaxes(type="log")
    st.plotly_chart(style_fig(fig, height=360), use_container_width=True)
    st.markdown(
        f'<p class="chart-note">Skala aktif: <strong>{skala}</strong>. Garis putus-putus menandai batas awal periode uji ({TANGGAL_AWAL_UJI}).</p>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # 2 & 3. Distribusi label & per tahun
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<p class="chart-title">2. Distribusi label (naik vs turun/tetap)</p>', unsafe_allow_html=True)
        label = data["target"].map({1: "Naik (1)", 0: "Turun/tetap (0)"}).value_counts().reset_index()
        label.columns = ["Label", "Jumlah"]
        fig = px.bar(
            label,
            x="Label",
            y="Jumlah",
            text="Jumlah",
            color="Label",
            color_discrete_map={"Naik (1)": C_PRIMARY, "Turun/tetap (0)": C_SECONDARY},
        )
        fig.update_traces(textposition="outside", marker_line_width=0)
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, height=320), use_container_width=True)
        st.markdown(
            f'<p class="chart-note">Hari naik: <strong>{data["target"].mean()*100:.2f}%</strong> dari {len(data):,} hari pengamatan.</p>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<p class="chart-title">3. Persentase hari naik per tahun</p>', unsafe_allow_html=True)
        per_tahun = (data.groupby(data["Tanggal"].dt.year)["target"].mean() * 100).reset_index()
        per_tahun.columns = ["Tahun", "Persen naik"]
        fig = px.bar(
            per_tahun,
            x="Tahun",
            y="Persen naik",
            text=per_tahun["Persen naik"].round(1),
        )
        fig.update_traces(marker_color=C_PRIMARY, textposition="outside", marker_line_width=0)
        fig.add_hline(y=50, line_dash="dash", line_color=C_MUTED, line_width=1.2)
        fig.update_yaxes(range=[0, 72], ticksuffix="%")
        st.plotly_chart(style_fig(fig, height=320), use_container_width=True)
        st.markdown(
            '<p class="chart-note">Garis putus-putus = 50%. Proporsi hari naik bergeser antartahun.</p>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # 4. Return harian
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<p class="chart-title">4. Distribusi return harian (%)</p>', unsafe_allow_html=True)
    fig = px.histogram(data, x="return_1d", nbins=80, labels={"return_1d": "Return harian (%)"})
    fig.update_traces(marker_color=C_SECONDARY, marker_line_color=C_SURFACE, marker_line_width=0.4)
    st.plotly_chart(style_fig(fig, height=310), use_container_width=True)
    ac = data["return_1d"].autocorr(lag=1)
    st.markdown(
        f'<p class="chart-note">Autokorelasi return lag-1 = <strong>{ac:.3f}</strong>. Nilainya dekat nol, sehingga pergerakan hari ini hampir tidak memberi sinyal arah besok.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # 5. Boxplot fitur menurut label
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<p class="chart-title">5. Distribusi fitur menurut label</p>', unsafe_allow_html=True)
    fitur_pilih = st.selectbox("Pilih fitur", FITUR)
    tmp = data.assign(Label=data["target"].map({1: "Naik", 0: "Turun/tetap"}))
    fig = px.box(
        tmp,
        x="Label",
        y=fitur_pilih,
        color="Label",
        points=False,
        color_discrete_map={"Naik": C_PRIMARY, "Turun/tetap": C_SECONDARY},
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(style_fig(fig, height=320), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # 6. Korelasi antarfitur
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<p class="chart-title">6. Korelasi antarfitur (data latih)</p>', unsafe_allow_html=True)
    kor = latih[FITUR].corr().round(2)
    fig = px.imshow(
        kor,
        text_auto=True,
        color_continuous_scale="Tealrose",
        zmin=-1,
        zmax=1,
    )
    st.plotly_chart(style_fig(fig, height=400), use_container_width=True)
    st.markdown(
        '<p class="chart-note">Korelasi tinggi antarindikator turunan (misalnya MACD dan sinyal MACD) membuat pentingnya fitur terbagi.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Statistik deskriptif fitur"):
        st.dataframe(data[["Close"] + FITUR].describe().T.round(3), use_container_width=True)

# --------------------------------------------------------------- tab model
with tab3:
    st.markdown("### Hasil Modeling dan Evaluation")
    st.markdown(
        "**Konfigurasi model akhir:** `DecisionTreeClassifier(criterion='entropy', max_depth=6, "
        "min_samples_leaf=10, random_state=42)` melalui `GridSearchCV` + `TimeSeriesSplit` (5 lipatan)."
    )

    # 1. Metrik evaluasi
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<p class="chart-title">1. Metrik evaluasi (kelas positif: naik)</p>', unsafe_allow_html=True)
    st.dataframe(metrik.round(2).style.format("{:.2f}"), use_container_width=True)
    m_long = metrik.reset_index().rename(columns={"index": "Himpunan"})
    m_long = m_long.melt(id_vars=m_long.columns[0], var_name="Metrik", value_name="Nilai (%)")
    m_long.columns = ["Himpunan", "Metrik", "Nilai (%)"]
    fig = px.bar(
        m_long,
        x="Metrik",
        y="Nilai (%)",
        color="Himpunan",
        barmode="group",
        text=m_long["Nilai (%)"].round(1),
        color_discrete_sequence=[C_SECONDARY, C_PRIMARY, C_ACCENT],
    )
    fig.update_traces(textposition="outside", marker_line_width=0)
    st.plotly_chart(style_fig(fig, height=340, legend_top=True), use_container_width=True)
    st.markdown(
        '<p class="chart-note">Selisih performa antara data latih dan data uji mengindikasikan overfitting ringan.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # 2 & 3. Confusion matrix & Baseline
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<p class="chart-title">2. Confusion matrix (data uji)</p>', unsafe_allow_html=True)
        cm = pd.crosstab(pred["target"], pred["prediksi"]).reindex(
            index=[0, 1], columns=[0, 1], fill_value=0
        )
        fig = px.imshow(
            cm.values,
            text_auto=True,
            color_continuous_scale=[[0, "#F1F5F9"], [1, C_PRIMARY]],
            x=["Prediksi turun", "Prediksi naik"],
            y=["Aktual turun", "Aktual naik"],
        )
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style_fig(fig, height=320), use_container_width=True)
        tn, fp, fn, tp = cm.loc[0, 0], cm.loc[0, 1], cm.loc[1, 0], cm.loc[1, 1]
        st.markdown(
            f'<p class="chart-note">Recall naik = <strong>{tp/(tp+fn)*100:.2f}%</strong> · Recall turun = <strong>{tn/(tn+fp)*100:.2f}%</strong></p>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<p class="chart-title">3. Baseline vs model (data uji)</p>', unsafe_allow_html=True)
        base = (uji["target"] == latih["target"].mode()[0]).mean() * 100
        bandingan = pd.DataFrame(
            {
                "Model": ["Baseline (mayoritas latih)", "Decision Tree"],
                "Akurasi (%)": [base, metrik.loc["Uji", "Accuracy"]],
            }
        )
        fig = px.bar(
            bandingan,
            x="Model",
            y="Akurasi (%)",
            text=bandingan["Akurasi (%)"].round(2),
            color="Model",
            color_discrete_map={
                "Baseline (mayoritas latih)": C_SECONDARY,
                "Decision Tree": C_PRIMARY,
            },
        )
        fig.update_traces(textposition="outside", marker_line_width=0)
        fig.update_layout(showlegend=False)
        fig.update_yaxes(range=[40, 62], ticksuffix="%")
        st.plotly_chart(style_fig(fig, height=320), use_container_width=True)
        st.markdown(
            '<p class="chart-note">Selisih akurasi relatif tipis dan tidak berbeda signifikan secara statistik.</p>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # 4. Feature importance
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<p class="chart-title">4. Tingkat kepentingan fitur</p>', unsafe_allow_html=True)
    fi_plot = fi.copy()
    fi_plot.index.name = "Fitur"
    fi_plot = fi_plot.reset_index()
    fig = go.Figure()
    fig.add_bar(
        y=fi_plot["Fitur"],
        x=fi_plot["Impurity importance"] * 100,
        orientation="h",
        name="Impurity importance (%) - data latih",
        marker_color=C_PRIMARY,
    )
    fig.add_bar(
        y=fi_plot["Fitur"],
        x=fi_plot["Permutation (poin akurasi)"],
        orientation="h",
        name="Permutation (poin akurasi) - data uji",
        marker_color=C_SECONDARY,
        error_x=dict(type="data", array=fi_plot["Std"], color=C_ACCENT),
    )
    fig.update_layout(barmode="group", yaxis=dict(autorange="reversed"))
    st.plotly_chart(style_fig(fig, height=380, legend_top=True), use_container_width=True)
    st.markdown(
        '<p class="chart-note">Impurity importance mencerminkan frekuensi pemecahan node pada data latih; permutation importance pada data uji bervariasi dengan simpangan baku yang cukup besar.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Tabel feature importance"):
        st.dataframe(fi.round(4), use_container_width=True)

    # 5. Akurasi per blok waktu
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<p class="chart-title">5. Akurasi per blok waktu (data uji dibagi 4)</p>', unsafe_allow_html=True)
    urut = pred.sort_values("Tanggal").reset_index(drop=True)
    batas = np.array_split(np.arange(len(urut)), 4)
    blok = [urut.iloc[idx] for idx in batas]
    base_label = latih["target"].mode()[0]
    baris = []
    for i, b in enumerate(blok, 1):
        baris.append(
            {
                "Blok": i,
                "Periode": f"{b['Tanggal'].min():%d %b %Y} – {b['Tanggal'].max():%d %b %Y}",
                "n": len(b),
                "Akurasi model (%)": round((b["target"] == b["prediksi"]).mean() * 100, 2),
                "Baseline (%)": round((b["target"] == base_label).mean() * 100, 2),
            }
        )
    st.dataframe(pd.DataFrame(baris), hide_index=True, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.warning(
        "**Interpretasi:** model cenderung memprediksi 'turun' (sekitar ±29% prediksi naik), sehingga "
        "melewatkan sekitar 69% hari naik aktual. Model belum layak dijadikan dasar keputusan trading."
    )

# ------------------------------------------------------------- tab prediksi
with tab4:
    st.markdown("### Prediksi pada data uji")
    ada = pred.copy()
    ada["Benar?"] = np.where(ada["target"] == ada["prediksi"], "Benar", "Salah")

    col_f, col_d = st.columns([3, 1])
    with col_f:
        pilihan = st.multiselect("Filter status prediksi", ["Benar", "Salah"], default=["Benar", "Salah"])
    with col_d:
        st.write("")
        st.download_button(
            "Unduh hasil prediksi (CSV)",
            pred.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_uji.csv",
            mime="text/csv",
            use_container_width=True,
        )

    tampil = ada[ada["Benar?"].isin(pilihan)]
    st.dataframe(tampil, hide_index=True, use_container_width=True)
    st.caption(f"Menampilkan {len(tampil):,} dari {len(ada):,} baris data uji.")
  
