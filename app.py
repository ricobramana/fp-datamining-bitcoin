"""
Dashboard Streamlit - Final Project Data Mining
Prediksi Arah Pergerakan Harga Harian Bitcoin (Naik/Turun) dengan Decision Tree
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------------ konfigurasi halaman
st.set_page_config(
    page_title="BTC Price Direction · Decision Tree",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ palet & styling kustom
WARNA = {
    "primer": "#0F172A",      # Slate 900
    "sekunder": "#475569",    # Slate 600
    "aksen": "#D97706",       # Amber 600 (nuansa Bitcoin)
    "naik": "#059669",        # Emerald 600
    "turun": "#E11D48",       # Rose 600
    "netral": "#64748B",      # Slate 500
    "latar_kartu": "#FFFFFF",
    "garis": "#E2E8F0",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
    }

    .stApp {
        background-color: #F8FAFC;
    }

    /* Header Utama */
    .main-header {
        padding-bottom: 1rem;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 1.5rem;
    }
    .main-kicker {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #D97706;
        margin-bottom: 0.25rem;
    }
    .main-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
        line-height: 1.25;
    }
    .main-subtitle {
        font-size: 0.92rem;
        color: #475569;
        margin-top: 0.35rem;
    }

    /* Kartu KPI */
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 500;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.4rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #64748B;
        margin-top: 0.3rem;
    }
    .badge-neg {
        color: #E11D48;
        font-weight: 600;
    }
    .badge-pos {
        color: #059669;
        font-weight: 600;
    }

    /* Kotak Catatan / Callout */
    .note-box {
        background-color: #FFFFFF;
        border-left: 3px solid #0F172A;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 1rem 1.25rem;
        margin: 1rem 0;
        font-size: 0.9rem;
        line-height: 1.55;
        color: #334155;
    }
    .note-box.warning {
        border-left-color: #D97706;
        background-color: #FFFBEB;
    }

    /* Judul Seksi */
    .section-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #0F172A;
        margin-top: 0.5rem;
        margin-bottom: 0.25rem;
    }
    .section-desc {
        font-size: 0.85rem;
        color: #64748B;
        margin-bottom: 0.75rem;
    }

    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        padding-top: 0.6rem;
        padding-bottom: 0.6rem;
        font-weight: 500;
        color: #64748B;
    }
    .stTabs [aria-selected="true"] {
        color: #0F172A !important;
        font-weight: 600 !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .sidebar-meta {
        font-size: 0.82rem;
        color: #475569;
        line-height: 1.6;
    }
    .code-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        background-color: #F1F5F9;
        padding: 0.45rem 0.65rem;
        border-radius: 6px;
        border: 1px solid #E2E8F0;
        color: #1E293B;
        display: block;
        margin-top: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ konstanta & load data
BASE = Path(__file__).parent
TANGGAL_AWAL_UJI = "2025-02-19"
FITUR = [
    "return_1d", "RSI_14", "MACD_pct", "MACD_signal_pct",
    "MACD_hist_pct", "jarak_MA_7", "jarak_MA_30"
]


def cari_file(nama):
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


def terapkan_tema_plotly(fig, tinggi=360, legenda_atas=True):
    fig.update_layout(
        height=tinggi,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=12, color="#334155"),
        margin=dict(l=16, r=16, t=28, b=16),
        xaxis=dict(
            showgrid=False,
            linecolor="#CBD5E1",
            tickfont=dict(color="#64748B"),
        ),
        yaxis=dict(
            gridcolor="#F1F5F9",
            zerolinecolor="#E2E8F0",
            tickfont=dict(color="#64748B"),
        ),
    )
    if legenda_atas:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                title=None,
            )
        )
    return fig


try:
    data, pred, metrik, fi = muat_data()
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {e.filename}. Pastikan keempat file CSV berada satu folder dengan app.py.")
    st.stop()

latih = data[data["Tanggal"] < TANGGAL_AWAL_UJI]
uji = data[data["Tanggal"] >= TANGGAL_AWAL_UJI]

# ------------------------------------------------------------------ sidebar metadata
with st.sidebar:
    st.markdown("### Spesifikasi Eksperimen")
    st.markdown(
        f"""
        <div class="sidebar-meta">
            <strong>Metodologi:</strong> CRISP-DM<br>
            <strong>Tugas:</strong> Klasifikasi Biner (H+1)<br>
            <strong>Pembagian Data:</strong> Kronologis 80:20<br>
            <strong>Batas Uji:</strong> {pd.Timestamp(TANGGAL_AWAL_UJI):%d %b %Y}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("**Rentang Observasi**")
    st.markdown(
        f"""
        <div class="sidebar-meta">
            • <strong>Keseluruhan:</strong> {data['Tanggal'].min():%d %b %Y} – {data['Tanggal'].max():%d %b %Y}<br>
            • <strong>Data Latih:</strong> {latih['Tanggal'].min():%d %b %Y} – {latih['Tanggal'].max():%d %b %Y}<br>
            • <strong>Data Uji:</strong> {uji['Tanggal'].min():%d %b %Y} – {uji['Tanggal'].max():%d %b %Y}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("**Hyperparameter Terpilih**")
    st.markdown(
        """
        <span class="code-pill">
        DecisionTreeClassifier(<br>
        &nbsp;&nbsp;criterion='entropy',<br>
        &nbsp;&nbsp;max_depth=6,<br>
        &nbsp;&nbsp;min_samples_leaf=10,<br>
        &nbsp;&nbsp;random_state=42<br>
        )
        </span>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Hasil GridSearchCV dengan TimeSeriesSplit (5 lipatan).")

# ------------------------------------------------------------------ header utama
st.markdown(
    """
    <div class="main-header">
        <div class="main-kicker">Final Project Data Mining · Klasifikasi Deret Waktu</div>
        <h1 class="main-title">Prediksi Arah Pergerakan Harga Harian Bitcoin</h1>
        <div class="main-subtitle">
            Evaluasi algoritma Decision Tree menggunakan 7 indikator teknikal harian (Return, RSI-14, MACD, dan deviasi Moving Average).
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Ringkasan Eksekutif",
    "Eksplorasi Data (EDA)",
    "Evaluasi Model",
    "Log Prediksi Uji",
])

# ------------------------------------------------------------------ TAB 1: RINGKASAN
with tab1:
    acc_uji = metrik.loc["Uji", "Accuracy"]
    baseline = latih["target"].mode()[0]
    baseline_acc = (uji["target"] == baseline).mean() * 100
    selisih = acc_uji - baseline_acc
    warna_selisih = "badge-pos" if selisih >= 0 else "badge-neg"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Total Sampel Harian</div>
                <div class="kpi-value">{len(data):,}</div>
                <div class="kpi-sub">Observasi siap pemodelan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Proporsi Latih / Uji</div>
                <div class="kpi-value">{len(latih):,} / {len(uji):,}</div>
                <div class="kpi-sub">Tanpa pengacakan (no leakage)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Akurasi Data Uji</div>
                <div class="kpi-value">{acc_uji:.2f}%</div>
                <div class="kpi-sub">IK 95%: 47,7% – 55,6%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Akurasi Baseline</div>
                <div class="kpi-value">{baseline_acc:.2f}%</div>
                <div class="kpi-sub">Selisih model: <span class="{warna_selisih}">{selisih:+.2f} poin</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="note-box">
            <strong>Temuan Utama:</strong> Model Decision Tree dilatih untuk mengklasifikasikan apakah harga penutupan Bitcoin besok akan <strong>naik (1)</strong> atau <strong>turun/tetap (0)</strong>. 
            Pada himpunan uji, performa model tidak berbeda secara signifikan dibandingkan tebakan kelas mayoritas (<em>baseline</em>), dengan nilai uji binomial <strong>p = 0,24</strong>. 
            Hal ini mengonfirmasi bahwa fluktuasi harga harian Bitcoin memiliki rasio <em>noise</em> tinggi dan sulit diprediksi hanya dari indikator teknikal historis.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Ringkasan visual cepat: Kurva harga + Komposisi target
    col_kiri, col_kanan = st.columns([2.2, 1])
    with col_kiri:
        st.markdown('<div class="section-title">Lintasan Harga Penutupan & Batas Pemisahan Data</div>', unsafe_allow_html=True)
        fig_ringkas = px.line(data, x="Tanggal", y="Close", labels={"Close": "Harga (USD)", "Tanggal": ""})
        fig_ringkas.update_traces(line=dict(color=WARNA["primer"], width=1.6))
        fig_ringkas.add_vrect(
            x0=pd.Timestamp(TANGGAL_AWAL_UJI),
            x1=data["Tanggal"].max(),
            fillcolor=WARNA["aksen"],
            opacity=0.08,
            layer="below",
            line_width=0,
        )
        fig_ringkas.add_vline(x=pd.Timestamp(TANGGAL_AWAL_UJI), line_dash="dot", line_color=WARNA["aksen"])
        fig_ringkas.add_annotation(
            x=pd.Timestamp(TANGGAL_AWAL_UJI),
            y=0.95,
            yref="paper",
            text=" Periode Uji (20%)",
            showarrow=False,
            xanchor="left",
            font=dict(color=WARNA["aksen"], size=11, weight="bold"),
        )
        fig_ringkas.update_layout(hovermode="x unified")
        st.plotly_chart(terapkan_tema_plotly(fig_ringkas, tinggi=320, legenda_atas=False), use_container_width=True)

    with col_kanan:
        st.markdown('<div class="section-title">Keseimbangan Kelas Target</div>', unsafe_allow_html=True)
        label_df = data["target"].map({1: "Naik (1)", 0: "Turun / Tetap (0)"}).value_counts().reset_index()
        label_df.columns = ["Kelas", "Jumlah"]
        fig_donut = px.pie(
            label_df,
            names="Kelas",
            values="Jumlah",
            hole=0.58,
            color="Kelas",
            color_discrete_map={"Naik (1)": WARNA["naik"], "Turun / Tetap (0)": WARNA["turun"]},
        )
        fig_donut.update_traces(textinfo="percent+label", textposition="outside")
        fig_donut.update_layout(showlegend=False)
        st.plotly_chart(terapkan_tema_plotly(fig_donut, tinggi=320, legenda_atas=False), use_container_width=True)


# ------------------------------------------------------------------ TAB 2: EDA
with tab2:
    col_head, col_ctrl = st.columns([3, 1])
    with col_head:
        st.markdown('<div class="section-title">1. Riwayat Harga Penutupan Bitcoin (USD)</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Perbandingan tren jangka panjang pada skala linear dan logaritmik.</div>', unsafe_allow_html=True)
    with col_ctrl:
        skala = st.radio("Skala Sumbu Y", ["Linear", "Logaritmik"], horizontal=True)

    fig_harga = px.line(data, x="Tanggal", y="Close", labels={"Close": "Harga Penutupan (USD)", "Tanggal": ""})
    fig_harga.update_traces(line=dict(color=WARNA["primer"], width=1.6))
    fig_harga.add_vline(x=pd.Timestamp(TANGGAL_AWAL_UJI), line_dash="dash", line_color=WARNA["turun"])
    fig_harga.add_annotation(
        x=pd.Timestamp(TANGGAL_AWAL_UJI),
        y=1,
        yref="paper",
        text=" Batas Data Uji",
        showarrow=False,
        xanchor="left",
        font=dict(color=WARNA["turun"], size=11),
    )
    if skala == "Logaritmik":
        fig_harga.update_yaxes(type="log")
    fig_harga.update_layout(hovermode="x unified")
    st.plotly_chart(terapkan_tema_plotly(fig_harga, tinggi=350, legenda_atas=False), use_container_width=True)

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-title">2. Proporsi Hari Naik per Tahun</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Garis putus-putus menandai ambang 50% (peluang acak).</div>', unsafe_allow_html=True)
        per_tahun = (data.groupby(data["Tanggal"].dt.year)["target"].mean() * 100).reset_index()
        per_tahun.columns = ["Tahun", "Persen naik"]
        per_tahun["Warna"] = np.where(per_tahun["Persen naik"] >= 50, "Dominan Naik", "Dominan Turun")
        fig_thn = px.bar(
            per_tahun,
            x="Tahun",
            y="Persen naik",
            text=per_tahun["Persen naik"].round(1).astype(str) + "%",
            color="Warna",
            color_discrete_map={"Dominan Naik": WARNA["naik"], "Dominan Turun": WARNA["netral"]},
        )
        fig_thn.add_hline(y=50, line_dash="dash", line_color=WARNA["primer"])
        fig_thn.update_yaxes(range=[0, 72], title="Hari Naik (%)")
        fig_thn.update_traces(textposition="outside")
        fig_thn.update_layout(showlegend=False)
        st.plotly_chart(terapkan_tema_plotly(fig_thn, tinggi=340, legenda_atas=False), use_container_width=True)

    with col_b:
        ac = data["return_1d"].autocorr(lag=1)
        st.markdown('<div class="section-title">3. Sebaran Return Harian (%)</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-desc">Autokorelasi lag-1 = <strong>{ac:.3f}</strong> (arah hari ini nyaris tidak berkorelasi dengan besok).</div>',
            unsafe_allow_html=True,
        )
        fig_ret = px.histogram(
            data,
            x="return_1d",
            nbins=75,
            labels={"return_1d": "Return Harian (%)", "count": "Frekuensi"},
            color_discrete_sequence=[WARNA["primer"]],
        )
        fig_ret.add_vline(x=0, line_dash="dot", line_color=WARNA["aksen"])
        st.plotly_chart(terapkan_tema_plotly(fig_ret, tinggi=340, legenda_atas=False), use_container_width=True)

    st.divider()

    col_c, col_d = st.columns([1, 1.15])
    with col_c:
        st.markdown('<div class="section-title">4. Sebaran Fitur Berdasarkan Label</div>', unsafe_allow_html=True)
        fitur_pilih = st.selectbox("Pilih Indikator Teknikal", FITUR, label_visibility="collapsed")
        tmp = data.assign(Label=data["target"].map({1: "Naik (1)", 0: "Turun/Tetap (0)"}))
        fig_box = px.box(
            tmp,
            x="Label",
            y=fitur_pilih,
            color="Label",
            points=False,
            color_discrete_map={"Naik (1)": WARNA["naik"], "Turun/Tetap (0)": WARNA["turun"]},
        )
        fig_box.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(terapkan_tema_plotly(fig_box, tinggi=360, legenda_atas=False), use_container_width=True)
        st.caption("Tumpang tindih antar-kuartil menunjukkan pemisahan linear yang lemah pada fitur tunggal.")

    with col_d:
        st.markdown('<div class="section-title">5. Matriks Korelasi Fitur (Data Latih)</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Korelasi tinggi antar-indikator MACD memecah bobot <em>feature importance</em>.</div>', unsafe_allow_html=True)
        kor = latih[FITUR].corr().round(2)
        fig_kor = px.imshow(
            kor,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_kor.update_coloraxes(showscale=False)
        st.plotly_chart(terapkan_tema_plotly(fig_kor, tinggi=360, legenda_atas=False), use_container_width=True)

    with st.expander("Lihat Tabel Statistik Deskriptif Fitur"):
        st.dataframe(data[["Close"] + FITUR].describe().T.round(3), use_container_width=True)


# ------------------------------------------------------------------ TAB 3: EVALUASI MODEL
with tab3:
    st.markdown('<div class="section-title">1. Perbandingan Metrik Evaluasi (Latih vs Uji)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-desc">Kelas positif adalah pergerakan Naik (1). Selisih akurasi mengindikasikan overfitting ringan.</div>', unsafe_allow_html=True)

    col_tbl, col_bar = st.columns([1, 1.4])
    with col_tbl:
        st.dataframe(metrik.round(2).style.format("{:.2f}%"), use_container_width=True)
        st.caption(
            "Model cenderung konservatif dalam memprediksi kenaikan, sehingga nilai Recall pada kelas naik jauh lebih rendah dibanding presisinya."
        )

    with col_bar:
        m_long = metrik.reset_index().rename(columns={"index": "Himpunan"})
        m_long = m_long.melt(id_vars=m_long.columns[0], var_name="Metrik", value_name="Nilai (%)")
        m_long.columns = ["Himpunan", "Metrik", "Nilai (%)"]
        fig_met = px.bar(
            m_long,
            x="Metrik",
            y="Nilai (%)",
            color="Himpunan",
            barmode="group",
            text=m_long["Nilai (%)"].round(1),
            color_discrete_map={"Latih": WARNA["netral"], "Uji": WARNA["primer"]},
        )
        fig_met.update_traces(textposition="outside")
        fig_met.update_yaxes(range=[0, 80])
        st.plotly_chart(terapkan_tema_plotly(fig_met, tinggi=300), use_container_width=True)

    st.divider()

    col_cm, col_base = st.columns(2)
    with col_cm:
        st.markdown('<div class="section-title">2. Confusion Matrix (Data Uji)</div>', unsafe_allow_html=True)
        cm = pd.crosstab(pred["target"], pred["prediksi"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        tn, fp, fn, tp = cm.loc[0, 0], cm.loc[0, 1], cm.loc[1, 0], cm.loc[1, 1]
        st.markdown(
            f'<div class="section-desc">Recall Naik: <strong>{tp/(tp+fn)*100:.2f}%</strong> · Recall Turun: <strong>{tn/(tn+fp)*100:.2f}%</strong></div>',
            unsafe_allow_html=True,
        )
        fig_cm = px.imshow(
            cm.values,
            text_auto=True,
            color_continuous_scale=[[0, "#F1F5F9"], [1, "#0F172A"]],
            x=["Prediksi Turun (0)", "Prediksi Naik (1)"],
            y=["Aktual Turun (0)", "Aktual Naik (1)"],
        )
        fig_cm.update_coloraxes(showscale=False)
        st.plotly_chart(terapkan_tema_plotly(fig_cm, tinggi=310, legenda_atas=False), use_container_width=True)

    with col_base:
        st.markdown('<div class="section-title">3. Perbandingan Terhadap Baseline Mayoritas</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Menguji apakah aturan pohon keputusan lebih unggul dari tebakan statis.</div>', unsafe_allow_html=True)
        base = (uji["target"] == latih["target"].mode()[0]).mean() * 100
        bandingan = pd.DataFrame({
            "Pendekatan": ["Baseline (Kelas Mayoritas)", "Decision Tree (max_depth=6)"],
            "Akurasi (%)": [base, metrik.loc["Uji", "Accuracy"]],
        })
        fig_vs = px.bar(
            bandingan,
            x="Pendekatan",
            y="Akurasi (%)",
            text=bandingan["Akurasi (%)"].round(2).astype(str) + "%",
            color="Pendekatan",
            color_discrete_map={
                "Baseline (Kelas Mayoritas)": WARNA["netral"],
                "Decision Tree (max_depth=6)": WARNA["aksen"],
            },
        )
        fig_vs.update_yaxes(range=[40, 62])
        fig_vs.update_traces(textposition="outside")
        fig_vs.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(terapkan_tema_plotly(fig_vs, tinggi=310, legenda_atas=False), use_container_width=True)

    st.divider()

    col_fi, col_blok = st.columns([1.25, 1])
    with col_fi:
        st.markdown('<div class="section-title">4. Kontribusi Fitur (Impurity vs Permutation)</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Simpangan baku permutation importance yang besar menandakan ketidakstabilan pada data uji.</div>', unsafe_allow_html=True)
        fi_plot = fi.copy()
        fi_plot.index.name = "Fitur"
        fi_plot = fi_plot.reset_index()
        fig_fi = go.Figure()
        fig_fi.add_bar(
            y=fi_plot["Fitur"],
            x=fi_plot["Impurity importance"] * 100,
            orientation="h",
            name="Impurity (%) - Latih",
            marker_color=WARNA["primer"],
        )
        fig_fi.add_bar(
            y=fi_plot["Fitur"],
            x=fi_plot["Permutation (poin akurasi)"],
            orientation="h",
            name="Permutation (poin) - Uji",
            marker_color=WARNA["aksen"],
            error_x=dict(type="data", array=fi_plot["Std"], color="#64748B", thickness=1.2),
        )
        fig_fi.update_layout(barmode="group", yaxis=dict(autorange="reversed"))
        st.plotly_chart(terapkan_tema_plotly(fig_fi, tinggi=350), use_container_width=True)

    with col_blok:
        st.markdown('<div class="section-title">5. Stabilitas Akurasi per Kuartal Uji</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Evaluasi konsistensi model ketika periode uji dibagi 4 blok kronologis.</div>', unsafe_allow_html=True)
        urut = pred.sort_values("Tanggal").reset_index(drop=True)
        batas = np.array_split(np.arange(len(urut)), 4)
        blok = [urut.iloc[idx] for idx in batas]
        base_label = latih["target"].mode()[0]
        baris = []
        for i, b in enumerate(blok, 1):
            acc_b = round((b["target"] == b["prediksi"]).mean() * 100, 2)
            base_b = round((b["target"] == base_label).mean() * 100, 2)
            baris.append({
                "Blok": f"Q{i}",
                "Rentang Tanggal": f"{b['Tanggal'].min():%d %b %y} – {b['Tanggal'].max():%d %b %y}",
                "Sampel": len(b),
                "Model (%)": acc_b,
                "Baseline (%)": base_b,
            })
        st.dataframe(pd.DataFrame(baris), hide_index=True, use_container_width=True)

        with st.expander("Detail Angka Feature Importance"):
            st.dataframe(fi.round(4), use_container_width=True)

    st.markdown(
        """
        <div class="note-box warning">
            <strong>Catatan Limitasi Praktis:</strong> Model cenderung memprediksi arah turun (hanya sekitar 29% prediksi bernilai naik), sehingga melewatkan sekitar 69% momentum kenaikan aktual. 
            Dengan karakteristik ini, model belum layak digunakan secara mandiri sebagai sinyal eksekusi trading.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ TAB 4: DATA PREDIKSI
with tab4:
    st.markdown('<div class="section-title">Log Hasil Prediksi pada Data Uji</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-desc">Rincian harian perbandingan kelas aktual terhadap keluaran model Decision Tree.</div>', unsafe_allow_html=True)

    ada = pred.copy()
    ada["Status"] = np.where(ada["target"] == ada["prediksi"], "Tepat", "Meleset")

    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        pilihan = st.multiselect(
            "Filter Status Prediksi",
            ["Tepat", "Meleset"],
            default=["Tepat", "Meleset"],
            label_visibility="collapsed",
        )
    with col_f2:
        st.download_button(
            "Unduh Data Prediksi (CSV)",
            pred.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_uji.csv",
            mime="text/csv",
            use_container_width=True,
        )

    tampil = ada[ada["Status"].isin(pilihan)]

    def gaya_status(val):
        if val == "Tepat":
            return "color: #059669; font-weight: 600;"
        return "color: #E11D48; font-weight: 600;"

    st.dataframe(
        tampil.style.map(gaya_status, subset=["Status"]),
        hide_index=True,
        use_container_width=True,
        height=440,
    )
    st.caption(f"Menampilkan {len(tampil):,} dari {len(ada):,} observasi data uji.")
