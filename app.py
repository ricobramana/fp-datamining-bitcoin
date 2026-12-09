"""
Dashboard Streamlit - Final Project Data Mining
Prediksi arah harga harian Bitcoin (naik/turun) dengan Decision Tree.

Dashboard ini hanya MENAMPILKAN hasil dari notebook (4 file CSV di folder yang sama).
Model tidak dilatih ulang di sini, sehingga angkanya selalu sama dengan laporan.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Bitcoin naik atau turun? | FP Data Mining",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------- warna
TINTA = "#1B2433"      # teks utama
ABU = "#667085"        # teks sekunder
GARIS = "#D9DEE8"      # garis tipis
KERTAS = "#F3F5F9"     # latar halaman
KOBALT = "#2F4BD8"     # naik / model
AMBAR = "#E39B14"      # turun / pembanding
PUCAT = "#EEF1F8"

# ----------------------------------------------------------------------------- gaya halaman
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap');

.stApp { background: #F3F5F9; color: #1B2433; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1040px; padding: 2.4rem 1.5rem 4rem; }

.judul {
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700;
  font-size: clamp(1.8rem, 4.2vw, 2.7rem); line-height: 1.1; letter-spacing: -0.02em;
  margin: 0 0 0.9rem; max-width: 26ch; color: #1B2433;
}
.pengantar {
  font-family: 'Source Serif 4', Georgia, serif; font-size: 1.08rem; line-height: 1.6;
  color: #3C4658; max-width: 62ch; margin: 0 0 1.6rem;
}
.sub {
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.25rem;
  letter-spacing: -0.01em; margin: 2.4rem 0 0.2rem; color: #1B2433;
}
.cara {
  font-family: 'Source Serif 4', Georgia, serif; font-size: 0.93rem; line-height: 1.55;
  color: #667085; max-width: 70ch; margin: 0 0 0.8rem;
}
.cara b { color: #1B2433; font-weight: 600; }
.vonis {
  font-family: 'Source Serif 4', Georgia, serif; font-size: 1.1rem; line-height: 1.6;
  color: #1B2433; max-width: 66ch; border-left: 3px solid #2F4BD8;
  padding: 0.15rem 0 0.15rem 1rem; margin: 0.4rem 0 1.8rem;
}
.catatan {
  font-family: 'Source Serif 4', Georgia, serif; font-size: 1rem; line-height: 1.6;
  color: #1B2433; max-width: 68ch; border-left: 3px solid #E39B14;
  padding: 0.15rem 0 0.15rem 1rem; margin: 1.6rem 0 0.4rem;
}
.hero { margin: 0.2rem 0 0.4rem; }
.hero { overflow-x: auto; }
.hero svg { width: 100%; min-width: 640px; height: auto; display: block; }
.sumber {
  font-family: 'Source Serif 4', Georgia, serif; font-size: 0.85rem; color: #667085;
  margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #D9DEE8; max-width: 70ch;
}

.spek { border-collapse: collapse; width: 100%; max-width: 860px; }
.spek td { padding: 0.55rem 0; border: 0; border-top: 1px solid #D9DEE8; vertical-align: top; background: transparent;
  font-family: 'Source Serif 4', Georgia, serif; font-size: 0.97rem; color: #1B2433; }
.spek td:first-child { width: 9rem; color: #667085; padding-right: 1rem; }

.tbl { border-collapse: collapse; width: 100%; font-size: 0.93rem; font-variant-numeric: tabular-nums; }
.tbl th { text-align: right; font-weight: 600; color: #667085; padding: 0.5rem 0.6rem;
  border: 0; border-bottom: 2px solid #1B2433; background: transparent; font-family: 'Bricolage Grotesque', sans-serif; }
.tbl td { text-align: right; padding: 0.5rem 0.6rem; border: 0; border-bottom: 1px solid #D9DEE8; color: #1B2433; background: transparent; }
.tbl th:first-child, .tbl td:first-child { text-align: left; }
.tbl .kiri { text-align: left; }
.tbl .plus { color: #2F4BD8; font-weight: 600; }
.tbl .minus { color: #B7770A; font-weight: 600; }

.proporsi { display: flex; height: 2.4rem; border-radius: 3px; overflow: hidden; margin: 0.5rem 0 0.3rem;
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 500; font-size: 0.92rem; }
.proporsi div { display: flex; align-items: center; padding: 0 0.8rem; white-space: nowrap; }


section[data-testid="stSidebar"] { background: #E9EDF5; border-right: 1px solid #D9DEE8; }
.sb-judul { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.1rem; margin: 0.4rem 0 0.8rem; color: #1B2433; }
.sb-sub { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 0.95rem; margin: 1.4rem 0 0.5rem; color: #1B2433;
  padding-top: 1rem; border-top: 1px solid #D0D6E2; }
.sb dt { font-family: 'Source Serif 4', Georgia, serif; font-size: 0.8rem; color: #667085; margin: 0; }
.sb dd { font-family: 'Source Serif 4', Georgia, serif; font-size: 0.92rem; color: #1B2433; margin: 0 0 0.65rem; line-height: 1.4; }
.kode { display: block; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.78rem; line-height: 1.55;
  background: #F7F8FB; border: 1px solid #D0D6E2; border-radius: 4px; padding: 0.6rem 0.75rem; color: #1B2433; }

.kpis { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 2px solid #1B2433; border-bottom: 1px solid #D9DEE8; margin: 0.4rem 0 1.6rem; }
.kpi { padding: 1rem 1.2rem 1.1rem; border-left: 1px solid #D9DEE8; }
.kpi:first-child { border-left: 0; padding-left: 0; }
.kpi-l { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 500; font-size: 0.9rem; color: #667085; margin-bottom: 0.35rem; }
.kpi-v { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 2rem; letter-spacing: -0.02em; line-height: 1.1; color: #1B2433; font-variant-numeric: tabular-nums; }
.kpi-s { font-family: 'Source Serif 4', Georgia, serif; font-size: 0.86rem; color: #667085; margin-top: 0.4rem; line-height: 1.4; }
.kpi-s .plus { color: #2F4BD8; font-weight: 600; }
.kpi-s .minus { color: #B7770A; font-weight: 600; }
@media (max-width: 760px) { .kpis { grid-template-columns: 1fr 1fr; } .kpi:nth-child(3) { border-left: 0; padding-left: 0; } .kpi { border-top: 1px solid #D9DEE8; } }

.stTabs [data-baseweb="tab-list"] { gap: 2rem; border-bottom: 1px solid #D9DEE8; }
.stTabs [data-baseweb="tab"] { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.02rem;
  font-weight: 500; padding: 0.75rem 0; background: transparent; color: #667085; }
.stTabs [aria-selected="true"] { color: #1B2433; font-weight: 700; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #2F4BD8; height: 3px; }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------- konstanta
BASE = Path(__file__).parent
TANGGAL_AWAL_UJI = "2025-02-19"  # batas data latih | data uji (Tabel 3.4 laporan)
FITUR = ["return_1d", "RSI_14", "MACD_pct", "MACD_signal_pct",
         "MACD_hist_pct", "jarak_MA_7", "jarak_MA_30"]

# Angka uji signifikansi dari Bab III laporan (uji binomial dua sisi, Clopper-Pearson)
IK_BAWAH, IK_ATAS = 47.7, 55.6
P_BASELINE, P_ACAK = 0.237, 0.430

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


# ----------------------------------------------------------------------------- pembantu
def tgl(t):
    t = pd.Timestamp(t)
    return f"{t.day} {BULAN[t.month - 1]} {t.year}"


def koma(x, d=2):
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def ribu(n):
    return f"{int(n):,}".replace(",", ".")


def html(s):
    """Rapatkan HTML jadi satu baris supaya tidak terbaca sebagai blok kode oleh markdown."""
    st.markdown(" ".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def bagian(judul, cara=None):
    html(f'<div class="sub">{judul}</div>')
    if cara:
        html(f'<div class="cara"><b>Cara membaca.</b> {cara}</div>')


def tabel(df, kolom_kiri=()):
    kepala = "".join(f"<th{' class=kiri' if i in kolom_kiri else ''}>{c}</th>" for i, c in enumerate(df.columns))
    baris = ""
    for r in df.itertuples(index=False):
        sel = ""
        for i, v in enumerate(r):
            kelas = " class=kiri" if i in kolom_kiri else ""
            sel += f"<td{kelas}>{v}</td>"
        baris += f"<tr>{sel}</tr>"
    html(f'<table class="tbl"><thead><tr>{kepala}</tr></thead><tbody>{baris}</tbody></table>')


def gaya(fig, tinggi=340, legenda=False):
    fig.update_layout(
        height=tinggi,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Serif 4, Georgia, serif", size=13, color=TINTA),
        margin=dict(l=12, r=16, t=28, b=12),
        showlegend=legenda,
        hoverlabel=dict(bgcolor="white", font=dict(color=TINTA, size=13), bordercolor=GARIS),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor=GARIS, tickfont=dict(color=ABU), zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#E3E7EF", zeroline=False, linecolor="rgba(0,0,0,0)", tickfont=dict(color=ABU), automargin=True)
    return fig


def tampil(fig):
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


# ----------------------------------------------------------------------------- muat data
def cari_file(nama):
    """Cari CSV di folder app.py. Tetap ketemu walau namanya bertambah angka, misal 'metrik_evaluasi (1).csv'."""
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
    st.error(f"File {e.filename} tidak ditemukan. Taruh keempat file CSV hasil notebook di folder yang sama dengan app.py.")
    st.stop()

latih = data[data["Tanggal"] < TANGGAL_AWAL_UJI]
uji = data[data["Tanggal"] >= TANGGAL_AWAL_UJI]

acc_uji = float(metrik.loc["Uji", "Accuracy"])
label_baseline = latih["target"].mode()[0]
acc_baseline = float((uji["target"] == label_baseline).mean() * 100)
selisih = acc_uji - acc_baseline

cm = pd.crosstab(pred["target"], pred["prediksi"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
tn, fp, fn, tp = int(cm.loc[0, 0]), int(cm.loc[0, 1]), int(cm.loc[1, 0]), int(cm.loc[1, 1])


# ----------------------------------------------------------------------------- gambar utama (SVG)
def gambar_utama(acc, base, lo, hi):
    a0, a1 = 44, 58
    x0, x1 = 36, 884

    def x(v):
        return x0 + (v - a0) / (a1 - a0) * (x1 - x0)

    f = "font-family=\"Source Serif 4, Georgia, serif\""
    ticks = ""
    for v in range(a0, a1 + 1, 2):
        ticks += (f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="115" y2="121" stroke="{ABU}"/>'
                  f'<text x="{x(v):.1f}" y="139" text-anchor="middle" font-size="13" fill="{ABU}" {f}>{v}%</text>')
    return f"""
    <div class="hero"><svg viewBox="0 0 920 150" role="img"
      aria-label="Akurasi model {koma(acc)} persen berada di antara {koma(lo, 1)} dan {koma(hi, 1)} persen, mencakup tebakan acak 50 persen dan baseline {koma(base)} persen">
      <line x1="{x0}" x2="{x1}" y1="115" y2="115" stroke="{ABU}"/>
      {ticks}
      <rect x="{x(lo):.1f}" y="58" width="{x(hi) - x(lo):.1f}" height="24" rx="12" fill="{KOBALT}" fill-opacity="0.14"/>
      <line x1="{x(lo):.1f}" x2="{x(lo):.1f}" y1="56" y2="84" stroke="{KOBALT}" stroke-width="2"/>
      <line x1="{x(hi):.1f}" x2="{x(hi):.1f}" y1="56" y2="84" stroke="{KOBALT}" stroke-width="2"/>
      <text x="{x(lo):.1f}" y="48" text-anchor="middle" font-size="13" fill="{KOBALT}" {f}>{koma(lo, 1)}%</text>
      <text x="{x(hi):.1f}" y="48" text-anchor="middle" font-size="13" fill="{KOBALT}" {f}>{koma(hi, 1)}%</text>
      <line x1="{x(50):.1f}" x2="{x(50):.1f}" y1="34" y2="112" stroke="{TINTA}" stroke-width="1.5" stroke-dasharray="4 4"/>
      <text x="{x(50):.1f}" y="24" text-anchor="middle" font-size="14" font-weight="600" fill="{TINTA}" {f}>tebakan acak 50%</text>
      <circle cx="{x(base):.1f}" cy="70" r="6" fill="{KERTAS}" stroke="{ABU}" stroke-width="2.5"/>
      <text x="{x(base) + 4:.1f}" y="102" text-anchor="end" font-size="14" fill="{ABU}" {f}>baseline {koma(base)}%</text>
      <circle cx="{x(acc):.1f}" cy="70" r="10" fill="{KOBALT}" stroke="{KERTAS}" stroke-width="3"/>
      <text x="{x(acc):.1f}" y="102" text-anchor="middle" font-size="15" font-weight="700" fill="{KOBALT}" {f}>model {koma(acc)}%</text>
    </svg></div>
    """


# ----------------------------------------------------------------------------- kepala halaman
html("""
<div class="judul">Prediksi arah pergerakan harga harian Bitcoin</div>
<div class="pengantar">Final Project Data Mining, klasifikasi deret waktu. Evaluasi algoritma Decision Tree
menggunakan 7 indikator teknikal harian (return, RSI-14, MACD, dan deviasi Moving Average).</div>
""")

with st.sidebar:
    html('<div class="sb-judul">Spesifikasi eksperimen</div>')
    html(f"""
    <dl class="sb">
      <dt>Metodologi</dt><dd>CRISP-DM</dd>
      <dt>Tugas</dt><dd>Klasifikasi biner (arah harga besok)</dd>
      <dt>Pembagian data</dt><dd>Kronologis 80:20, tanpa pengacakan</dd>
      <dt>Batas data uji</dt><dd>{tgl(TANGGAL_AWAL_UJI)}</dd>
      <dt>Sumber data</dt><dd>Investing.com, diunduh 25 November 2026</dd>
    </dl>
    """)
    html('<div class="sb-sub">Rentang observasi</div>')
    html(f"""
    <dl class="sb">
      <dt>Keseluruhan</dt><dd>{tgl(data['Tanggal'].min())} sampai {tgl(data['Tanggal'].max())}</dd>
      <dt>Data latih</dt><dd>{tgl(latih['Tanggal'].min())} sampai {tgl(latih['Tanggal'].max())}</dd>
      <dt>Data uji</dt><dd>{tgl(uji['Tanggal'].min())} sampai {tgl(uji['Tanggal'].max())}</dd>
    </dl>
    """)
    html('<div class="sb-sub">Hyperparameter terpilih</div>')
    html("""
    <span class="kode">DecisionTreeClassifier(<br>&nbsp;&nbsp;criterion='entropy',<br>&nbsp;&nbsp;max_depth=6,<br>
    &nbsp;&nbsp;min_samples_leaf=10,<br>&nbsp;&nbsp;random_state=42<br>)</span>
    """)
    st.caption("Hasil GridSearchCV dengan TimeSeriesSplit (5 lipatan).")

tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan eksekutif", "Eksplorasi data (EDA)", "Evaluasi model", "Log prediksi uji"])

# ============================================================================= RINGKASAN
with tab1:
    def kpi(label, nilai, sub):
        return f'<div class="kpi"><div class="kpi-l">{label}</div><div class="kpi-v">{nilai}</div><div class="kpi-s">{sub}</div></div>'

    kelas_sel = "plus" if selisih >= 0 else "minus"
    html('<div style="height:1.2rem"></div>')
    html(f"""
    <div class="kpis">
      {kpi("Total sampel harian", ribu(len(data)), "Observasi siap pemodelan")}
      {kpi("Proporsi latih dan uji", f"{ribu(len(latih))} / {ribu(len(uji))}", "Tanpa pengacakan, tanpa kebocoran data")}
      {kpi("Akurasi data uji", f"{koma(acc_uji)}%", f"Selang kepercayaan 95%: {koma(IK_BAWAH, 1)}% sampai {koma(IK_ATAS, 1)}%")}
      {kpi("Akurasi baseline", f"{koma(acc_baseline)}%", f'Selisih model: <span class="{kelas_sel}">{"+" if selisih >= 0 else "−"}{koma(abs(selisih))} poin</span>')}
    </div>
    """)

    bagian("Akurasi pada data uji",
           "Titik biru adalah akurasi model. Pita biru muda adalah selang kepercayaan 95%: nilai sebenarnya bisa berada di "
           "mana pun di dalam pita itu. Pita tersebut memuat garis tebakan acak dan baseline.")
    html(gambar_utama(acc_uji, acc_baseline, IK_BAWAH, IK_ATAS))
    html(f"""
    <div class="vonis"><b>Temuan utama.</b> Model Decision Tree dilatih untuk menebak apakah harga penutupan Bitcoin besok
    <b>naik (1)</b> atau <b>turun/tetap (0)</b>. Pada data uji, model benar {koma(acc_uji)}% hari, {koma(selisih)} poin di atas
    baseline (selalu menebak kelas mayoritas data latih). Selisih itu belum bisa dibedakan dari kebetulan: uji binomial
    memberi p = {koma(P_BASELINE, 2)} terhadap baseline dan p = {koma(P_ACAK, 2)} terhadap tebakan acak. Hasil ini konsisten
    dengan sulitnya memprediksi arah harga harian Bitcoin hanya dari indikator teknikal historis.</div>
    """)

    kiri, kanan = st.columns([2.2, 1], gap="large")
    with kiri:
        bagian("Lintasan harga penutupan dan batas pemisahan data",
               "Bagian berwarna di kanan adalah periode uji. Model hanya belajar dari harga sebelum garis putus-putus.")
        fig = go.Figure(go.Scatter(x=data["Tanggal"], y=data["Close"], mode="lines",
                                   line=dict(color=TINTA, width=1.4), name="Harga penutupan",
                                   hovertemplate="%{x|%d %b %Y}<br>US$ %{y:,.0f}<extra></extra>"))
        fig.add_vrect(x0=pd.Timestamp(TANGGAL_AWAL_UJI), x1=data["Tanggal"].max(),
                      fillcolor=KOBALT, opacity=0.08, line_width=0, layer="below")
        fig.add_vline(x=pd.Timestamp(TANGGAL_AWAL_UJI), line_dash="dash", line_color=KOBALT)
        fig.add_annotation(x=pd.Timestamp(TANGGAL_AWAL_UJI), y=1, yref="paper", text="  periode uji (20%)",
                           showarrow=False, xanchor="left", yanchor="top", font=dict(color=KOBALT, size=13))
        fig.update_yaxes(title="US$")
        tampil(gaya(fig, 340))
    with kanan:
        bagian("Keseimbangan kelas target",
               "Hari naik dan hari turun hampir sama banyak, sehingga akurasi masih layak dipakai sebagai salah satu metrik.")
        nama_kelas = ["Naik", "Turun/tetap"]
        jumlah = [int((data["target"] == 1).sum()), int((data["target"] == 0).sum())]
        fig = go.Figure(go.Pie(labels=nama_kelas, values=jumlah, hole=0.62, sort=False,
                               marker=dict(colors=[KOBALT, AMBAR], line=dict(color=KERTAS, width=3)),
                               textinfo="percent", textfont=dict(size=14, color="white"),
                               hovertemplate="%{label}: %{value} hari<extra></extra>"))
        fig.add_annotation(text=f"<b>{ribu(len(data))}</b><br>hari", showarrow=False, font=dict(size=16, color=TINTA))
        gaya(fig, 340, legenda=True)
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5))
        tampil(fig)

# ============================================================================= DATA
with tab2:
    html("<div class='sub' style='margin-top:1.2rem'>1. Riwayat harga penutupan Bitcoin (USD)</div>")
    html('<div class="cara"><b>Cara membaca.</b> Pada skala biasa, lonjakan terbaru menenggelamkan pergerakan lama. '
         'Skala logaritmik menampilkan perubahan persentase yang sama dengan jarak yang sama.</div>')
    skala = st.radio("Skala sumbu Y", ["Linear", "Logaritmik"], horizontal=True)
    log = skala == "Logaritmik"
    fig = go.Figure(go.Scatter(x=data["Tanggal"], y=data["Close"], mode="lines",
                               line=dict(color=TINTA, width=1.4),
                               hovertemplate="%{x|%d %b %Y}<br>US$ %{y:,.0f}<extra></extra>"))
    fig.add_vline(x=pd.Timestamp(TANGGAL_AWAL_UJI), line_dash="dash", line_color=KOBALT)
    fig.add_annotation(x=pd.Timestamp(TANGGAL_AWAL_UJI), y=1, yref="paper", text="  awal data uji",
                       showarrow=False, xanchor="left", yanchor="top", font=dict(color=KOBALT, size=13))
    if log:
        fig.update_yaxes(type="log")
    fig.update_yaxes(title="US$")
    tampil(gaya(fig, 340))

    k1, k2 = st.columns(2, gap="large")
    with k1:
        bagian("2. Proporsi hari naik per tahun",
               "Garis putus-putus adalah 50%. Biru berarti lebih banyak hari naik, kuning berarti lebih banyak hari turun. "
               "Proporsinya bergeser dari tahun ke tahun, jadi pola lama belum tentu berlaku lagi.")
        pt = (data.groupby(data["Tanggal"].dt.year)["target"].mean() * 100).reset_index()
        pt.columns = ["Tahun", "Persen"]
        fig = go.Figure(go.Bar(x=pt["Tahun"].astype(str), y=pt["Persen"],
                               marker_color=[KOBALT if v >= 50 else AMBAR for v in pt["Persen"]],
                               text=[koma(v, 1) for v in pt["Persen"]], textposition="outside",
                               hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
        fig.add_hline(y=50, line_dash="dash", line_color=TINTA)
        fig.update_yaxes(range=[0, 70], ticksuffix="%")
        tampil(gaya(fig, 330))
    with k2:
        ac = data["return_1d"].autocorr(lag=1)
        bagian("3. Sebaran return harian (%)",
               f"Sebagian besar hari bergerak kecil, tetapi ada hari ekstrem (terburuk {koma(data['return_1d'].min(), 1)}%, "
               f"terbaik +{koma(data['return_1d'].max(), 1)}%). Sumbu dipotong di ±15% agar bentuk utamanya terlihat. "
               f"Korelasi return hari ini dengan kemarin hanya {koma(ac, 3)}, jadi arah kemarin hampir tidak memberi petunjuk.")
        fig = go.Figure(go.Histogram(x=data["return_1d"], nbinsx=80, marker_color=ABU,
                                     hovertemplate="return %{x}%<br>%{y} hari<extra></extra>"))
        fig.add_vline(x=0, line_dash="dot", line_color=KOBALT)
        fig.update_xaxes(title="return harian (%)", range=[-15, 15])
        fig.update_yaxes(title="jumlah hari")
        tampil(gaya(fig, 330))

    k3, k4 = st.columns(2, gap="large")
    with k3:
        bagian("4. Sebaran fitur berdasarkan label",
               "Bila kotak biru dan kuning hampir menumpuk, fitur itu sulit membedakan hari naik dari hari turun. Nilai ekstrem (0,5% terbawah dan teratas) tidak ditampilkan.")
        pilih = st.selectbox("Pilih fitur", FITUR, label_visibility="collapsed")
        fig = go.Figure()
        for nilai, nama, warna in [(1, "Naik", KOBALT), (0, "Turun atau tetap", AMBAR)]:
            fig.add_trace(go.Box(y=data.loc[data["target"] == nilai, pilih], name=nama,
                                 marker_color=warna, line=dict(color=warna), boxpoints=False))
        lo_, hi_ = data[pilih].quantile([0.005, 0.995])
        fig.update_yaxes(title=pilih, range=[lo_, hi_])
        tampil(gaya(fig, 330))
    with k4:
        bagian("5. Matriks korelasi fitur (data latih)",
               "Biru berarti bergerak searah, kuning berlawanan. Fitur MACD saling berkorelasi tinggi, sehingga "
               "tingkat kepentingannya terbagi di antara mereka.")
        kor = latih[FITUR].corr().round(2)
        fig = go.Figure(go.Heatmap(z=kor.values, x=FITUR, y=FITUR, zmin=-1, zmax=1,
                                   colorscale=[[0, AMBAR], [0.5, "#F7F8FB"], [1, KOBALT]],
                                   text=kor.values, texttemplate="%{text:.2f}", textfont=dict(size=11),
                                   showscale=False, xgap=2, ygap=2))
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        fig.update_xaxes(tickangle=-40)
        tampil(gaya(fig, 360))

    with st.expander("Lihat tabel statistik deskriptif fitur"):
        d = data[["Close"] + FITUR].describe().T.reset_index()
        d.columns = ["Variabel", "Jumlah", "Rata-rata", "Simpangan baku", "Min", "Q1", "Median", "Q3", "Maks"]
        d["Jumlah"] = d["Jumlah"].map(lambda v: ribu(v))
        for c in d.columns[2:]:
            d[c] = d[c].map(lambda v: koma(v, 2))
        tabel(d)

# ============================================================================= MODEL
with tab3:
    html("<div class='sub' style='margin-top:1.2rem'>1. Perbandingan metrik evaluasi (data latih dan data uji)</div>")
    html('<div class="cara"><b>Cara membaca.</b> Kelas yang dicari adalah hari naik. Selisih akurasi latih dan uji '
         'menunjukkan overfitting ringan: model sedikit menghafal data latih.</div>')
    kt, kb = st.columns([1, 1.4], gap="large")
    with kt:
        tm = metrik.map(lambda v: koma(v) + "%").reset_index().rename(columns={"index": "Himpunan"})
        tabel(tm)
        html('<div class="cara" style="margin-top:0.8rem">Model cenderung konservatif dalam menebak kenaikan, sehingga '
             'recall kelas naik jauh lebih rendah daripada precision-nya.</div>')
    with kb:
        fig = go.Figure()
        for nama, warna in [("Latih", ABU), ("Uji", KOBALT)]:
            vals = [float(metrik.loc[nama, k]) for k in metrik.columns]
            fig.add_trace(go.Bar(x=list(metrik.columns), y=vals, name="Data " + nama.lower(), marker_color=warna,
                                 text=[koma(v, 1) for v in vals], textposition="outside"))
        fig.update_layout(barmode="group", bargap=0.35)
        fig.update_yaxes(range=[0, 80], ticksuffix="%")
        tampil(gaya(fig, 300, legenda=True))

    c1, c2 = st.columns(2, gap="large")
    with c1:
        bagian("2. Confusion matrix (data uji)",
               f"Diagonal adalah tebakan benar. Dari {tp + fn} hari yang benar-benar naik, model menangkap {tp} "
               f"(recall {koma(tp / (tp + fn) * 100)}%). Dari {tn + fp} hari turun, model menangkap {tn} "
               f"(recall {koma(tn / (tn + fp) * 100)}%).")
        fig = go.Figure(go.Heatmap(z=cm.values, x=["Ditebak turun (0)", "Ditebak naik (1)"],
                                   y=["Sebenarnya turun (0)", "Sebenarnya naik (1)"],
                                   colorscale=[[0, PUCAT], [1, KOBALT]], showscale=False, xgap=4, ygap=4,
                                   hovertemplate="%{y}, %{x}: %{z} hari<extra></extra>"))
        puncak = cm.values.max()
        for i, nama_y in enumerate(["Sebenarnya turun (0)", "Sebenarnya naik (1)"]):
            for j, nama_x in enumerate(["Ditebak turun (0)", "Ditebak naik (1)"]):
                v = int(cm.values[i][j])
                fig.add_annotation(x=nama_x, y=nama_y, text=f"<b>{v}</b>", showarrow=False,
                                   font=dict(size=26, color="white" if v > puncak * 0.55 else TINTA))
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        fig.update_xaxes(side="top")
        tampil(gaya(fig, 330))
    with c2:
        bagian("3. Perbandingan terhadap baseline mayoritas",
               "Baseline selalu menebak kelas mayoritas data latih. Garis putus-putus adalah 50% (tebakan acak). "
               "Model unggul tipis, tetapi tidak signifikan secara statistik.")
        fig = go.Figure(go.Bar(x=["Baseline (kelas mayoritas)", "Decision Tree (max_depth=6)"],
                               y=[acc_baseline, acc_uji], marker_color=[ABU, KOBALT], width=0.5,
                               text=[koma(acc_baseline) + "%", koma(acc_uji) + "%"], textposition="inside",
                               insidetextanchor="end", textfont=dict(color="white", size=16)))
        fig.add_hline(y=50, line_dash="dash", line_color=TINTA)
        fig.update_yaxes(range=[40, 60], ticksuffix="%")
        tampil(gaya(fig, 330))

    bagian("4. Kontribusi fitur (impurity dan permutation)",
           "Panel kiri menunjukkan fitur yang paling sering dipakai pohon saat belajar. Panel kanan menunjukkan seberapa "
           "turun akurasi pada data uji bila nilai fitur itu diacak. Garis tipis adalah simpangan baku. Karena simpangan "
           "baku sebanding dengan nilainya, urutan di panel kanan tidak stabil.")
    fs = fi.sort_values("Impurity importance", ascending=True)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=("Dipakai pohon (%, data latih)", "Penurunan akurasi bila diacak (poin, data uji)"))
    fig.add_trace(go.Bar(y=fs.index, x=fs["Impurity importance"] * 100, orientation="h", marker_color=KOBALT,
                         text=[koma(v * 100, 1) for v in fs["Impurity importance"]], textposition="outside",
                         cliponaxis=False), 1, 1)
    fig.add_trace(go.Bar(y=fs.index, x=fs["Permutation (poin akurasi)"], orientation="h", marker_color=AMBAR,
                         error_x=dict(type="data", array=fs["Std"], color=ABU, thickness=1.3)), 1, 2)
    fig.update_xaxes(showgrid=True, gridcolor="#E3E7EF")
    fig.update_xaxes(range=[0, 40], row=1, col=1)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    fig.update_annotations(font=dict(size=13, color=ABU))
    tampil(gaya(fig, 370))

    bagian("5. Stabilitas akurasi per kuartal uji",
           "Data uji dibagi empat blok berurutan. Model tidak selalu mengalahkan baseline, dan tiap blok hanya sekitar "
           "160 hari, sehingga selisih per blok tidak bisa dibaca sebagai keunggulan.")
    urut = pred.sort_values("Tanggal").reset_index(drop=True)
    baris = []
    for i, idx in enumerate(np.array_split(np.arange(len(urut)), 4), 1):
        b = urut.iloc[idx]
        am = (b["target"] == b["prediksi"]).mean() * 100
        ab = (b["target"] == label_baseline).mean() * 100
        d_ = am - ab
        kelas = "plus" if d_ >= 0 else "minus"
        baris.append({"Blok": f"Q{i}", "Rentang tanggal": f"{tgl(b['Tanggal'].min())} sampai {tgl(b['Tanggal'].max())}",
                      "Sampel": len(b), "Model (%)": koma(am), "Baseline (%)": koma(ab),
                      "Selisih (poin)": f'<span class="{kelas}">{"+" if d_ >= 0 else "−"}{koma(abs(d_))}</span>'})
    tabel(pd.DataFrame(baris), kolom_kiri=(1,))

    with st.expander("Detail angka feature importance"):
        df_fi = fi.reset_index().rename(columns={"index": "Fitur"})
        df_fi.columns = ["Fitur", "Impurity importance", "Permutation (poin akurasi)", "Simpangan baku"]
        for c in df_fi.columns[1:]:
            df_fi[c] = df_fi[c].map(lambda v: koma(v, 4))
        tabel(df_fi)

    html(f"""
    <div class="catatan"><b>Catatan limitasi praktis.</b> Model cenderung memprediksi turun (hanya sekitar
    {koma((tp + fp) / len(pred) * 100, 0)}% prediksi bernilai naik), sehingga melewatkan sekitar
    {koma(fn / (tp + fn) * 100, 0)}% kenaikan aktual. Dengan karakteristik ini, model belum layak dipakai mandiri
    sebagai sinyal beli atau jual.</div>
    """)

# ============================================================================= PREDIKSI
with tab4:
    html("<div class='sub' style='margin-top:1.2rem'>Log hasil prediksi pada data uji</div>")
    html('<div class="cara"><b>Cara membaca.</b> Kolom <i>target</i> adalah arah sebenarnya dan <i>prediksi</i> adalah tebakan '
         'model (1 = naik, 0 = turun atau tetap). Kolom <i>Hasil</i> menandai apakah tebakannya tepat.</div>')

    tabel_pred = pred.copy()
    tabel_pred["Hasil"] = np.where(tabel_pred["target"] == tabel_pred["prediksi"], "Tepat", "Meleset")
    n_tepat = int((tabel_pred["Hasil"] == "Tepat").sum())

    kiri, kanan = st.columns([2, 1], gap="large")
    with kiri:
        pilihan = st.multiselect("Filter status prediksi", ["Tepat", "Meleset"], default=["Tepat", "Meleset"])
    with kanan:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        st.download_button("Unduh data prediksi (CSV)", pred.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_prediksi_uji.csv", mime="text/csv")

    lihat = tabel_pred[tabel_pred["Hasil"].isin(pilihan)].copy()
    lihat["Tanggal"] = lihat["Tanggal"].dt.strftime("%Y-%m-%d")
    for kol_angka in lihat.select_dtypes("float").columns:
        lihat[kol_angka] = lihat[kol_angka].round(3)

    def warna_hasil(v):
        return f"color: {KOBALT}; font-weight: 600" if v == "Tepat" else "color: #B7770A; font-weight: 600"

    st.dataframe(lihat.style.map(warna_hasil, subset=["Hasil"]), hide_index=True, height=440)
    st.caption(f"Menampilkan {ribu(len(lihat))} dari {ribu(len(tabel_pred))} observasi data uji. "
               f"Tepat: {ribu(n_tepat)} ({koma(n_tepat / len(tabel_pred) * 100)}%).")

html("""
<div class="sumber">Data: Investing.com, riwayat harian Bitcoin. Model dilatih dan dievaluasi di notebook Google Colab;
dashboard ini membaca hasilnya dari empat berkas CSV tanpa melatih ulang, sehingga angkanya sama dengan laporan.</div>
""")
