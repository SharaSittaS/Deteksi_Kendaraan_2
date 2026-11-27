"""Vehicle Detection — Streamlit app untuk model YOLOv8 (best.pt)."""
import io
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

# ---------------------------------------------------------------- config
st.set_page_config(page_title="Vehicle Detector", page_icon="🚗", layout="wide")

BG, CARD, LINE = "#0B1220", "#131C2F", "#243049"
TEXT, MUTED, ACCENT = "#E8EDF5", "#8A97AD", "#F59E0B"
PALETTE = ["#F59E0B", "#38BDF8", "#34D399", "#F472B6", "#A78BFA", "#FB7185", "#2DD4BF", "#FACC15"]
APP_DIR = Path(__file__).resolve().parent

MODEL_CANDIDATES = [
    APP_DIR / "best.pt",
    APP_DIR / "models" / "best.pt"
]

st.markdown(
    f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1280px; }}
#MainMenu, footer, header {{ visibility: visible; }}
.hero {{ background:{ACCENT}; color:#0B1220; border-radius:16px; padding:28px 32px; margin-bottom:20px; }}
.hero h1 {{ margin:0; font-size:2rem; font-weight:800; color:#0B1220; }}
.hero p {{ margin:6px 0 0; font-weight:500; color:#1c2333; }}
.card {{ background:{CARD}; border:1px solid {LINE}; border-radius:14px; padding:18px 20px; }}
.metric .label {{ color:{MUTED}; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; }}
.metric .value {{ font-size:2rem; font-weight:800; color:{TEXT}; line-height:1.2; }}
.metric .sub {{ color:{MUTED}; font-size:.8rem; }}
.section {{ font-weight:700; font-size:1.05rem; margin:22px 0 10px; color:{TEXT}; }}
.pill {{ display:inline-block; padding:2px 10px; border-radius:999px; color:#0B1220; font-weight:700; font-size:.78rem; }}
.bar-row {{ margin:10px 0; }}
.bar-top {{ display:flex; justify-content:space-between; font-size:.9rem; margin-bottom:5px; }}
.bar-bg {{ background:{LINE}; border-radius:6px; height:10px; }}
.bar-fg {{ height:10px; border-radius:6px; }}
.imgtitle {{ color:{MUTED}; font-size:.8rem; text-transform:uppercase; letter-spacing:.08em; margin-bottom:6px; }}
[data-testid="stSidebar"] {{ background:{CARD}; border-right:1px solid {LINE}; }}
[data-testid="stFileUploaderDropzone"] {{ background:{CARD}; border:2px dashed {LINE}; border-radius:14px; }}
.stButton>button, .stDownloadButton>button {{ background:{ACCENT}; color:#0B1220; border:0; font-weight:700; border-radius:10px; }}
.stButton>button:hover, .stDownloadButton>button:hover {{ background:#FBBF24; color:#0B1220; }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Memuat model...")
def load_model(path: str) -> YOLO:
    return YOLO(path)


def find_model_path() -> str | None:
    for p in MODEL_CANDIDATES:
        if p.exists():
            return str(p)
    return None


def class_color(idx: int) -> str:
    return PALETTE[idx % len(PALETTE)]


def get_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_boxes(img: Image.Image, dets: list[dict]) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out)
    w, h = out.size
    thick = max(2, round(min(w, h) / 300))
    font = get_font(max(12, round(min(w, h) / 40)))
    for det in dets:
        x1, y1, x2, y2 = det["box"]
        color = class_color(det["cls_id"])
        d.rectangle([x1, y1, x2, y2], outline=color, width=thick)
        label = f'{det["label"]} {det["conf"]:.0%}'
        tb = d.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 4
        ly = max(0, y1 - th - 2 * pad)
        d.rectangle([x1, ly, x1 + tw + 2 * pad, ly + th + 2 * pad], fill=color)
        d.text((x1 + pad, ly + pad - tb[1]), label, fill="#0B1220", font=font)
    return out


def metric(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="card metric"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>'
    )


# ---------------------------------------------------------------- header
st.markdown(
    """
<div class="hero">
  <h1>🚗 Vehicle Detector</h1>
  <p>Unggah gambar lalu model YOLOv8 akan mendeteksi dan menghitung kendaraan secara otomatis.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan")
    model_path = find_model_path()
    if model_path is None:
        up_model = st.file_uploader("Model tidak ditemukan — unggah best.pt", type=["pt"])
        if up_model is not None:
            tmp = Path(tempfile.gettempdir()) / "uploaded_best.pt"
            tmp.write_bytes(up_model.getvalue())
            model_path = str(tmp)

    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU (NMS)", 0.1, 0.9, 0.45, 0.05)
    imgsz = st.select_slider("Ukuran inferensi", options=[320, 416, 512, 640, 736, 832, 960, 1024], value=832)

if model_path is None:
    st.info("Letakkan **best.pt** di folder yang sama dengan `app.py`, atau unggah lewat sidebar.")
    st.stop()

model = load_model(model_path)
names: dict[int, str] = model.names

with st.sidebar:
    selected = st.multiselect("Kelas yang ditampilkan", list(names.values()), default=list(names.values()))
    st.markdown("---")
    st.markdown("**Legenda warna**")
    st.markdown(
        " ".join(f'<span class="pill" style="background:{class_color(i)}">{n}</span>' for i, n in names.items()),
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- upload
file = st.file_uploader("Unggah gambar (JPG / PNG / WEBP)", type=["jpg", "jpeg", "png", "webp"])

if file is None:
    st.markdown(
        f'<div class="card" style="text-align:center;color:{MUTED}">Belum ada gambar. '
        f"Unggah foto jalan raya untuk memulai.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")

with st.spinner("Mendeteksi kendaraan..."):
    t0 = time.perf_counter()
    res = model.predict(np.array(img), conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    elapsed = (time.perf_counter() - t0) * 1000

dets = []
for (x1, y1, x2, y2), c, k in zip(
    res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)
):
    if names[k] in selected:
        dets.append({"cls_id": int(k), "label": names[k], "conf": float(c), "box": (x1, y1, x2, y2)})

result_img = draw_boxes(img, dets)

# ---------------------------------------------------------------- images
c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown('<div class="imgtitle">Gambar asli</div>', unsafe_allow_html=True)
    st.image(img, use_container_width=True)
with c2:
    st.markdown('<div class="imgtitle">Hasil deteksi</div>', unsafe_allow_html=True)
    st.image(result_img, use_container_width=True)

# ---------------------------------------------------------------- metrics
avg_conf = np.mean([d["conf"] for d in dets]) if dets else 0.0
counts = pd.Series([d["label"] for d in dets]).value_counts() if dets else pd.Series(dtype=int)
top = counts.index[0] if len(counts) else "-"

st.markdown('<div class="section">Ringkasan</div>', unsafe_allow_html=True)
m1, m2, m3, m4 = st.columns(4)
m1.markdown(metric("Total kendaraan", str(len(dets)), f"{len(counts)} jenis terdeteksi"), unsafe_allow_html=True)
m2.markdown(metric("Rata-rata confidence", f"{avg_conf:.0%}" if dets else "-", f"threshold {conf:.2f}"), unsafe_allow_html=True)
m3.markdown(metric("Dominan", str(top).title(), f"{int(counts.iloc[0])} unit" if len(counts) else ""), unsafe_allow_html=True)
m4.markdown(metric("Waktu inferensi", f"{elapsed:.0f} ms", f"{img.width}×{img.height}px · imgsz {imgsz}"), unsafe_allow_html=True)

# ---------------------------------------------------------------- breakdown
left, right = st.columns([1, 1.4], gap="large")
with left:
    st.markdown('<div class="section">Jumlah per kelas</div>', unsafe_allow_html=True)
    if dets:
        mx = counts.max()
        html = '<div class="card">'
        for label, n in counts.items():
            cid = next(i for i, nm in names.items() if nm == label)
            html += (
                f'<div class="bar-row"><div class="bar-top"><span>{label}</span><b>{n}</b></div>'
                f'<div class="bar-bg"><div class="bar-fg" style="width:{n / mx * 100:.0f}%;background:{class_color(cid)}"></div></div></div>'
            )
        st.markdown(html + "</div>", unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="card" style="color:{MUTED}">Tidak ada kendaraan terdeteksi. Coba turunkan confidence.</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="section">Detail deteksi</div>', unsafe_allow_html=True)
    if dets:
        df = pd.DataFrame(
            [
                {
                    "No": i + 1,
                    "Kelas": d["label"],
                    "Confidence": round(d["conf"], 3),
                    "x1": int(d["box"][0]), "y1": int(d["box"][1]),
                    "x2": int(d["box"][2]), "y2": int(d["box"][3]),
                }
                for i, d in enumerate(sorted(dets, key=lambda d: -d["conf"]))
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True, height=280)
    else:
        st.markdown(f'<div class="card" style="color:{MUTED}">-</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- download
buf = io.BytesIO()
result_img.save(buf, format="PNG")
st.download_button("⬇️ Unduh hasil deteksi", buf.getvalue(), file_name="hasil_deteksi.png", mime="image/png")
