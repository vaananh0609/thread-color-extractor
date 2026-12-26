from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

from extractor import VERSIONS, process_image, process_single, read_code, to_tch

try:
    from streamlit_image_coordinates import streamlit_image_coordinates

    HAS_CLICK = True
except ImportError:
    HAS_CLICK = False


def widget_key(*parts) -> str:
    raw = "-".join(str(p) for p in parts)
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw)


st.set_page_config(
    page_title="Thread Color Extractor",
    page_icon="🧵",
    layout="wide",
)

st.markdown(
    """
    <style>
      .swatch {
        height: 42px;
        border-radius: 8px;
        border: 1px solid #333;
        box-shadow: inset 0 0 0 1px rgba(255,255,255,.25);
      }
      div[data-testid="stDialog"] code { font-size: 1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def open_photo(file) -> Image.Image:
    """Mở ảnh đúng chiều (ảnh điện thoại lưu chiều xoay trong EXIF)."""
    return ImageOps.exif_transpose(Image.open(file)).convert("RGB")


@st.cache_data(show_spinner="Đang đọc mã trên ảnh...", max_entries=200)
def code_from_photo(data: bytes) -> int | None:
    return read_code(open_photo(io.BytesIO(data)))


def guess_code(f, i: int) -> tuple[int, str]:
    """Đoán mã: từ tên file (2170.jpg, Y2170.jpg), rồi chữ in trên ảnh, rồi đếm từ 2168."""
    m = re.fullmatch(r"[Yy]?(\d{3,5})", f.name.rsplit(".", 1)[0].strip())
    if m:
        return int(m.group(1)), "Mã lấy từ tên file"
    code = code_from_photo(f.getvalue())
    if code is not None:
        return code, "Mã đọc từ ảnh, bạn kiểm tra lại"
    return 2168 + i, "⚠️ Không đọc được mã trên ảnh, bạn nhập tay"


def _font(size: int):
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_overlay(result, sel_idx=None) -> Image.Image:
    img = Image.fromarray(result.overlay)
    if result.label_coef is None:
        return img
    draw = ImageDraw.Draw(img)
    w, h = img.size
    coef = result.label_coef
    pts = [(x, int(np.polyval(coef, x))) for x in range(0, w, 2)]
    draw.line(pts, fill=(220, 30, 30), width=2)
    font = _font(16)
    for i, b in enumerate(result.bundles):
        draw.line([(b.x, 0), (b.x, h)], fill=(50, 220, 80), width=1)
        label = b.code[-3:]
        tw = draw.textlength(label, font=font)
        x0 = b.x - tw / 2 - 3
        fill = (255, 140, 0) if i == sel_idx else (255, 230, 80)
        draw.rectangle([x0, 4, x0 + tw + 6, 22], fill=fill)
        draw.text((x0 + 3, 5), label, fill=(0, 0, 0), font=font)
    if sel_idx is not None:
        b = result.bundles[sel_idx]
        y_top = int(np.polyval(coef, b.x))
        draw.rectangle(
            [b.x - result.pitch / 2, y_top, b.x + result.pitch / 2, h - 2],
            outline=(255, 140, 0),
            width=3,
        )
    return img


def refresh_single(job, filename, use_wb, width_pct, height_pct) -> None:
    """Tính lại ảnh một màu khi cấu hình hoặc vị trí khung thay đổi."""
    params = (use_wb, width_pct, height_pct, job["center"])
    if job.get("params") == params:
        return
    job["result"] = process_single(job["arr"], job["code"], *params)
    job["result"].filename = filename
    job["params"] = params


def results_to_csv(all_results: list) -> bytes:
    rows = []
    for res in all_results:
        for b in res.bundles:
            row = {"Ảnh": res.filename, "Mã chỉ": b.code}
            for key, _, _ in VERSIONS:
                row[f"{key}_HEX"] = b.hex[key]
                row[f"{key}_R"], row[f"{key}_G"], row[f"{key}_B"] = b.rgb[key]
                row[f"{key}_TCH"] = to_tch(b.code, b.rgb[key])
            rows.append(row)
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False, encoding="utf-8-sig")
    return buf.getvalue().encode("utf-8-sig")


def find_bundle(jobs, selected):
    if not selected:
        return None, None
    for job in jobs:
        if not job["ok"]:
            continue
        res = job["result"]
        if res.filename == selected["file"]:
            idx = selected["idx"]
            if 0 <= idx < len(res.bundles):
                return res, res.bundles[idx]
    return None, None


def render_bundle_grid(res, cols_n: int = 14, thumb_w: int = 56) -> None:
    grid = st.columns(cols_n)
    for idx, bundle in enumerate(res.bundles):
        with grid[idx % cols_n]:
            if bundle.disp_roi.size > 0:
                st.image(bundle.disp_roi, width=thumb_w)
            selected = st.session_state.selected
            is_on = bool(
                selected
                and selected["file"] == res.filename
                and selected["idx"] == idx
            )
            if st.button(
                bundle.code[-3:] if not is_on else f"●{bundle.code[-3:]}",
                key=widget_key("pick", res.filename, idx, bundle.code),
                use_container_width=True,
                type="primary" if is_on else "secondary",
                help=bundle.code,
            ):
                st.session_state.selected = {"file": res.filename, "idx": idx}
                st.session_state.picks = {}
                st.rerun()


def render_detail(res, bundle, closable: bool = True) -> None:
    head, close = st.columns([3, 1])
    head.markdown(f"### Mã bó chỉ: `{bundle.code}`")
    if closable and close.button("Đóng", key=widget_key("close", res.filename), use_container_width=True):
        st.session_state.selected = None
        st.session_state.picks = {}
        st.rerun()

    if bundle.disp_roi.size > 0:
        roi_h, roi_w = bundle.disp_roi.shape[:2]
        st.image(bundle.disp_roi, width=max(30, min(130, int(200 * roi_w / roi_h))))

    st.caption("Bấm một ô màu để xem mã")
    pick_id = (res.filename, bundle.code)
    cols = st.columns(3)
    css = []
    for col, (key, _, _) in zip(cols, VERSIONS):
        hex_code = bundle.hex[key]
        rgb = bundle.rgb[key]
        btn_key = widget_key("color", res.filename, bundle.code, key)
        picked = st.session_state.picks.get(pick_id) == key
        border = "#111" if picked else "#333"
        thick = "3px" if picked else "1px"
        css.append(
            f""".st-key-{btn_key} button {{
                background:{hex_code} !important;
                color: transparent !important;
                border:{thick} solid {border} !important;
                height:56px;
            }}"""
        )
        with col:
            if st.button("\u00a0", key=btn_key, use_container_width=True, help=hex_code):
                st.session_state.picks[pick_id] = key
                st.rerun()
            st.caption(key)
    st.markdown(f"<style>{''.join(css)}</style>", unsafe_allow_html=True)

    picked_key = st.session_state.picks.get(pick_id)
    if picked_key:
        rgb = bundle.rgb[picked_key]
        hex_code = bundle.hex[picked_key]
        st.markdown("---")
        st.markdown(
            f'<div class="swatch" style="background:{hex_code};height:56px;"></div>',
            unsafe_allow_html=True,
        )
        st.caption("HEX")
        st.code(hex_code, language=None)
        st.caption("Dòng TCH (Gingko)")
        st.code(to_tch(bundle.code, rgb), language=None)
        st.caption("RGB")
        st.code(f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})", language=None)
        st.code(f"{rgb[0]}, {rgb[1]}, {rgb[2]}", language=None)
    else:
        st.info("Chọn một trong 3 ô màu bên trên.")


def click_image(img, key):
    """Ảnh bấm được, tự co vừa chiều rộng cột."""
    try:
        return streamlit_image_coordinates(img, key=key, use_column_width="always")
    except TypeError:  # bản thư viện cũ không có use_column_width
        return streamlit_image_coordinates(img, key=key, width=1000)


st.title("🧵 Thread Color Extractor")
st.caption(
    "Tải ảnh chụp từng màu chỉ (hoặc cả hàng chỉ) và nhập mã cho từng ảnh. "
    "Bấm ô màu để lấy HEX / dòng TCH / RGB."
)

with st.sidebar:
    st.header("Cấu hình")
    mode = st.radio(
        "Chế độ", ["Mỗi ảnh một màu", "Một hàng nhiều bó", "App cũ (quét uốn theo bó chỉ)"]
    )
    single = mode == "Mỗi ảnh một màu"
    old_scan = mode.startswith("App cũ")
    row_width_pct = 80
    if not single:
        n_bundles = st.number_input(
            "Số bó mỗi hàng", min_value=1, max_value=80, value=28, step=1
        )
    use_wb = st.checkbox("Cân bằng trắng (WB)", value=True)
    if single:
        width_pct = st.slider("Chiều ngang khung quét (%)", 20, 300, 100, 10)
        height_pct = st.slider("Chiều dọc khung quét (%)", 20, 300, 100, 10)
        show_grid = False
    else:
        if not old_scan:
            row_width_pct = st.slider(
                "Chiều ngang khung quét (% khoảng cách hai bó)", 40, 100, 80, 5
            )
        show_grid = st.checkbox("Hiện lưới bó chỉ nhỏ", value=not HAS_CLICK)

uploaded = st.file_uploader(
    "Tải ảnh (có thể chọn nhiều file)",
    type=["png", "jpg", "jpeg", "webp", "bmp"],
    accept_multiple_files=True,
)

if "jobs" not in st.session_state:
    st.session_state.jobs = []
if "selected" not in st.session_state:
    st.session_state.selected = None
if "picks" not in st.session_state:
    st.session_state.picks = {}
if "run_id" not in st.session_state:
    st.session_state.run_id = 0
if "last_click" not in st.session_state:
    st.session_state.last_click = {}

if uploaded:
    code_label = "Mã chỉ" if single else "Mã đầu hàng"
    st.subheader(f"{code_label} theo từng ảnh")
    h1, h2 = st.columns([3, 1])
    h1.caption("Tên file")
    h2.caption(code_label)
    configs = []
    for i, f in enumerate(uploaded):
        c1, c2 = st.columns([3, 1])
        code_value, code_note = guess_code(f, i) if single else (2168, "")
        with c1:
            st.write(f"**{f.name}**")
            if code_note:
                st.caption(code_note)
        with c2:
            start = st.number_input(
                f"{code_label} — {f.name}",
                min_value=0,
                max_value=99999,
                value=code_value,
                step=1,
                key=widget_key("code" if single else "start", f.name, i),
                label_visibility="collapsed",
            )
        configs.append((f, int(start)))

        processed_names = {
            j["result"].filename for j in st.session_state.jobs if j["ok"]
        }
        if f.name not in processed_names:
            _, mid_prev, _ = st.columns([1, 10, 1])
            with mid_prev:
                st.image(open_photo(io.BytesIO(f.getvalue())), use_container_width=True)

    run = st.button("Xử lý ảnh", type="primary")
    if run:
        jobs = []
        progress = st.progress(0.0, text="Đang xử lý...")
        for i, (f, start) in enumerate(configs):
            progress.progress(i / max(len(configs), 1), text=f"Đang xử lý {f.name}...")
            try:
                img = open_photo(f)
                job = {"ok": True, "error": None, "single": single}
                if single:
                    img.thumbnail((1600, 1600), Image.LANCZOS)
                    job.update(arr=np.array(img), code=start, center=None)
                    refresh_single(job, f.name, use_wb, width_pct, height_pct)
                else:
                    job["result"] = process_image(
                        np.array(img),
                        start_code=start,
                        n_bundles=int(n_bundles),
                        use_wb=use_wb,
                        width_ratio=row_width_pct / 100,
                        old_scan=old_scan,
                    )
                    job["result"].filename = f.name
                jobs.append(job)
            except Exception as exc:
                jobs.append({"ok": False, "result": None, "error": f"{f.name}: {exc}"})
        progress.progress(1.0, text="Xong")
        st.session_state.jobs = jobs
        st.session_state.run_id += 1
        st.session_state.last_click = {}
        st.session_state.selected = None
        st.session_state.picks = {}
        st.rerun()

jobs = st.session_state.jobs
if jobs:
    ok_jobs = [j for j in jobs if j["ok"]]
    err_jobs = [j for j in jobs if not j["ok"]]
    for e in err_jobs:
        st.error(e["error"])

    if single:
        for j in ok_jobs:
            if j["single"]:
                refresh_single(j, j["result"].filename, use_wb, width_pct, height_pct)

    if ok_jobs:
        csv_bytes = results_to_csv([j["result"] for j in ok_jobs])
        st.download_button(
            "Tải CSV kết quả",
            data=csv_bytes,
            file_name="ket_qua_ma_chi.csv",
            mime="text/csv",
        )

    def render_single(job, n) -> None:
        res = job["result"]
        st.markdown("---")
        st.subheader(res.filename)
        if not res.auto_found:
            st.warning("Màu chỉ và nền khó phân biệt. Xem lại khung xanh, "
                       "nếu khung chưa nằm trên chỉ thì bấm vào thân chỉ.")
        img = draw_overlay(res)
        # Ảnh dọc thì thu hẹp lại để kết quả bên dưới không bị đẩy quá xa.
        share = min(1.0, 0.5 * img.width / img.height)
        image_area = st.container() if share > 0.95 else st.columns([share, 1 - share])[0]
        with image_area:
            if HAS_CLICK:
                st.caption("👆 Khung xanh là vùng quét. Khung sai thì bấm vào thân chỉ trên ảnh.")
                val = click_image(
                    img, widget_key("single", n, res.filename, st.session_state.run_id)
                )
                if val and val != st.session_state.last_click.get(res.filename):
                    st.session_state.last_click[res.filename] = val
                    job["center"] = (val["x"] / val["width"], val["y"] / val["height"])
                    st.rerun()
                if job["center"] and st.button(
                    "Đặt lại khung tự động", key=widget_key("auto", n, res.filename)
                ):
                    job["center"] = None
                    st.rerun()
            else:
                st.image(img, use_container_width=True)
        render_detail(res, res.bundles[0], closable=False)

    def render_jobs(cols_n: int) -> None:
        sel = st.session_state.selected
        for n, job in enumerate(ok_jobs):
            if job["single"]:
                render_single(job, n)
                continue
            res = job["result"]
            st.markdown("---")
            st.subheader(f"{res.filename}  ·  mã đầu {res.start_code}")
            st.caption(
                f"pitch = {res.pitch:.1f}px · bó đầu x = {res.a0:.1f} · "
                f"WB_GAIN = {np.round(res.wb_gain, 3).tolist()} · {len(res.bundles)} bó"
            )
            sel_idx = sel["idx"] if sel and sel["file"] == res.filename else None
            img = draw_overlay(res, sel_idx)

            if HAS_CLICK:
                st.caption("👆 Bấm vào một bó chỉ trên ảnh để xem chi tiết bên dưới")
                val = click_image(
                    img, widget_key("img", res.filename, st.session_state.run_id)
                )
                if val and val != st.session_state.last_click.get(res.filename):
                    st.session_state.last_click[res.filename] = val
                    x_orig = val["x"] * (img.width / val["width"])
                    idx = int(np.argmin([abs(b.x - x_orig) for b in res.bundles]))
                    st.session_state.selected = {"file": res.filename, "idx": idx}
                    st.session_state.picks = {}
                    st.rerun()
            else:
                st.image(img, use_container_width=True)

            if show_grid or not HAS_CLICK:
                with st.expander("Lưới bó chỉ", expanded=not HAS_CLICK):
                    render_bundle_grid(res, cols_n=cols_n)

            if sel_idx is not None:
                render_detail(res, res.bundles[sel_idx])
            else:
                st.info("Bấm vào một bó chỉ trên ảnh, thông tin sẽ hiện ở đây.")

    render_jobs(8)
elif not uploaded:
    st.info("Hãy tải một hoặc nhiều ảnh chỉ để bắt đầu.")
