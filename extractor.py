"""Thread color + code extraction (one row of bundles)."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_opening,
    label,
    median_filter,
    uniform_filter,
    uniform_filter1d,
)
from skimage import color
from skimage.filters import threshold_otsu
from skimage.transform import resize

# Tesseract chạy nhiều luồng rất chậm trên máy chủ ít CPU.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

try:
    import pytesseract
except ImportError:
    pytesseract = None


def _clean_for_ocr(img, long_side):
    """Làm rõ chữ in và xóa đường kẻ ô trên nhãn."""
    s = long_side / max(img.size)
    size = (max(1, int(img.width * s)), max(1, int(img.height * s)))
    g = np.asarray(img.convert("L").resize(size, Image.LANCZOS), dtype=float)
    dark = g < uniform_filter(g, 61) * 0.88
    n = max(40, g.shape[1] // 12)
    lines = binary_opening(dark, np.ones((1, n))) | binary_opening(dark, np.ones((n, 1)))
    lines = binary_dilation(lines, np.ones((5, 5)))
    return Image.fromarray(
        np.where(dark & ~lines, g * 0.6, 255).astype(np.uint8)
    )


def read_code(img) -> int | None:
    """Đọc mã 4 số in trên ảnh (Y2170 hoặc 2170). Nhiều mã thì chỉ lấy mã ở giữa ảnh."""
    if pytesseract is None:
        return None
    seen = defaultdict(list)
    for long_side in (1000, 1600, 2400):
        clean = _clean_for_ocr(img, long_side)
        try:
            data = pytesseract.image_to_data(
                clean,
                config="--psm 11 -c tessedit_char_whitelist=Y0123456789",
                output_type=pytesseract.Output.DICT,
                timeout=20,
            )
        except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError, RuntimeError):
            return None
        for text, conf, left, width in zip(
            data["text"], data["conf"], data["left"], data["width"]
        ):
            m = re.fullmatch(r"(Y?)(\d{4})", text.strip())
            if m:
                x = (left + width / 2) / clean.width
                seen[int(m.group(2))].append((bool(m.group(1)), float(conf), x))
        # Chỉ tin mã có chữ Y, mã đọc rõ, hoặc mã đọc ra giống nhau ở hai cỡ ảnh.
        good = {
            code: hits
            for code, hits in seen.items()
            if len(hits) >= 2 or any(c >= 60 or (y and c >= 30) for y, c, _ in hits)
        }
        if good and long_side >= 1600:
            off = {c: min(abs(x - 0.5) for _, _, x in hits) for c, hits in good.items()}
            code = min(off, key=off.get)
            # Thấy nhiều mã mà không mã nào ở giữa thì dễ nhầm sang bó bên cạnh.
            return code if len(off) == 1 or off[code] < 0.1 else None
    return None


def to_hex(rgb) -> str:
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def to_tch(code, rgb) -> str:
    """Một dòng theo mẫu bảng chỉ Gingko.TCH của Wilcom."""
    return f"Y{code},Gingko,Fix,A,{int(rgb[0])},{int(rgb[1])},{int(rgb[2])}"


def sat_val(a):
    maxc = a.max(axis=2)
    minc = a.min(axis=2)
    sat = np.where(maxc > 1e-5, (maxc - minc) / maxc, 0.0)
    return sat, maxc


def _s2l(c):
    c = np.asarray(c, dtype=float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _l2s(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255


def sv(pix):
    s, v = sat_val(pix.reshape(1, -1, 3))
    return s[0], v[0]


def _thread_mask(a, sat_levels, min_px=30):
    sat, val = sv(a)
    for s in sat_levels:
        t = (sat > s) & (val > 30)
        if t.sum() >= min_px:
            return t
    return None


def color_v1(pix, sat_percentile=75):
    sat, val = sv(pix)
    good = ~np.all(pix > 220, axis=1) & (val > 30) & (val < 245)
    if good.sum() < 10:
        good = (val > 30) & (val < 252)
    if good.sum() < 10:
        return None
    th = np.percentile(sat[good], sat_percentile)
    sel = good & (sat >= th)
    return tuple(int(x) for x in np.median(pix[sel], axis=0))


def color_v2(pix, wb_gain, sat_min=0.25, v_lo=25, v_hi=75):
    a = np.clip(pix * wb_gain, 0, 255)
    t = _thread_mask(a, (sat_min, 0.12, 0.05, 0.0))
    if t is None:
        return None
    _, val = sv(a)
    lo, hi = np.percentile(val[t], [v_lo, v_hi])
    sel = t & (val >= lo) & (val <= hi)
    if sel.sum() == 0:
        sel = t
    return tuple(int(x) for x in _l2s(_s2l(a[sel]).mean(axis=0)).round())


def color_v3(pix, wb_gain, sat_min=0.20, chroma_keep=50, L_lo=30, L_hi=85):
    a = np.clip(pix * wb_gain, 0, 255)
    t = _thread_mask(a, (sat_min, 0.10, 0.04, 0.0))
    if t is None:
        return None
    lab = color.rgb2lab((a / 255.0).reshape(-1, 1, 3)).reshape(-1, 3)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    step1 = t & (chroma >= np.percentile(chroma[t], 100 - chroma_keep))
    lo, hi = np.percentile(lab[step1, 0], [L_lo, L_hi])
    sel = step1 & (lab[:, 0] >= lo) & (lab[:, 0] <= hi)
    if sel.sum() == 0:
        sel = step1
    med = np.median(lab[sel], axis=0)
    rgb = color.lab2rgb(med.reshape(1, 1, 3)).reshape(3) * 255
    return tuple(int(x) for x in np.clip(rgb, 0, 255).round())


VERSIONS = [
    ("V1", "v1", color_v1),
    ("V2", "v2", color_v2),
    ("V3", "v3", color_v3),
]


def _comb_score(a, b, profile, width, n_bundles):
    xs = a + b * np.arange(n_bundles)
    if xs[-1] >= width - 1:
        return -1e9
    teeth = np.interp(xs, np.arange(width), profile)
    gaps = np.interp(xs[:-1] + b / 2, np.arange(width), profile)
    return teeth.sum() - gaps.sum()


def _place_box(lab, cx, y0, y1, box_w, pitch):
    """Dịch khung sang trái/phải một chút để nằm trọn trên bó chỉ (chỉ hay bị nghiêng)."""
    w = lab.shape[1]
    best = None
    max_shift = 0.25 * pitch
    for shift in np.linspace(-max_shift, max_shift, 11):
        x0 = min(max(int(round(cx + shift - box_w / 2)), 0), w - box_w)
        cols = np.median(lab[y0:y1, x0 : x0 + box_w], axis=0)
        spread = np.linalg.norm(cols - np.median(cols, axis=0), axis=1).mean()
        score = spread + 4.0 * abs(shift) / max_shift
        if best is None or score < best[0]:
            best = (score, x0)
    return best[1]


def _own_thread_mask(lab_box, keep_pct=70):
    """Giữ các điểm gần màu ở giữa khung nhất, bỏ nền và sợi của bó bên cạnh."""
    n_cols = lab_box.shape[1]
    q = n_cols // 4
    core = np.median(lab_box[:, q : n_cols - q].reshape(-1, 3), axis=0)
    dist = np.linalg.norm(lab_box - core, axis=2)
    return dist <= np.percentile(dist, keep_pct)


@dataclass
class BundleResult:
    code: str
    x: int
    disp_roi: np.ndarray
    rgb: dict
    hex: dict


@dataclass
class ImageExtractResult:
    filename: str
    start_code: int
    n_bundles: int
    wb_gain: np.ndarray
    pitch: float
    a0: float
    label_coef: np.ndarray | None  # None khi mỗi ảnh chỉ có một màu
    overlay: np.ndarray
    bundles: list[BundleResult]
    auto_found: bool = True


def _measure_old(arr, d_e, coef, cx, pitch, code, wb_gain, overlay):
    """Cách quét của app cũ: vùng quét hẹp, uốn theo bó chỉ."""
    h, w = arr.shape[:2]
    yb = int(np.polyval(coef, cx))
    center = float(cx)
    pys, pxs = [], []
    for d in range(10, int(0.30 * h)):
        y = yb + d
        if y >= h:
            break
        hw = min(0.30 * pitch, 6 + 0.10 * d)
        lo, hi = int(max(0, center - 1.5 * hw)), int(min(w, center + 1.5 * hw + 1))
        weights = d_e[y, lo:hi]
        if weights.sum() > 0:
            c = (np.arange(lo, hi) * weights).sum() / weights.sum()
            center = 0.8 * center + 0.2 * c
        l2, h2 = int(max(0, center - hw)), int(min(w, center + hw + 1))
        pys += [y] * (h2 - l2)
        pxs += list(range(l2, h2))

    py, px = np.array(pys), np.array(pxs)
    if len(py) == 0:
        return None
    de = d_e[py, px]
    fg = de >= np.percentile(de, 30)
    pix = arr[py[fg], px[fg]].astype(float)

    cols_rgb = {}
    for key, _, fn in VERSIONS:
        rgb = fn(pix) if key == "V1" else fn(pix, wb_gain)
        if rgb is None:
            rgb = tuple(int(v) for v in np.median(pix, axis=0))
        cols_rgb[key] = rgb

    y0, y1, x0, x1 = py.min(), py.max() + 1, px.min(), px.max() + 1
    m = np.zeros((y1 - y0, x1 - x0), bool)
    m[py - y0, px - x0] = True
    disp = arr[y0:y1, x0:x1].copy()
    disp[~m] = 255
    overlay[py[::4], px[::4]] = np.array([0, 220, 255], dtype=np.uint8)

    return BundleResult(
        code=code,
        x=int(cx),
        disp_roi=disp,
        rgb=cols_rgb,
        hex={k: to_hex(v) for k, v in cols_rgb.items()},
    )


def _measure_box(arr, lab, box, code, x, wb_gain, overlay) -> BundleResult:
    """Tính màu trong khung (x0, y0, x1, y1) và vẽ viền khung lên overlay."""
    x0, y0, x1, y1 = box
    roi = arr[y0:y1, x0:x1]
    pix = roi[_own_thread_mask(lab[y0:y1, x0:x1])].astype(float)

    cols_rgb = {}
    for key, _, fn in VERSIONS:
        rgb = fn(pix) if key == "V1" else fn(pix, wb_gain)
        if rgb is None:
            rgb = tuple(int(v) for v in np.median(pix, axis=0))
        cols_rgb[key] = rgb

    disp = roi.copy()
    border = max(2, int(round(arr.shape[1] / 700)))
    frame = overlay[y0:y1, x0:x1]
    for edge in (frame[:border], frame[-border:], frame[:, :border], frame[:, -border:]):
        edge[:] = (0, 220, 255)

    return BundleResult(
        code=code,
        x=x,
        disp_roi=disp,
        rgb=cols_rgb,
        hex={k: to_hex(v) for k, v in cols_rgb.items()},
    )


def _largest_box_around(mask, sy, sx):
    """Hình chữ nhật lớn nhất nằm trọn trong mask và chứa điểm (sy, sx)."""
    h, w = mask.shape
    best = (0, None)
    # left[y], right[y]: đoạn liền nhau quanh cột sx ở từng hàng
    left = np.full(h, sx)
    right = np.full(h, sx)
    for y in range(h):
        if not mask[y, sx]:
            continue
        gaps = np.where(~mask[y])[0]
        lo, hi = gaps[gaps < sx], gaps[gaps > sx]
        left[y] = lo[-1] + 1 if len(lo) else 0
        right[y] = hi[0] if len(hi) else w
    top = sy
    l_top, r_top = 0, w
    while top >= 0 and mask[top, sx]:
        l_top, r_top = max(l_top, left[top]), min(r_top, right[top])
        lo, hi = l_top, r_top
        bottom = sy
        while bottom < h and mask[bottom, sx]:
            lo, hi = max(lo, left[bottom]), min(hi, right[bottom])
            area = (hi - lo) * (bottom + 1 - top)
            if area > best[0]:
                best = (area, (int(lo), top, int(hi), bottom + 1))
            bottom += 1
        top -= 1
    return best[1]


def _find_thread_box(arr, seed):
    """Tìm khung lớn nhất nằm trọn trên bó chỉ tại điểm seed (tỉ lệ x, y trong ảnh).

    Trả về (khung, mask ngoài bó chỉ, có tách được khỏi xung quanh không).
    """
    h, w = arr.shape[:2]
    scale = min(1.0, 200 / max(h, w))
    sh, sw = max(8, round(h * scale)), max(8, round(w * scale))
    small = resize(arr / 255.0, (sh, sw), anti_aliasing=True)
    lab = median_filter(color.rgb2lab(small), size=(5, 5, 1))
    sx = min(sw - 1, int(seed[0] * sw))
    sy = min(sh - 1, int(seed[1] * sh))
    ry, rx = max(2, sh // 20), max(2, sw // 20)
    core = np.median(
        lab[max(0, sy - ry) : sy + ry + 1, max(0, sx - rx) : sx + rx + 1].reshape(-1, 3),
        axis=0,
    )
    dist = np.linalg.norm(lab - core, axis=2)
    th = float(np.clip(threshold_otsu(dist), 6, 16)) if dist.max() > 0 else 6.0
    same = binary_closing(np.pad(dist < th, 3), structure=np.ones((5, 5)))[3:-3, 3:-3]
    same[sy, sx] = True
    labels, _ = label(same)
    body = labels == labels[sy, sx]
    outside = resize(~body, (h, w), order=0).astype(bool)

    box = _largest_box_around(body, sy, sx)
    x0, y0, x1, y1 = box
    if (x1 - x0) < 0.05 * sw or (y1 - y0) < 0.05 * sh:
        # Điểm chọn rơi vào sợi lẻ hoặc bóng tối: dùng khung vừa phải quanh điểm đó.
        return (
            (max(0, int((seed[0] - 0.15) * w)), max(0, int((seed[1] - 0.2) * h)),
             min(w, int((seed[0] + 0.15) * w)), min(h, int((seed[1] + 0.2) * h))),
            outside,
            False,
        )
    ix, iy = 0.04 * (x1 - x0), 0.04 * (y1 - y0)
    full = (
        int((x0 + ix) / sw * w), int((y0 + iy) / sh * h),
        int((x1 - ix) / sw * w), int((y1 - iy) / sh * h),
    )
    return full, outside, bool(body.mean() < 0.85)


def process_single(
    arr: np.ndarray,
    code: int,
    use_wb: bool = True,
    width_pct: int = 100,
    height_pct: int = 100,
    center: tuple[float, float] | None = None,
) -> ImageExtractResult:
    """Ảnh chụp riêng một màu chỉ: quét một khung lớn trên thân chỉ.

    center là điểm trên bó chỉ theo tỉ lệ (0..1) do người dùng bấm; None thì lấy giữa ảnh.
    """
    h, w = arr.shape[:2]
    lab = color.rgb2lab(arr / 255.0)
    box, outside, auto_found = _find_thread_box(arr, center or (0.5, 0.5))

    # Chỉ cân bằng trắng khi có nền sáng, gần trung tính để làm chuẩn.
    wb_gain = np.ones(3)
    if use_wb and auto_found and outside.mean() > 0.05:
        rest = arr[outside].astype(float)
        light = rest.min(axis=1)
        bg = np.median(rest[light >= np.percentile(light, 75)], axis=0)
        if bg.max() > 120 and (bg.max() - bg.min()) / bg.max() < 0.25:
            wb_gain = bg.max() / bg

    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    bw = int(min(w, max(8, (box[2] - box[0]) * width_pct / 100)))
    bh = int(min(h, max(8, (box[3] - box[1]) * height_pct / 100)))
    x0 = min(max(int(round(cx - bw / 2)), 0), w - bw)
    y0 = min(max(int(round(cy - bh / 2)), 0), h - bh)

    overlay = arr.copy()
    bundle = _measure_box(
        arr, lab, (x0, y0, x0 + bw, y0 + bh), str(code), x0 + bw // 2, wb_gain, overlay
    )
    return ImageExtractResult(
        filename="",
        start_code=code,
        n_bundles=1,
        wb_gain=wb_gain,
        pitch=0.0,
        a0=float(cx),
        label_coef=None,
        overlay=overlay,
        bundles=[bundle],
        auto_found=auto_found,
    )


def process_image(
    arr: np.ndarray,
    start_code: int = 2168,
    n_bundles: int = 28,
    use_wb: bool = True,
    width_ratio: float = 0.8,
    old_scan: bool = False,
) -> ImageExtractResult:
    h, w = arr.shape[:2]

    bg = np.median(arr[int(h * 0.4) : int(h * 0.9), :12].reshape(-1, 3), axis=0)
    wb_gain = (bg.max() / (bg + 1e-6)) if use_wb else np.ones(3)

    y1_band, y2_band = int(h * 0.42), int(h * 0.72)
    band = arr[y1_band:y2_band].astype(float)
    sat_b, _ = sat_val(band)
    gray = band.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    profile = (sat_b * 255 * 0.5 + gx).mean(axis=0)
    profile = uniform_filter1d(profile, size=5)
    profile = profile - np.median(profile)

    best = (-1e9, None, None)
    for b in np.linspace(0.029 * w, 0.036 * w, 80):
        for a in np.linspace(0.01 * w, 0.07 * w, 120):
            s = _comb_score(a, b, profile, w, n_bundles)
            if s > best[0]:
                best = (s, a, b)
    _, a0, pitch = best
    if a0 is None or pitch is None:
        raise ValueError("Không khớp được các bó chỉ trên ảnh.")

    xs0 = a0 + pitch * np.arange(n_bundles)
    peaks = []
    for x in xs0:
        lo = int(max(0, x - pitch * 0.35))
        hi = int(min(w, x + pitch * 0.35))
        seg = np.clip(profile[lo:hi], 0, None)
        cx = (np.arange(lo, hi) * seg).sum() / seg.sum() if seg.sum() > 0 else x
        peaks.append(int(round(cx)))
    peaks = np.array(peaks)
    codes = [str(start_code + i) for i in range(len(peaks))]

    gray_full = arr.mean(axis=2)
    top = gray_full[: int(h * 0.5)]
    dark = gray_full < (np.median(top) - 50)
    run = uniform_filter1d(dark.astype(float), size=70, axis=1)
    y_lo, y_hi = int(h * 0.12), int(h * 0.55)
    bx, by = [], []
    for x in range(0, w, 3):
        rows = np.where(run[y_lo:y_hi, x] > 0.8)[0]
        if len(rows):
            bx.append(x)
            by.append(rows.max() + y_lo)
    bx, by = np.array(bx), np.array(by)
    if len(bx) < 10:
        raise ValueError("Không tìm thấy viền nhãn phía trên hàng chỉ.")
    coef = np.polyfit(bx, by, 1)
    for _ in range(3):
        ok = np.abs(by - np.polyval(coef, bx)) < 4
        if ok.sum() < 10:
            break
        coef = np.polyfit(bx[ok], by[ok], 1)

    lab = color.rgb2lab(arr / 255.0)
    # Khung quét: cao như vùng quét gốc, rộng theo khoảng cách giữa hai bó chỉ.
    d0, d1 = 10, int(0.30 * h)
    box_w = int(min(max(8, round(width_ratio * pitch)), w))

    if old_scan:
        bg_lab = np.median(lab[int(h * 0.4) : int(h * 0.9), :12].reshape(-1, 3), axis=0)
        d_e = np.linalg.norm(lab - bg_lab, axis=2)
    bundles: list[BundleResult] = []

    overlay = arr.copy()

    for cx, code in zip(peaks, codes):
        if old_scan:
            bundle = _measure_old(arr, d_e, coef, cx, pitch, code, wb_gain, overlay)
            if bundle is not None:
                bundles.append(bundle)
            continue
        yb = int(np.polyval(coef, cx))
        y0, y1 = max(0, yb + d0), min(h, yb + d1)
        if y1 - y0 < 8:
            continue
        x0 = _place_box(lab, float(cx), y0, y1, box_w, pitch)
        bundles.append(
            _measure_box(arr, lab, (x0, y0, x0 + box_w, y1), code, int(cx), wb_gain, overlay)
        )

    return ImageExtractResult(
        filename="",
        start_code=start_code,
        n_bundles=n_bundles,
        wb_gain=wb_gain,
        pitch=float(pitch),
        a0=float(a0),
        label_coef=coef,
        overlay=overlay,
        bundles=bundles,
    )

