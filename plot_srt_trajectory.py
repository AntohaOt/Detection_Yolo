#!/usr/bin/env python3
"""
Строит HTML-карту и (по возможности) PNG со снимком карты OSM и траекторией.

- HTML: только стандартная библиотека; карта в браузере.
- PNG: pip install matplotlib numpy  (нужен интернет при запуске — скачиваются тайлы OSM)

Пример:
  python plot_srt_trajectory.py --srt data/srt/DJI_0596.SRT --out map_output/trajectory.html
  python plot_srt_trajectory.py --simulate-detection-sec 20 \\
    --simulate-nadir-offset-m 18 -12
  # смещение в метрах: восток (+), север (+); камера «строго вниз», цель на плоскости земли
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

GPS_RE = re.compile(
    r"GPS\s*\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\)",
    re.IGNORECASE,
)
TIME_RE = re.compile(
    r"(\d{2}:\d{2}:\d{2}),(\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}),(\d{3})"
)


TrackPoint = tuple[float, float, float, float]  # lon, lat, alt_m, t_sec (начало субтитра)


def format_time_hms(t_sec: float) -> str:
    ms_total = max(0, int(round(t_sec * 1000.0)))
    ms = ms_total % 1000
    total_s = ms_total // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def interpolate_position_at_time(track: list[TrackPoint], t_query: float) -> tuple[float, float, float] | None:
    """Линейная интерполяция lon/lat/alt по времени субтитров."""
    if len(track) < 1:
        return None
    pts = sorted(track, key=lambda p: p[3])
    if t_query <= pts[0][3]:
        p = pts[0]
        return p[0], p[1], p[2]
    if t_query >= pts[-1][3]:
        p = pts[-1]
        return p[0], p[1], p[2]
    for i in range(len(pts) - 1):
        t0, t1 = pts[i][3], pts[i + 1][3]
        if t0 <= t_query <= t1:
            if t1 <= t0:
                w = 0.0
            else:
                w = (t_query - t0) / (t1 - t0)
            lon = pts[i][0] + w * (pts[i + 1][0] - pts[i][0])
            lat = pts[i][1] + w * (pts[i + 1][1] - pts[i][1])
            alt = pts[i][2] + w * (pts[i + 1][2] - pts[i][2])
            return lon, lat, alt
    return pts[-1][0], pts[-1][1], pts[-1][2]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def offset_latlon_from_enu(lon0: float, lat0: float, d_east_m: float, d_north_m: float) -> tuple[float, float]:
    """
    Сдвиг точки на касательной плоскости (малые расстояния, порядка сотен метров).
    d_east_m — на восток, d_north_m — на север (ENU).
    """
    r = 6371000.0
    lat_rad = math.radians(lat0)
    cos_lat = math.cos(lat_rad)
    if abs(cos_lat) < 1e-9:
        cos_lat = 1e-9 if cos_lat >= 0 else -1e-9
    dlat = (d_north_m / r) * (180.0 / math.pi)
    dlon = (d_east_m / (r * cos_lat)) * (180.0 / math.pi)
    return lon0 + dlon, lat0 + dlat


def parse_dji_srt(path: Path) -> list[TrackPoint]:
    """
    Возвращает список (lon, lat, alt_m, t_sec) — t_sec по началу интервала субтитра.
    В SRT DJI порядок в GPS — долгота, широта, высота (как в DJI_0596.SRT).
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\n\s*\n", text.strip())
    out: list[TrackPoint] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        t_sec = float("nan")
        gps_line: str | None = None
        for ln in lines:
            if "-->" in ln:
                m = TIME_RE.search(ln)
                if m:
                    hms, ms, _hms_end, _ms_end = m.group(1), m.group(2), m.group(3), m.group(4)
                    hh, mm, ss = hms.split(":")
                    t_sec = int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0
            if GPS_RE.search(ln):
                gps_line = ln
        if not gps_line or math.isnan(t_sec):
            continue
        m = GPS_RE.search(gps_line)
        if not m:
            continue
        lon, lat, alt = float(m.group(1)), float(m.group(2)), float(m.group(3))
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        out.append((lon, lat, alt, t_sec))
    return out


def thin_points(
    points: list[TrackPoint],
    min_step_m: float,
) -> list[TrackPoint]:
    if not points:
        return []
    kept: list[TrackPoint] = [points[0]]
    for p in points[1:]:
        lon, lat, alt, _ts = p
        plon, plat, _, _ = kept[-1]
        if haversine_m(plat, plon, lat, lon) >= min_step_m:
            kept.append(p)
    if points[-1] is not kept[-1]:
        kept.append(points[-1])
    return kept


def build_leaflet_html(
    points: list[TrackPoint],
    title: str,
    detection: tuple[float, float, float, str, float] | None = None,
    *,
    nadir_latlon: tuple[float, float] | None = None,
    ground_offset_en_m: tuple[float, float] = (0.0, 0.0),
    map_style: str = "osm",
) -> str:
    """Leaflet: [[lat, lon], ...]. detection — цель (lon, lat, alt, label, t_video_sec).
    nadir_latlon — (lat, lon) точки под дроном; ground_offset_en_m — (восток, север) метры."""
    path_ll = [[p[1], p[0]] for p in points]
    start = points[0]
    end = points[-1]
    t0s = format_time_hms(start[3])
    t1s = format_time_hms(end[3])
    path_json = json.dumps(path_ll)
    title_json = json.dumps(title, ensure_ascii=False)
    if map_style == "satellite":
        tile_url = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        tile_attr = (
            "Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community"
        )
        tile_max_zoom = 19
    else:
        tile_url = "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        tile_attr = "&copy; OpenStreetMap"
        tile_max_zoom = 19
    tile_url_json = json.dumps(tile_url)
    tile_attr_json = json.dumps(tile_attr, ensure_ascii=False)

    start_popup = json.dumps(
        f"Старт {t0s}<br>Высота GPS: {start[2]:.1f} м",
        ensure_ascii=False,
    )
    end_popup = json.dumps(
        f"Финиш {t1s}<br>Высота GPS: {end[2]:.1f} м",
        ensure_ascii=False,
    )

    det_block = ""
    det_fit = ""
    if detection is not None:
        dlon, dlat, dalt, dlabel, dvsec = detection
        det_ll = [dlat, dlon]
        off_e, off_n = ground_offset_en_m
        model_txt = "Камера надир; цель на плоскости земли, смещение от надира в ENU (м)."
        if nadir_latlon is not None:
            nlat, nlon = nadir_latlon
            off_line = f"<br>Смещение от надира: {off_e:.1f} м В, {off_n:.1f} м С"
            nad_line = f"<br>Надир (под дроном): {nlat:.6f}, {nlon:.6f}"
        else:
            off_line = ""
            nad_line = ""
        det_popup = json.dumps(
            f"{dlabel}<br>Время видео: {dvsec:.2f} с{off_line}{nad_line}"
            f"<br>Цель (GPS): {dlat:.6f}, {dlon:.6f}<br>Высота дрона (SRT): {dalt:.1f} м"
            f"<br><i>{model_txt}</i>",
            ensure_ascii=False,
        )
        det_json = json.dumps(det_ll)
        det_block = f"""
    const det = {det_json};
    L.circleMarker(det, {{
      radius: 11,
      color: '#ff6600',
      fillColor: '#ff9933',
      fillOpacity: 0.95,
      weight: 2
    }}).bindPopup({det_popup}).addTo(map);
"""
        show_link = (
            nadir_latlon is not None
            and (abs(off_e) > 0.05 or abs(off_n) > 0.05)
            and haversine_m(nadir_latlon[0], nadir_latlon[1], dlat, dlon) > 0.3
        )
        if show_link:
            nlat, nlon = nadir_latlon
            nad_json = json.dumps([nlat, nlon])
            nad_popup = json.dumps(
                f"Надир (под дроном)<br>{nlat:.6f}, {nlon:.6f}<br>→ смещение цели {off_e:.1f} м В, {off_n:.1f} м С",
                ensure_ascii=False,
            )
            det_block += f"""
    const nad = {nad_json};
    L.circleMarker(nad, {{
      radius: 7,
      color: '#1565c0',
      fillColor: '#42a5f5',
      fillOpacity: 0.9,
      weight: 2
    }}).bindPopup({nad_popup}).addTo(map);
    L.polyline([nad, det], {{
      color: '#37474f',
      weight: 2,
      dashArray: '8 6',
      opacity: 0.85
    }}).addTo(map);
"""
            det_fit = """
    const allPts = path.concat([det, nad]);
    map.fitBounds(allPts, { padding: [28, 28] });
"""
        else:
            det_fit = """
    const allPts = path.concat([det]);
    map.fitBounds(allPts, { padding: [28, 28] });
"""

    fit_js = det_fit if detection is not None else "\n    map.fitBounds(path, { padding: [24, 24] });\n"

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
    integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY="
    crossorigin="" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
    integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="
    crossorigin=""></script>
  <style>html, body, #map {{ height: 100%; margin: 0; }}</style>
</head>
<body>
  <div id="map"></div>
  <script>
    const path = {path_json};
    const title = {title_json};
    const map = L.map('map');
    L.tileLayer({tile_url_json}, {{
      maxZoom: {tile_max_zoom},
      attribution: {tile_attr_json}
    }}).addTo(map);
    L.polyline(path, {{ color: '#1e90ff', weight: 4, opacity: 0.9 }}).bindPopup(title).addTo(map);
    L.circleMarker(path[0], {{
      radius: 8, color: '#228b22', fillColor: '#228b22', fillOpacity: 1
    }}).bindPopup({start_popup}).addTo(map);
    L.circleMarker(path[path.length - 1], {{
      radius: 8, color: '#b22222', fillColor: '#b22222', fillOpacity: 1
    }}).bindPopup({end_popup}).addTo(map);
{det_block}{fit_js}  </script>
</body>
</html>
"""


OSM_TILE_UA = "DroneTrajectoryPlot/1.0 (educational project; respects OSM tile policy)"


def _fetch_tile(z: int, x: int, y: int, map_style: str = "osm"):
    from matplotlib import image as mpimg

    if map_style == "satellite":
        url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    else:
        url = f"https://tile.openstreetmap.org/{z}/{x}/{y}.png"
    req = urllib.request.Request(url, headers={"User-Agent": OSM_TILE_UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
        content_type = (resp.headers.get("Content-Type") or "").lower()
    time.sleep(0.12)
    fmt = None
    if "jpeg" in content_type or "jpg" in content_type:
        fmt = "jpg"
    elif "png" in content_type:
        fmt = "png"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        fmt = "png"
    elif raw.startswith(b"\xff\xd8\xff"):
        fmt = "jpg"
    return mpimg.imread(io.BytesIO(raw), format=fmt)


def _latlon_to_global_px(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    """Глобальные пиксели схемы OSM (y вниз), зум zoom, тайл 256 px."""
    lat = min(max(lat, -85.05112878), 85.05112878)
    siny = math.sin(math.radians(lat))
    siny = min(max(siny, -0.9999), 0.9999)
    n = 2.0**zoom
    x = (lon + 180.0) / 360.0 * n * 256.0
    y = (0.5 - math.log((1.0 + siny) / (1.0 - siny)) / (4.0 * math.pi)) * n * 256.0
    return x, y


def _fetch_osm_tile(z: int, x: int, y: int):
    return _fetch_tile(z, x, y, map_style="osm")


def save_trajectory_png(
    points: list[TrackPoint],
    png_path: Path,
    title: str,
    dpi: int = 160,
    padding_ratio: float = 0.22,
    max_tiles: int = 80,
    detection: tuple[float, float] | None = None,
    nadir_latlon: tuple[float, float] | None = None,
    map_style: str = "osm",
) -> None:
    import numpy as np
    import matplotlib.pyplot as plt

    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    if detection is not None:
        dlon, dlat = detection[0], detection[1]
        if nadir_latlon is not None:
            nlat, nlon = nadir_latlon
            lons_b = lons + [dlon, nlon]
            lats_b = lats + [dlat, nlat]
        else:
            lons_b = lons + [dlon]
            lats_b = lats + [dlat]
    else:
        lons_b, lats_b = lons, lats

    best_z = 10
    for z in range(19, 9, -1):
        xs_z = []
        ys_z = []
        for la, lo in zip(lats_b, lons_b):
            gx, gy = _latlon_to_global_px(la, lo, z)
            xs_z.append(gx)
            ys_z.append(gy)
        min_gx, max_gx = min(xs_z), max(xs_z)
        min_gy, max_gy = min(ys_z), max(ys_z)
        dx = max(max_gx - min_gx, 8.0)
        dy = max(max_gy - min_gy, 8.0)
        pad_x = dx * padding_ratio
        pad_y = dy * padding_ratio
        bx0, bx1 = min_gx - pad_x, max_gx + pad_x
        by0, by1 = min_gy - pad_y, max_gy + pad_y
        tx0, tx1 = int(bx0 // 256), int(bx1 // 256)
        ty0, ty1 = int(by0 // 256), int(by1 // 256)
        tw = tx1 - tx0 + 1
        th = ty1 - ty0 + 1
        if tw * th <= max_tiles and tw * 256 <= 9000 and th * 256 <= 9000:
            best_z = z
            break

    z = best_z
    xs_b, ys_b = [], []
    for la, lo in zip(lats_b, lons_b):
        gx, gy = _latlon_to_global_px(la, lo, z)
        xs_b.append(gx)
        ys_b.append(gy)
    min_gx, max_gx = min(xs_b), max(xs_b)
    min_gy, max_gy = min(ys_b), max(ys_b)
    dx = max(max_gx - min_gx, 8.0)
    dy = max(max_gy - min_gy, 8.0)
    pad_x = dx * padding_ratio
    pad_y = dy * padding_ratio
    bx0, bx1 = min_gx - pad_x, max_gx + pad_x
    by0, by1 = min_gy - pad_y, max_gy + pad_y
    tx0, tx1 = int(bx0 // 256), int(bx1 // 256)
    ty0, ty1 = int(by0 // 256), int(by1 // 256)

    xs, ys = [], []
    for la, lo in zip(lats, lons):
        gx, gy = _latlon_to_global_px(la, lo, z)
        xs.append(gx)
        ys.append(gy)

    rows: list[np.ndarray] = []
    for ty in range(ty0, ty1 + 1):
        row_tiles: list[np.ndarray] = []
        for tx in range(tx0, tx1 + 1):
            try:
                img = _fetch_tile(z, tx, ty, map_style=map_style)
            except (urllib.error.URLError, OSError, ValueError) as e:
                raise RuntimeError(f"Не удалось загрузить тайл z={z} x={tx} y={ty}: {e}") from e
            if img.dtype == np.float32 or img.dtype == np.float64:
                img = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
            if img.ndim == 2:
                img = np.stack([img, img, img], axis=-1)
            if img.shape[-1] == 4:
                img = img[..., :3]
            row_tiles.append(img)
        rows.append(np.hstack(row_tiles))
    canvas = np.vstack(rows)

    ox, oy = tx0 * 256, ty0 * 256
    px = [x - ox for x in xs]
    py = [y - oy for y in ys]
    det_px: tuple[float, float] | None = None
    nad_px: tuple[float, float] | None = None
    if detection is not None:
        dgx, dgy = _latlon_to_global_px(dlat, dlon, z)
        det_px = (dgx - ox, dgy - oy)
    if nadir_latlon is not None and det_px is not None:
        nlat, nlon = nadir_latlon
        ngx, ngy = _latlon_to_global_px(nlat, nlon, z)
        nad_px = (ngx - ox, ngy - oy)

    fig_w = min(14.0, max(8.0, canvas.shape[1] / dpi))
    fig_h = min(14.0, max(6.0, canvas.shape[0] / dpi))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax.imshow(canvas, origin="upper")
    ax.plot(px, py, color="#1e90ff", linewidth=max(2.0, dpi / 55), solid_capstyle="round", zorder=5)
    ax.scatter(
        [px[0]],
        [py[0]],
        c="#228b22",
        s=max(40, dpi // 2),
        zorder=6,
        edgecolors="white",
        linewidths=1.0,
    )
    ax.scatter(
        [px[-1]],
        [py[-1]],
        c="#b22222",
        s=max(40, dpi // 2),
        zorder=6,
        edgecolors="white",
        linewidths=1.0,
    )
    if det_px is not None:
        ax.scatter(
            [det_px[0]],
            [det_px[1]],
            c="#ff6600",
            s=max(90, dpi),
            zorder=7,
            edgecolors="white",
            linewidths=1.2,
            marker="*",
        )
    if nad_px is not None and det_px is not None:
        ax.plot(
            [nad_px[0], det_px[0]],
            [nad_px[1], det_px[1]],
            color="#37474f",
            linewidth=1.8,
            linestyle=(0, (6, 5)),
            alpha=0.9,
            zorder=4,
        )
        ax.scatter(
            [nad_px[0]],
            [nad_px[1]],
            c="#42a5f5",
            s=max(55, dpi // 2),
            zorder=6,
            edgecolors="white",
            linewidths=1.0,
        )
    ax.text(
        0.01,
        0.99,
        title,
        transform=ax.transAxes,
        fontsize=10,
        va="top",
        ha="left",
        color="#111",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, edgecolor="none"),
    )
    ax.text(
        6,
        canvas.shape[0] - 8,
        "© OpenStreetMap contributors" if map_style == "osm" else "© Esri, Maxar, Earthstar Geographics",
        fontsize=7,
        color="white",
        va="bottom",
        ha="left",
        bbox=dict(facecolor="black", alpha=0.4, pad=1.5, edgecolor="none"),
    )
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(png_path), bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Карта траектории дрона по DJI SRT")
    ap.add_argument(
        "--srt",
        type=Path,
        default=here / "data" / "srt" / "DJI_0596.SRT",
        help="Путь к .srt",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=here / "map_output" / "trajectory.html",
        help="Куда сохранить HTML",
    )
    ap.add_argument(
        "--min-step-m",
        type=float,
        default=0.35,
        help="Минимальный шаг между точками полилинии, м (упрощение дубликатов)",
    )
    ap.add_argument("--no-thin", action="store_true", help="Не упрощать точки")
    ap.add_argument(
        "--png-out",
        type=Path,
        default=None,
        help="Куда сохранить PNG (по умолчанию — тот же каталог и имя, что у HTML, но .png)",
    )
    ap.add_argument(
        "--no-png",
        action="store_true",
        help="Не сохранять растровую карту",
    )
    ap.add_argument("--dpi", type=int, default=160, help="DPI для PNG")
    ap.add_argument(
        "--simulate-detection-sec",
        type=float,
        default=None,
        metavar="T",
        help="Секунда на видео: маркер «обнаружение» на карте (GPS из SRT, линейная интерполяция)",
    )
    ap.add_argument(
        "--simulate-detection-label",
        type=str,
        default="Человек (симуляция)",
        help="Подпись для маркера обнаружения",
    )
    ap.add_argument(
        "--simulate-nadir-offset-m",
        type=float,
        nargs=2,
        metavar=("EAST", "NORTH"),
        default=None,
        help="Смещение цели на земле от надира (м): восток (+), север (+). Только с --simulate-detection-sec",
    )
    ap.add_argument(
        "--map-style",
        type=str,
        default="osm",
        choices=["osm", "satellite"],
        help="Подложка карты для HTML: osm или satellite",
    )
    args = ap.parse_args()
    srt_path: Path = args.srt
    if not srt_path.is_file():
        data_srt_dir = here / "data" / "srt"
        candidates = sorted(list(data_srt_dir.glob("*.SRT")) + list(data_srt_dir.glob("*.srt")))
        if candidates:
            srt_path = candidates[0]
            print(f"Файл по умолчанию не найден, использую: {srt_path}")
        else:
            raise SystemExit(f"Файл не найден: {srt_path}")
    if args.simulate_nadir_offset_m is not None and args.simulate_detection_sec is None:
        raise SystemExit(
            "Аргумент --simulate-nadir-offset-m задаётся только вместе с --simulate-detection-sec"
        )

    raw = parse_dji_srt(srt_path)
    if len(raw) < 2:
        raise SystemExit("В SRT не найдено достаточно точек GPS(...)")

    pts = raw if args.no_thin else thin_points(raw, args.min_step_m)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    title = f"Траектория: {srt_path.name}"

    detection: tuple[float, float, float, str, float] | None = None
    det_lonlat: tuple[float, float] | None = None
    off_e = off_n = 0.0
    if args.simulate_nadir_offset_m is not None:
        off_e, off_n = float(args.simulate_nadir_offset_m[0]), float(args.simulate_nadir_offset_m[1])

    nadir_latlon: tuple[float, float] | None = None
    if args.simulate_detection_sec is not None:
        tq = args.simulate_detection_sec
        ip = interpolate_position_at_time(raw, tq)
        if ip is None:
            raise SystemExit("Не удалось вычислить позицию для маркера обнаружения.")
        by_t = sorted(raw, key=lambda p: p[3])
        t_min, t_max = by_t[0][3], by_t[-1][3]
        if tq < t_min or tq > t_max:
            print(
                f"Замечание: время {tq} с вне интервала SRT "
                f"[{format_time_hms(t_min)} — {format_time_hms(t_max)}]; "
                "координаты взяты с ближайшего края."
            )
        lon_n, lat_n, alt = ip[0], ip[1], ip[2]
        lon_t, lat_t = offset_latlon_from_enu(lon_n, lat_n, off_e, off_n)
        detection = (lon_t, lat_t, alt, args.simulate_detection_label, tq)
        det_lonlat = (lon_t, lat_t)
        nadir_latlon = (lat_n, lon_n)
        title = f"{title} + обнаружение на {tq:g} с"
        if abs(off_e) > 0.01 or abs(off_n) > 0.01:
            title += f" (надир +{off_e:g} м В, {off_n:g} м С)"

    html = build_leaflet_html(
        pts,
        title,
        detection,
        nadir_latlon=nadir_latlon if abs(off_e) > 0.01 or abs(off_n) > 0.01 else None,
        ground_offset_en_m=(off_e, off_n),
        map_style=args.map_style,
    )
    args.out.write_text(html, encoding="utf-8")
    print(f"Точек в SRT: {len(raw)}, на карте: {len(pts)}")
    print(f"HTML: {args.out.resolve()}")

    want_png = not args.no_png
    png_path: Path | None = None
    if want_png:
        png_path = args.png_out if args.png_out is not None else args.out.with_suffix(".png")

    if want_png and png_path is not None:
        try:
            save_trajectory_png(
                pts,
                png_path,
                title,
                dpi=args.dpi,
                detection=det_lonlat,
                map_style=args.map_style,
                nadir_latlon=nadir_latlon
                if det_lonlat is not None
                and nadir_latlon is not None
                and (abs(off_e) > 0.01 or abs(off_n) > 0.01)
                else None,
            )
            print(f"PNG:  {png_path.resolve()}")
        except ImportError as e:
            print(
                "PNG не сохранён: не хватает пакетов. Установите:\n"
                "  pip install matplotlib numpy\n"
                f"  ({e})"
            )
        except Exception as e:
            print(f"PNG не сохранён ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
