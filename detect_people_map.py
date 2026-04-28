#!/usr/bin/env python3
"""
Запуск YOLOv8 по видео и нанесение обнаружений человека на карту по SRT.

Модель: для SAR (по умолчанию ваш fine-tune).
Геопривязка: надирная камера, цель ставится в точку под дроном на момент кадра.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from plot_srt_trajectory import (
    _fetch_tile,
    _latlon_to_global_px,
    haversine_m,
    interpolate_position_at_time,
    parse_dji_srt,
    thin_points,
)


def build_map_html(
    track_points: list[tuple[float, float, float, float]],
    detections: list[dict[str, float | int]],
    title: str,
    map_style: str = "osm",
) -> str:
    path_ll = [[p[1], p[0]] for p in track_points]
    path_json = json.dumps(path_ll)
    det_json = json.dumps(detections, ensure_ascii=False)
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
    const detections = {det_json};
    const title = {title_json};
    const map = L.map('map');
    L.tileLayer({tile_url_json}, {{
      maxZoom: {tile_max_zoom},
      attribution: {tile_attr_json}
    }}).addTo(map);
    L.polyline(path, {{ color: '#1e90ff', weight: 4, opacity: 0.9 }}).bindPopup(title).addTo(map);
    L.circleMarker(path[0], {{
      radius: 7, color: '#228b22', fillColor: '#228b22', fillOpacity: 1
    }}).bindPopup('Старт').addTo(map);
    L.circleMarker(path[path.length - 1], {{
      radius: 7, color: '#b22222', fillColor: '#b22222', fillOpacity: 1
    }}).bindPopup('Финиш').addTo(map);
    for (const d of detections) {{
      const ll = [d.lat, d.lon];
      const shot = d.shot ? `<br>скриншот: ${{d.shot}}` : '';
      const txt = `Человек #${{d.id}}<br>t=${{d.t_start.toFixed(2)}}-${{d.t_end.toFixed(2)}} c<br>conf_max=${{d.conf.toFixed(2)}}<br>наблюдений=${{d.hits}}${{shot}}`;
      L.circleMarker(ll, {{
        radius: 6,
        color: '#ff6600',
        fillColor: '#ff9933',
        fillOpacity: 0.95,
        weight: 2
      }}).bindPopup(txt).addTo(map);
    }}
    const allPts = detections.length ? path.concat(detections.map(d => [d.lat, d.lon])) : path;
    map.fitBounds(allPts, {{ padding: [24, 24] }});
  </script>
</body>
</html>
"""


def save_map_png(
    track_points: list[tuple[float, float, float, float]],
    detections: list[dict[str, float | int | str]],
    out_png: Path,
    dpi: int = 160,
    map_style: str = "osm",
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    lons = [p[0] for p in track_points]
    lats = [p[1] for p in track_points]
    for d in detections:
        lons.append(float(d["lon"]))
        lats.append(float(d["lat"]))

    z = 17
    xs = []
    ys = []
    for la, lo in zip(lats, lons):
        gx, gy = _latlon_to_global_px(la, lo, z)
        xs.append(gx)
        ys.append(gy)
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    dx = max(maxx - minx, 16.0)
    dy = max(maxy - miny, 16.0)
    pad_x = dx * 0.25
    pad_y = dy * 0.25
    bx0, bx1 = minx - pad_x, maxx + pad_x
    by0, by1 = miny - pad_y, maxy + pad_y
    tx0, tx1 = int(bx0 // 256), int(bx1 // 256)
    ty0, ty1 = int(by0 // 256), int(by1 // 256)

    rows: list[np.ndarray] = []
    for ty in range(ty0, ty1 + 1):
        row_tiles: list[np.ndarray] = []
        for tx in range(tx0, tx1 + 1):
            img = _fetch_tile(z, tx, ty, map_style=map_style)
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
    path_x = []
    path_y = []
    for p in track_points:
        gx, gy = _latlon_to_global_px(p[1], p[0], z)
        path_x.append(gx - ox)
        path_y.append(gy - oy)

    fig, ax = plt.subplots(figsize=(12, 9), dpi=dpi)
    ax.imshow(canvas, origin="upper")
    ax.plot(path_x, path_y, color="#1e90ff", linewidth=3, zorder=5)
    ax.scatter([path_x[0]], [path_y[0]], c="#228b22", s=55, zorder=6, edgecolors="white", linewidths=1.0)
    ax.scatter([path_x[-1]], [path_y[-1]], c="#b22222", s=55, zorder=6, edgecolors="white", linewidths=1.0)

    for d in detections:
        gx, gy = _latlon_to_global_px(float(d["lat"]), float(d["lon"]), z)
        px, py = gx - ox, gy - oy
        ax.scatter([px], [py], c="#ff6600", s=90, marker="*", zorder=7, edgecolors="white", linewidths=1.0)
        ax.text(px + 6, py - 6, f"#{int(d['id'])}", fontsize=8, color="black", zorder=8)

    ax.axis("off")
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
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.1)
    fig.savefig(str(out_png), bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)


def merge_fragmented_tracks(
    detections: list[dict[str, float | int | str | object]],
    max_gap_sec: float,
    max_dist_m: float,
) -> list[dict[str, float | int | str | object]]:
    """
    Склеивает фрагменты одного и того же человека, если:
    - следующий трек начинается вскоре после окончания предыдущего;
    - и географически они рядом.
    """
    if not detections:
        return []

    ordered = sorted(detections, key=lambda d: float(d["t_start"]))
    merged: list[dict[str, float | int | str | object]] = []
    next_id = 1

    for d in ordered:
        lat = float(d["lat"])
        lon = float(d["lon"])
        t_start = float(d["t_start"])
        t_end = float(d["t_end"])
        conf = float(d["conf"])
        hits = int(d["hits"])
        shot = str(d.get("shot", ""))
        best_frame_img = d.get("best_frame_img")

        best_idx = None
        best_dist = 1e18
        for i, m in enumerate(merged):
            dt = t_start - float(m["t_end"])
            if dt < 0 or dt > max_gap_sec:
                continue
            dist = haversine_m(float(m["lat"]), float(m["lon"]), lat, lon)
            if dist <= max_dist_m and dist < best_dist:
                best_idx = i
                best_dist = dist

        if best_idx is None:
            merged.append(
                {
                    "id": next_id,
                    "lat": lat,
                    "lon": lon,
                    "t_start": t_start,
                    "t_end": t_end,
                    "conf": conf,
                    "hits": hits,
                    "shot": shot,
                    "best_frame_img": best_frame_img,
                }
            )
            next_id += 1
        else:
            m = merged[best_idx]
            old_hits = int(m["hits"])
            total_hits = old_hits + hits
            m["lat"] = (float(m["lat"]) * old_hits + lat * hits) / max(total_hits, 1)
            m["lon"] = (float(m["lon"]) * old_hits + lon * hits) / max(total_hits, 1)
            m["t_end"] = max(float(m["t_end"]), t_end)
            if conf > float(m["conf"]):
                m["conf"] = conf
                if shot:
                    m["shot"] = shot
                if best_frame_img is not None:
                    m["best_frame_img"] = best_frame_img
            m["hits"] = total_hits

    return merged


def merge_by_location_reid(
    detections: list[dict[str, float | int | str | object]],
    max_dist_m: float,
    overlap_guard_sec: float = 0.3,
) -> list[dict[str, float | int | str | object]]:
    """
    Дополнительная "ре-идентификация" по геозоне:
    если два события близки по координате, считаем это тем же человеком
    даже при большой паузе (например дрон улетел и вернулся).
    При этом не склеиваем события, которые заметно перекрываются по времени,
    чтобы не склеивать двух разных людей, стоящих рядом одновременно.
    """
    if not detections:
        return []

    ordered = sorted(detections, key=lambda d: float(d["t_start"]))
    merged: list[dict[str, float | int | str | object]] = []
    next_id = 1

    for d in ordered:
        lat = float(d["lat"])
        lon = float(d["lon"])
        t_start = float(d["t_start"])
        t_end = float(d["t_end"])
        conf = float(d["conf"])
        hits = int(d["hits"])
        shot = str(d.get("shot", ""))
        best_frame_img = d.get("best_frame_img")

        best_idx = None
        best_dist = 1e18
        for i, m in enumerate(merged):
            m_start = float(m["t_start"])
            m_end = float(m["t_end"])
            # Защита от склейки одновременных наблюдений рядом.
            overlap = min(m_end, t_end) - max(m_start, t_start)
            if overlap > overlap_guard_sec:
                continue

            dist = haversine_m(float(m["lat"]), float(m["lon"]), lat, lon)
            if dist <= max_dist_m and dist < best_dist:
                best_idx = i
                best_dist = dist

        if best_idx is None:
            merged.append(
                {
                    "id": next_id,
                    "lat": lat,
                    "lon": lon,
                    "t_start": t_start,
                    "t_end": t_end,
                    "conf": conf,
                    "hits": hits,
                    "shot": shot,
                    "best_frame_img": best_frame_img,
                }
            )
            next_id += 1
        else:
            m = merged[best_idx]
            old_hits = int(m["hits"])
            total_hits = old_hits + hits
            m["lat"] = (float(m["lat"]) * old_hits + lat * hits) / max(total_hits, 1)
            m["lon"] = (float(m["lon"]) * old_hits + lon * hits) / max(total_hits, 1)
            m["t_start"] = min(float(m["t_start"]), t_start)
            m["t_end"] = max(float(m["t_end"]), t_end)
            if conf > float(m["conf"]):
                m["conf"] = conf
                if shot:
                    m["shot"] = shot
                if best_frame_img is not None:
                    m["best_frame_img"] = best_frame_img
            m["hits"] = total_hits

    return merged


def normalize_video_ffmpeg(
    src_video: Path,
    dst_video: Path,
    target_w: int,
    target_h: int,
) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_video),
        "-vf",
        (
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
        ),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(dst_video),
    ]
    subprocess.run(cmd, check=True, capture_output=False)


def extract_srt_from_mp4(src_video: Path, dst_srt: Path) -> tuple[bool, str]:
    """
    Пытается извлечь встроенный subtitle stream из MP4 в SRT.
    Возвращает (ok, message).
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_video),
        "-map",
        "0:s:0",
        str(dst_srt),
    ]
    try:
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    except FileNotFoundError:
        return False, "ffmpeg не найден. Установите ffmpeg для извлечения SRT из MP4."
    except Exception as e:  # pragma: no cover
        return False, f"Не удалось запустить ffmpeg: {e}"

    if res.returncode == 0 and dst_srt.is_file() and dst_srt.stat().st_size > 0:
        return True, f"SRT извлечен: {dst_srt}"

    err = (res.stderr or "")[-1200:]
    if "Stream map '0:s:0' matches no streams" in err or "Output file #0 does not contain any stream" in err:
        return False, (
            "Во встроенном MP4 не найден поток субтитров. "
            "Добавьте отдельный .srt в data/srt или используйте видео с subtitle-треком DJI."
        )
    return False, "Не удалось извлечь SRT из MP4. Проверьте, что в видео есть встроенные субтитры DJI."


def resolve_video_and_srt(video_arg: str, srt_arg: str | None) -> tuple[Path, Path]:
    """
    Пользователь может передать:
    - только имя видео (например DJI_0003.MP4) -> ищем в data/video
    - относительный/абсолютный путь до видео
    SRT:
    - если передан явно -> используем его
    - иначе ищем в data/srt/<stem>.SRT (или .srt), если нет -> пытаемся извлечь из MP4.
    """
    here = Path(__file__).resolve().parent
    data_video_dir = here / "data" / "video"
    data_srt_dir = here / "data" / "srt"
    data_srt_dir.mkdir(parents=True, exist_ok=True)

    raw_video = Path(video_arg)
    if raw_video.is_file():
        video_path = raw_video
    else:
        candidate = data_video_dir / raw_video.name
        if candidate.is_file():
            video_path = candidate
        else:
            raise SystemExit(
                f"Видео не найдено: {video_arg}\n"
                f"Положите файл в {data_video_dir} или укажите полный путь."
            )

    if srt_arg:
        srt_path = Path(srt_arg)
        if not srt_path.is_file():
            raise SystemExit(f"SRT не найден: {srt_path}")
        return video_path, srt_path

    stem = video_path.stem
    srt_upper = data_srt_dir / f"{stem}.SRT"
    srt_lower = data_srt_dir / f"{stem}.srt"
    if srt_upper.is_file():
        return video_path, srt_upper
    if srt_lower.is_file():
        return video_path, srt_lower

    ok, msg = extract_srt_from_mp4(video_path, srt_upper)
    print(msg)
    if ok:
        return video_path, srt_upper
    raise SystemExit(
        "Обработка остановлена: отсутствует SRT.\n"
        "Если у вашего дрона нет встроенных subtitle-данных, положите отдельный .srt в data/srt."
    )


def main() -> None:
    default_out_html = Path("map_output/detections_map.html")
    default_out_video = Path("map_output/detections_annotated.mp4")
    default_out_png = Path("map_output/detections_map.png")
    default_shots_dir = Path("map_output/detection_screenshots")
    default_norm_video = Path("map_output/normalized_1080p_10fps.mp4")

    ap = argparse.ArgumentParser(description="Детекция человека на видео + точки на карте по SRT")
    ap.add_argument(
        "--video",
        type=str,
        required=True,
        help="Имя/путь видео. Если имя, ищется в data/video",
    )
    ap.add_argument(
        "--srt",
        type=str,
        default=None,
        help="Путь к SRT (опционально). Если не задан, используется/извлекается data/srt/<имя_видео>.SRT",
    )
    ap.add_argument("--model", type=Path, required=True, help="Путь к .pt модели")
    ap.add_argument(
        "--device",
        type=str,
        default="0",
        help="Устройство для YOLO: 0 (GPU), cpu, 0,1 ...",
    )
    ap.add_argument("--out-html", type=Path, default=default_out_html, help="Выходной HTML")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Папка результата. Если не задана, создается map_output/<video>_<timestamp>",
    )
    ap.add_argument(
        "--map-style",
        type=str,
        default="osm",
        choices=["osm", "satellite"],
        help="Подложка карты для HTML: osm или satellite",
    )
    ap.add_argument("--conf", type=float, default=0.5, help="Порог confidence")
    ap.add_argument("--class-id", type=int, default=0, help="ID класса человека в модели")
    ap.add_argument("--min-step-m", type=float, default=0.35, help="Упрощение траектории")
    ap.add_argument("--max-frames", type=int, default=0, help="Ограничить кадры для теста (0 = все)")
    ap.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Трекер YOLO (bytetrack.yaml/botsort.yaml)")
    ap.add_argument(
        "--min-track-hits",
        type=int,
        default=20,
        help="Минимум кадров в треке, чтобы считать человека валидным (уменьшает шум/дубли)",
    )
    ap.add_argument(
        "--min-track-sec",
        type=float,
        default=0.8,
        help="Минимальная длительность трека (сек), чтобы отсечь короткие ложные срабатывания",
    )
    ap.add_argument(
        "--merge-gap-sec",
        type=float,
        default=2.0,
        help="Склейка ID: макс. пауза между фрагментами одного человека (сек)",
    )
    ap.add_argument(
        "--merge-dist-m",
        type=float,
        default=12.0,
        help="Склейка ID: макс. дистанция между фрагментами одного человека (м)",
    )
    ap.add_argument(
        "--reid-location-dist-m",
        type=float,
        default=14.0,
        help="Доп. ре-идентификация по геозоне (м), чтобы не дублировать того же человека при возврате дрона",
    )
    ap.add_argument(
        "--no-location-reid",
        action="store_true",
        help="Отключить дополнительную склейку по геозоне",
    )
    ap.add_argument(
        "--no-screenshots",
        action="store_true",
        help="Не сохранять скриншоты кадров с детекциями",
    )
    ap.add_argument(
        "--screenshots-dir",
        type=Path,
        default=default_shots_dir,
        help="Папка для скриншотов детекций",
    )
    ap.add_argument(
        "--out-video",
        type=Path,
        default=default_out_video,
        help="Выходное видео с боксами трекера",
    )
    ap.add_argument(
        "--no-video",
        action="store_true",
        help="Не сохранять видео с боксами",
    )
    ap.add_argument(
        "--out-png",
        type=Path,
        default=default_out_png,
        help="Выходной PNG карты с точками детекций",
    )
    ap.add_argument(
        "--no-png",
        action="store_true",
        help="Не сохранять PNG карты",
    )
    ap.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Как часто печатать прогресс по кадрам (в кадрах)",
    )
    ap.add_argument(
        "--normalize-1080p-10fps",
        action="store_true",
        help="Перед распознаванием привести видео к 1920x1080 и 10 FPS через ffmpeg",
    )
    ap.add_argument(
        "--normalize-1080p",
        action="store_true",
        help="Перед распознаванием привести видео к 1920x1080 (FPS сохранить исходный)",
    )
    ap.add_argument(
        "--normalized-video",
        type=Path,
        default=default_norm_video,
        help="Куда сохранить нормализованное видео (если включен --normalize-1080p-10fps)",
    )
    args = ap.parse_args()

    video_path, srt_path = resolve_video_and_srt(args.video, args.srt)
    if not args.model.is_file():
        raise SystemExit(f"Модель не найдена: {args.model}")

    if args.out_dir is None:
        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = Path("map_output") / f"{video_path.stem}_{run_stamp}"
    else:
        run_dir = args.out_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.out_html == default_out_html:
        args.out_html = run_dir / "detections_map.html"
    if args.out_video == default_out_video:
        args.out_video = run_dir / "detections_annotated.mp4"
    if args.out_png == default_out_png:
        args.out_png = run_dir / "detections_map.png"
    if args.screenshots_dir == default_shots_dir:
        args.screenshots_dir = run_dir / "detection_screenshots"
    if args.normalized_video == default_norm_video:
        args.normalized_video = run_dir / "normalized_1080p_10fps.mp4"

    try:
        import cv2
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit(
            "Нужны пакеты ultralytics, opencv-python и torch. "
            "Установите в активном окружении: pip install ultralytics opencv-python torch"
        ) from e

    def draw_person_boxes(frame, boxes) -> object:
        out = frame.copy()
        if boxes is None or len(boxes) == 0:
            return out
        color = (0, 0, 255)  # BGR, red
        confs = boxes.conf.tolist() if boxes.conf is not None else [0.0] * len(boxes)
        for idx, xyxy in enumerate(boxes.xyxy.tolist()):
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            label = f"human {float(confs[idx]):.2f}"
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            by1 = max(0, y1 - th - 8)
            by2 = max(0, y1)
            bx2 = x1 + tw + 8
            cv2.rectangle(out, (x1, by1), (bx2, by2), color, -1)
            cv2.putText(
                out,
                label,
                (x1 + 4, by2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return out

    if args.normalize_1080p and args.normalize_1080p_10fps:
        raise SystemExit("Выберите только один режим: --normalize-1080p ИЛИ --normalize-1080p-10fps")

    video_for_infer = args.video
    video_for_infer = video_path
    if args.normalize_1080p_10fps or args.normalize_1080p:
        try:
            args.normalized_video.parent.mkdir(parents=True, exist_ok=True)
            if args.normalize_1080p_10fps:
                print("Нормализация видео: 1920x1080 @ 10 FPS ...")
            else:
                print("Нормализация видео: 1920x1080 (FPS без изменений) ...")
            normalize_video_ffmpeg(
                src_video=video_path,
                dst_video=args.normalized_video,
                target_w=1920,
                target_h=1080,
            )
            if args.normalize_1080p_10fps:
                # second pass: reduce FPS to 10
                tmp_1080 = args.normalized_video
                args.normalized_video = args.normalized_video.with_stem(args.normalized_video.stem + "_10fps")
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(tmp_1080),
                    "-vf",
                    "fps=10",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    str(args.normalized_video),
                ]
                subprocess.run(cmd, check=True, capture_output=False)
            video_for_infer = args.normalized_video
            print(f"Нормализованное видео: {video_for_infer.resolve()}")
        except FileNotFoundError:
            raise SystemExit("ffmpeg не найден. Установите ffmpeg или запускайте без --normalize-1080p-10fps")
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"Ошибка ffmpeg при нормализации видео (код {e.returncode})")

    track_raw = parse_dji_srt(srt_path)
    if len(track_raw) < 2:
        raise SystemExit("В SRT недостаточно GPS-точек.")
    track = thin_points(track_raw, args.min_step_m)

    cap = cv2.VideoCapture(str(video_for_infer))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 0:
        raise SystemExit("Не удалось прочитать FPS видео.")

    model = YOLO(str(args.model))
    results = model.track(
        source=str(video_for_infer),
        conf=args.conf,
        classes=[args.class_id],
        stream=True,
        verbose=False,
        persist=True,
        tracker=args.tracker,
        device=args.device,
    )

    save_screenshots = not args.no_screenshots
    tracks: dict[int, dict[str, float | int | str | object]] = {}
    screenshot_paths: set[str] = set()
    video_writer = None
    t_start_proc = time.time()
    for i, r in enumerate(results):
        if args.max_frames > 0 and i >= args.max_frames:
            break
        if args.progress_every > 0 and (i == 0 or i % args.progress_every == 0):
            if total_frames > 0:
                denom = min(total_frames, args.max_frames) if args.max_frames > 0 else total_frames
                pct = min(100.0, (i / max(denom, 1)) * 100.0)
                elapsed = max(1e-6, time.time() - t_start_proc)
                if i > 0:
                    sec_per_frame = elapsed / i
                    eta_s = max(0.0, (denom - i) * sec_per_frame)
                    eta_m, eta_ss = divmod(int(eta_s), 60)
                    eta_h, eta_m = divmod(eta_m, 60)
                    eta_txt = f"{eta_h:02d}:{eta_m:02d}:{eta_ss:02d}"
                else:
                    eta_txt = "--:--:--"
                print(f"Прогресс: {pct:.1f}% (кадр {i}/{denom}), ETA {eta_txt}")
            else:
                print(f"Прогресс: кадр {i}")
        base_frame = r.orig_img if r.orig_img is not None else r.plot(labels=False)
        frame_plot = draw_person_boxes(base_frame, r.boxes)
        if not args.no_video:
            if video_writer is None:
                h, w = frame_plot.shape[:2]
                args.out_video.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(str(args.out_video), fourcc, fps, (w, h))
            video_writer.write(frame_plot)
        if r.boxes is None or len(r.boxes) == 0:
            continue
        t_sec = i / fps
        pos = interpolate_position_at_time(track_raw, t_sec)
        if pos is None:
            continue
        lon, lat, _alt = pos
        ids = r.boxes.id
        if ids is None:
            continue
        confs = r.boxes.conf.tolist()
        for det_i, track_id_raw in enumerate(ids.tolist()):
            track_id = int(track_id_raw)
            conf = float(confs[det_i])
            ev = tracks.get(track_id)
            if ev is None:
                ev = {
                    "id": track_id,
                    "lat": lat,
                    "lon": lon,
                    "t_start": t_sec,
                    "t_end": t_sec,
                    "conf": conf,
                    "hits": 1,
                    "shot": "",
                    "best_frame_img": None,
                }
                tracks[track_id] = ev
            else:
                hits = int(ev["hits"])
                ev["lat"] = (float(ev["lat"]) * hits + lat) / (hits + 1)
                ev["lon"] = (float(ev["lon"]) * hits + lon) / (hits + 1)
                ev["t_end"] = t_sec
                ev["hits"] = hits + 1
                if conf > float(ev["conf"]):
                    ev["conf"] = conf

            if save_screenshots:
                # Запоминаем ЛУЧШИЙ полный кадр трека (с отрисованными боксами), пишем на диск один раз в конце.
                if ev["best_frame_img"] is None or conf >= float(ev["conf"]):
                    ev["best_frame_img"] = frame_plot

    detections: list[dict[str, float | int | str | object]] = []
    if save_screenshots:
        args.screenshots_dir.mkdir(parents=True, exist_ok=True)
    for k in sorted(tracks.keys()):
        ev = tracks[k]
        hits = int(ev["hits"])
        if hits < args.min_track_hits:
            continue
        duration_sec = max(0.0, float(ev["t_end"]) - float(ev["t_start"]))
        if duration_sec < args.min_track_sec:
            continue
        detections.append(
            {
                "id": int(ev["id"]),
                "lat": float(ev["lat"]),
                "lon": float(ev["lon"]),
                "t_start": float(ev["t_start"]),
                "t_end": float(ev["t_end"]),
                "conf": float(ev["conf"]),
                "hits": hits,
                "shot": "",
                "best_frame_img": ev.get("best_frame_img"),
            }
        )
    detections = merge_fragmented_tracks(
        detections,
        max_gap_sec=args.merge_gap_sec,
        max_dist_m=args.merge_dist_m,
    )
    if not args.no_location_reid and args.reid_location_dist_m > 0:
        detections = merge_by_location_reid(
            detections,
            max_dist_m=args.reid_location_dist_m,
        )

    # Финальная перенумерация: пользователь видит только последовательные ID 1..N.
    detections = sorted(detections, key=lambda d: float(d["t_start"]))
    for idx, d in enumerate(detections, start=1):
        d["id"] = idx

    if save_screenshots:
        for d in detections:
            d["shot"] = ""
            frame_img = d.get("best_frame_img")
            if frame_img is None:
                continue
            shot_path = args.screenshots_dir / f"person_{int(d['id']):04d}.jpg"
            if cv2.imwrite(str(shot_path), frame_img):  # type: ignore[arg-type]
                d["shot"] = shot_path.name
                screenshot_paths.add(str(shot_path))
        for d in detections:
            d.pop("best_frame_img", None)
    else:
        for d in detections:
            d.pop("best_frame_img", None)

    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    title = f"Траектория + детекции ({video_for_infer.name}, conf>={args.conf})"
    html = build_map_html(track, detections, title, map_style=args.map_style)
    args.out_html.write_text(html, encoding="utf-8")
    if not args.no_png:
        try:
            save_map_png(track, detections, args.out_png, map_style=args.map_style)
        except Exception as e:
            print(f"PNG карты не сохранен ({type(e).__name__}: {e})")

    if video_writer is not None:
        video_writer.release()

    print(f"FPS: {fps:.3f}")
    print(f"YOLO device: {args.device}")
    if args.device != "cpu" and torch.cuda.is_available():
        try:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass
    if total_frames > 0:
        denom = min(total_frames, args.max_frames) if args.max_frames > 0 else total_frames
        print(f"Прогресс: 100.0% (кадр {denom}/{denom})")
    print(f"Событий (уникальных людей) на карте: {len(detections)}")
    print(f"HTML: {args.out_html.resolve()}")
    if not args.no_video:
        print(f"Видео: {args.out_video.resolve()}")
    if not args.no_png:
        print(f"PNG карты: {args.out_png.resolve()}")
    if save_screenshots:
        print(f"Скриншотов сохранено: {len(screenshot_paths)}")
        print(f"Папка скриншотов: {args.screenshots_dir.resolve()}")


if __name__ == "__main__":
    main()

