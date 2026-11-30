"""Local browser tool for preparing DIC / Red / Green / Merge figure rows."""

from __future__ import annotations

import argparse
import io
import json
import re
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from merge_tiff_picture import load_panel_channel, suggest_green_shift

CHANNELS = ("dic", "red", "green")
PANELS = (*CHANNELS, "merge")
DEFAULT_TONE = [0, 100]
CHANNEL_PATTERN = re.compile(r"^(.+)-(dic|red|green)(?:[-_ ]?\d+|\(\d+\))?$", re.IGNORECASE)


def discover(root: Path) -> dict[str, dict[str, list[Path]]]:
    groups: dict[str, dict[str, list[Path]]] = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".tif", ".tiff") or not path.is_file():
            continue
        if path.parent.name == "fig" and path.stem.startswith("panel-"):
            continue
        match = CHANNEL_PATTERN.match(path.stem)
        if match:
            prefix, channel = match.group(1), match.group(2).lower()
            key = (path.parent / prefix).relative_to(root).as_posix()
            groups.setdefault(key, {}).setdefault(channel, []).append(path)
    return groups


def serialize_groups(groups: dict[str, dict[str, list[Path]]], root: Path) -> dict:
    return {
        key: {
            ch: [p.relative_to(root).as_posix() for ch in (ch,) for p in files.get(ch, [])]
            for ch in CHANNELS
        }
        for key, files in groups.items()
    }


def resolve_channel_path(groups: dict[str, dict[str, list[Path]]], group: str, channel: str, index: int = 0) -> Path:
    files = groups[group].get(channel, [])
    if not files:
        raise ValueError(f"{channel.upper()} の画像がありません。")
    if not 0 <= index < len(files):
        index = 0
    return files[index]


@lru_cache(maxsize=9)
def read_channel(path: Path, channel: str, modified: int, size: int) -> np.ndarray:
    return load_panel_channel(path, channel)


@lru_cache(maxsize=9)
def detect_scale_bar_10um_px(path: Path, modified: int, size: int) -> int | None:
    try:
        with Image.open(path) as img:
            tags = getattr(img, "tag_v2", {}) or {}
            x_res = float(tags.get(282, 0.0) or 0.0)
            res_unit = int(tags.get(296, 1) or 1)
            text_parts = [str(v) for v in tags.values() if isinstance(v, str)]
            desc = "\n".join(text_parts)
    except Exception:
        desc, x_res, res_unit = "", 0.0, 1

    if desc:
        ome = re.search(r'PhysicalSizeX\s*=\s*["\']([0-9.eE+-]+)["\']', desc, re.IGNORECASE)
        if ome:
            um_per_px = float(ome.group(1))
            unit_m = re.search(r'PhysicalSizeXUnit\s*=\s*["\']([^"\']+)["\']', desc, re.IGNORECASE)
            unit = (unit_m.group(1) if unit_m else "um").lower()
            if unit == "nm":
                um_per_px /= 1000.0
            elif unit == "mm":
                um_per_px *= 1000.0
            elif unit == "m":
                um_per_px *= 1e6
            if 0.005 < um_per_px < 10.0:
                return max(1, int(10.0 / um_per_px + 0.5))

        ij_unit = re.search(r"\bunit\s*=\s*([^\r\n]+)", desc, re.IGNORECASE)
        if ij_unit and x_res > 0:
            u = ij_unit.group(1).strip().lower()
            if u in ("um", "µm", "\u00b5m", "micron", "microns") or "00b5m" in u:
                px = int(10.0 * x_res + 0.5)
                if 2 <= px <= 2000:
                    return px
            elif u == "nm":
                px = int(10000.0 * x_res + 0.5)
                if 2 <= px <= 2000:
                    return px

        cal = re.search(
            r"(?:MicrometerPerPixel|um/pixel|µm/pixel|um/px|µm/px|spatial-calibration-x|PixelSizeX|dCalibration)\s*[:=]\s*[\"']?([0-9.eE+-]+)",
            desc,
            re.IGNORECASE,
        )
        if cal:
            um_per_px = float(cal.group(1))
            if 0.005 < um_per_px < 10.0:
                return max(1, int(10.0 / um_per_px + 0.5))

        meter = re.search(r"MeterPerPixel\s*[:=]\s*[\"']?([0-9.eE+-]+)", desc, re.IGNORECASE)
        if meter:
            um_per_px = float(meter.group(1)) * 1e6
            if 0.005 < um_per_px < 10.0:
                return max(1, int(10.0 / um_per_px + 0.5))

    if res_unit == 3 and x_res >= 2000:
        px = int(x_res / 1000.0 + 0.5)
        if 2 <= px <= 2000:
            return px
    elif res_unit == 2 and x_res >= 5080:
        px = int(10.0 * x_res / 25400.0 + 0.5)
        if 2 <= px <= 2000:
            return px
    elif res_unit == 1 and 0.2 <= x_res <= 200:
        px = int(10.0 * x_res + 0.5)
        if 2 <= px <= 2000:
            return px

    arr = read_channel(path, "dic", modified, size)
    h, w = arr.shape
    min_w, max_w = 12, w // 3
    if max_w < min_w or h < 20:
        return None
    y_start = int(h * 0.78)
    for is_white in (True, False):
        mask = arr[y_start:] >= 0.98 if is_white else arr[y_start:] <= 0.01
        active: dict[tuple[int, int], int] = {}
        best_width = None
        best_score = 0
        for row in mask:
            padded = np.concatenate([[False], row, [False]])
            starts = np.flatnonzero(padded[1:] & ~padded[:-1])
            ends = np.flatnonzero(~padded[1:] & padded[:-1])
            current_runs = set()
            for x0, x1 in zip(starts, ends):
                run_w = int(x1 - x0)
                if min_w <= run_w <= max_w and x0 > 2 and x1 < w - 2:
                    key = (int(x0), run_w)
                    current_runs.add(key)
                    active[key] = active.get(key, 0) + 1
            for key in list(active):
                if key not in current_runs:
                    run_h = active.pop(key)
                    if 2 <= run_h <= 24:
                        score = run_h * key[1]
                        if score > best_score:
                            best_score = score
                            best_width = key[1]
        if best_width:
            return best_width
    return None


def load_channels(paths: dict) -> dict:
    channels = {}
    for name, path in paths.items():
        stat = path.stat()
        channels[name] = read_channel(path, name, stat.st_mtime_ns, stat.st_size)
    return channels


def integer_list(values, count: int) -> list[int]:
    if not isinstance(values, list) or len(values) != count or any(type(v) is not int for v in values):
        raise ValueError("整数の設定値が必要です。")
    return values


def display_pixels(arr: np.ndarray, levels: list[int]) -> np.ndarray:
    low, high = integer_list(levels, 2)
    if not 0 <= low < high <= 1000:
        raise ValueError("表示範囲は 0 ≤ Black < White ≤ 1000 です。")
    return np.rint(np.clip((arr * 1000 - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def adjust_tone(pixels: np.ndarray, tone: list[int]) -> np.ndarray:
    brightness, contrast = integer_list(tone, 2)
    if not -100 <= brightness <= 100 or not 0 <= contrast <= 200:
        raise ValueError("明るさは -100〜100、コントラストは 0〜200% です。")
    # Contrast is centered at 127.5. Match the integer rounding in the editor.
    values = np.arange(256, dtype=np.int32)
    lut = ((2 * values - 255) * contrast + 25500 + 200 * brightness + 100) // 200
    return np.clip(lut, 0, 255).astype(np.uint8)[pixels]


def scale_bar_rect(width: int, height: int, bar_px: int) -> tuple[int, int, int, int]:
    bar_width = min(bar_px, max(1, width - 2))
    bar_height = max(2, int(height * 0.025 + 0.5))
    raw_margin = max(4, int(min(width, height) * 0.06 + 0.5))
    margin_x = min(raw_margin, (width - bar_width) // 2)
    margin_y = min(raw_margin, (height - bar_height) // 2)
    x = max(0, width - max(0, margin_x) - bar_width)
    y = max(0, height - max(0, margin_y) - bar_height)
    return x, y, bar_width, bar_height


def render_panel(channels: dict, recipe: dict) -> Image.Image:
    x, y, width, height = integer_list(recipe["roi"], 4)
    if width <= 0 or height <= 0:
        raise ValueError("切り抜き枠の幅と高さは正の整数にしてください。")
    crops = {}
    for name in CHANNELS:
        dx, dy = (0, 0) if name == "dic" else integer_list(recipe["offsets"][name], 2)
        sx, sy = x - dx, y - dy
        arr = channels[name]
        h, w = arr.shape
        if sx < 0 or sy < 0 or sx + width > w or sy + height > h:
            raise ValueError(f"切り抜き枠が {name.upper()} の画像範囲外です。")
        crops[name] = display_pixels(arr[sy : sy + height, sx : sx + width], recipe["levels"][name])
    tones = recipe.get("tones", {})
    dic, red, green = (adjust_tone(crops[name], tones.get(name, DEFAULT_TONE)) for name in CHANNELS)
    merge_tone = tones.get("merge", DEFAULT_TONE)
    zero = np.zeros_like(dic)
    dic_tile = np.stack([dic, dic, dic], axis=-1)
    scale_bar = recipe.get("scale_bar")
    if isinstance(scale_bar, dict) and scale_bar.get("enabled"):
        bar_px = scale_bar.get("px")
        if type(bar_px) is not int or bar_px <= 0:
            raise ValueError("スケールバーの長さ（px）は正の整数で指定してください。")
        bx, by, bw, bh = scale_bar_rect(width, height, bar_px)
        dic_tile[by : by + bh, bx : bx + bw] = [255, 255, 0]
    tiles = [
        dic_tile,
        np.stack([red, zero, zero], axis=-1),
        np.stack([zero, green, zero], axis=-1),
        np.stack([adjust_tone(red, merge_tone), adjust_tone(green, merge_tone), zero], axis=-1),
    ]
    return Image.fromarray(np.concatenate(tiles, axis=1))


def validate_panel_name(value) -> str:
    if not isinstance(value, str):
        raise ValueError("保存名を入力してください。")
    name = value.strip()
    if not name:
        raise ValueError("保存名を入力してください。")
    if name in (".", "..") or name.endswith(".") or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name):
        raise ValueError("保存名に使えない文字が含まれています。")
    return name


def save_panel_files(panel: Image.Image, recipe: dict, fig_dir: Path, name: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    base = f"panel-{name}"
    panel.save(fig_dir / f"{base}.png", format="PNG")
    panel.save(fig_dir / f"{base}.tif", format="TIFF")
    (fig_dir / f"{base}.json").write_text(
        json.dumps(recipe, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def choose_folder(initial_dir: Path) -> Path | None:
    import tkinter as tk
    from tkinter import filedialog

    win = tk.Tk()
    win.withdraw()
    win.attributes("-topmost", True)
    try:
        selected = filedialog.askdirectory(
            parent=win,
            initialdir=str(initial_dir),
            title="TIFF フォルダを選択",
        )
    finally:
        win.destroy()
    return Path(selected).resolve() if selected else None


def handler_for(root: Path):
    current_root = root
    groups = discover(current_root)
    app_dir = Path(__file__).resolve().parent
    html = Path(__file__).with_suffix(".html").read_bytes()
    static_assets = {
        f"/{name}": ((app_dir / name).read_bytes(), content_type)
        for name, content_type in (
            ("tiff_panel_app.css", "text/css; charset=utf-8"),
            ("tiff_panel_app.js", "application/javascript; charset=utf-8"),
            ("tiff_panel_standalone.js", "application/javascript; charset=utf-8"),
        )
        if (app_dir / name).is_file()
    }

    class Handler(BaseHTTPRequestHandler):
        def reply(
            self,
            payload: bytes,
            content_type: str,
            status: int = 200,
            headers: dict[str, str] | None = None,
        ):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)

        def json(self, value, status: int = 200):
            self.reply(json.dumps(value, ensure_ascii=False).encode(), "application/json", status)

        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                if url.path in ("/", "/tiff_panel_app.html"):
                    self.reply(html, "text/html; charset=utf-8")
                elif url.path in static_assets:
                    payload, content_type = static_assets[url.path]
                    self.reply(payload, content_type)
                elif url.path == "/groups":
                    self.json({"folder": str(current_root), "groups": serialize_groups(groups, current_root)})
                elif url.path == "/image":
                    group, name = query["group"][0], query["channel"][0]
                    index = int(query.get("index", ["0"])[0])
                    path = resolve_channel_path(groups, group, name, index)
                    stat = path.stat()
                    arr = read_channel(path, name, stat.st_mtime_ns, stat.st_size)
                    scale_px = detect_scale_bar_10um_px(path, stat.st_mtime_ns, stat.st_size)
                    pixels = display_pixels(arr, [int(query["low"][0]), int(query["high"][0])])
                    output = io.BytesIO()
                    Image.fromarray(pixels).save(output, format="PNG")
                    extra_headers = {"X-Scale-Bar-10um-Px": str(scale_px)} if scale_px else None
                    self.reply(output.getvalue(), "image/png", headers=extra_headers)
                elif url.path == "/suggest":
                    group = query["group"][0]
                    red_idx = int(query.get("red", ["0"])[0])
                    green_idx = int(query.get("green", ["0"])[0])
                    data = load_channels({
                        "red": resolve_channel_path(groups, group, "red", red_idx),
                        "green": resolve_channel_path(groups, group, "green", green_idx),
                    })
                    dx, dy, score = suggest_green_shift(data["red"], data["green"])
                    self.json({"shift": [dx, dy], "score": score})
                else:
                    self.json({"error": "ページが見つかりません。"}, 404)
            except (KeyError, ValueError, OSError) as exc:
                self.json({"error": str(exc)}, 400)

        def do_POST(self):
            nonlocal current_root, groups
            if self.path == "/folder":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length)) if 0 < length <= 32768 else {}
                    folder_str = body.get("folder") if isinstance(body, dict) else None
                    if folder_str:
                        selected = Path(folder_str).expanduser().resolve()
                        if not selected.is_dir():
                            raise ValueError(f"フォルダが見つかりません: {selected}")
                    else:
                        selected = choose_folder(current_root)
                    if selected is None:
                        self.json({"cancelled": True, "folder": str(current_root), "groups": serialize_groups(groups, current_root)})
                        return
                    current_root = selected
                    groups = discover(current_root)
                    self.json({"cancelled": False, "folder": str(current_root), "groups": serialize_groups(groups, current_root)})
                except (ValueError, TypeError, OSError) as exc:
                    self.json({"error": str(exc)}, 400)
                return
            if self.path != "/export":
                self.json({"error": "ページが見つかりません。"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32768:
                    raise ValueError("設定データのサイズが不正です。")
                request = json.loads(self.rfile.read(length))
                group = request["group"]
                selected = request.get("selected", {})
                if not isinstance(selected, dict):
                    selected = {}
                paths = {
                    ch: resolve_channel_path(groups, group, ch, int(selected.get(ch, 0)))
                    for ch in CHANNELS
                }
                name = validate_panel_name(request.get("name"))
                tones = request.get("tones", {})
                if not isinstance(tones, dict):
                    raise ValueError("明るさ・コントラストの設定が不正です。")
                scale_bar = request.get("scale_bar")
                if not isinstance(scale_bar, dict):
                    scale_bar = {"enabled": False, "px": 50}
                recipe = {
                    "version": 2,
                    "group": group,
                    "name": name,
                    "sources": {ch: path.relative_to(current_root).as_posix() for ch, path in paths.items()},
                    "roi": request["roi"],
                    "offsets": request["offsets"],
                    "levels": request["levels"],
                    "tones": {ch: tones.get(ch, DEFAULT_TONE) for ch in PANELS},
                    "scale_bar": {
                        "enabled": bool(scale_bar.get("enabled")),
                        "px": scale_bar.get("px", 50),
                    },
                }
                panel = render_panel(load_channels(paths), recipe)
                fig_dir = paths["dic"].parent / "fig"
                save_panel_files(panel, recipe, fig_dir, name)
                saved_prefix = (fig_dir / f"panel-{name}").relative_to(current_root).as_posix()
                self.json({"saved": saved_prefix})
            except (KeyError, ValueError, TypeError, OSError) as exc:
                self.json({"error": str(exc)}, 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("."), help="TIFFフォルダ。サブフォルダも検索します。")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    root = args.folder.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"フォルダが見つかりません: {root}")
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(root)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"{url} をブラウザで開いてください。終了: Ctrl+C", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
