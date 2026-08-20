import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

API = "https://api-takumi-static.mihoyo.com/common/blackboard/bh3_wiki/v1/content/info?app_sn=bh3_wiki&content_id=2709"
OUT = Path("bh3_2709_dataset")
RAW = OUT / "raw"
WAV = OUT / "wav32k_mono"
AUDIO_EXTS = (".wav", ".mp3", ".ogg", ".m4a", ".aac", ".flac", ".opus")
TEXT_KEYS = ("text", "content", "desc", "description", "title", "name", "voice_text", "sentence", "dialog", "caption")
URL_KEYS = ("url", "src", "audio", "voice", "file", "media", "resource")


def request_bytes(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/151 Safari/537.36",
            "Accept": "*/*",
            "Referer": "https://baike.mihoyo.com/",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def clean_text(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s or "")
    s = s.replace("\r", " ").replace("\n", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def looks_audio_url(s: str) -> bool:
    if not isinstance(s, str) or not s.startswith(("http://", "https://")):
        return False
    path = urllib.parse.urlparse(s).path.lower()
    return path.endswith(AUDIO_EXTS)


def nearby_text(d: dict) -> str:
    candidates = []
    for k, v in d.items():
        lk = str(k).lower()
        if isinstance(v, str) and any(t in lk for t in TEXT_KEYS):
            t = clean_text(v)
            if 1 <= len(t) <= 300 and not t.startswith("http"):
                candidates.append(t)
    if not candidates:
        for v in d.values():
            if isinstance(v, str):
                t = clean_text(v)
                if 2 <= len(t) <= 120 and not t.startswith("http") and not looks_audio_url(t):
                    candidates.append(t)
    if not candidates:
        return ""
    # Prefer Chinese dialogue-like strings rather than labels/IDs.
    candidates.sort(key=lambda x: (0 if re.search(r"[\u4e00-\u9fff]", x) else 1, -len(x)))
    return candidates[0]


def walk(obj, path="root", parent_text=""):
    found = []
    if isinstance(obj, dict):
        local_text = nearby_text(obj) or parent_text
        for k, v in obj.items():
            p = f"{path}.{k}"
            if isinstance(v, str) and looks_audio_url(v):
                found.append({"url": v, "text": local_text, "json_path": p})
            else:
                found.extend(walk(v, p, local_text))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(walk(v, f"{path}[{i}]", parent_text))
    elif isinstance(obj, str):
        # Some APIs embed JSON/HTML strings. Pull direct audio URLs out as fallback.
        for m in re.findall(r'https?://[^\"\'<>\\\s]+', obj):
            if looks_audio_url(m):
                found.append({"url": m, "text": parent_text, "json_path": path})
    return found


def unique(items):
    out, seen = [], set()
    for x in items:
        u = x["url"].replace("\\/", "/")
        if u not in seen:
            seen.add(u)
            x["url"] = u
            out.append(x)
    return out


def ffmpeg_convert(src: Path, dst: Path):
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-ac", "1", "-ar", "32000", "-c:a", "pcm_s16le", str(dst)
    ], check=True)


def duration(path: Path):
    try:
        p = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path)
        ], capture_output=True, text=True, check=True)
        return round(float(p.stdout.strip()), 3)
    except Exception:
        return None


def main():
    OUT.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    WAV.mkdir(exist_ok=True)

    raw = request_bytes(API)
    (OUT / "api_response.json").write_bytes(raw)
    data = json.loads(raw.decode("utf-8"))

    items = unique(walk(data))
    (OUT / "discovered_audio.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Discovered {len(items)} unique audio URLs")

    rows = []
    list_lines = []
    failures = []

    for idx, item in enumerate(items, 1):
        url = item["url"]
        text = clean_text(item.get("text", ""))
        parsed = urllib.parse.urlparse(url)
        ext = Path(parsed.path).suffix.lower()
        if ext not in AUDIO_EXTS:
            ext = ".bin"
        token = hashlib.sha1(url.encode()).hexdigest()[:10]
        raw_name = f"{idx:04d}_{token}{ext}"
        wav_name = f"{idx:04d}_{token}.wav"
        raw_path = RAW / raw_name
        wav_path = WAV / wav_name
        try:
            raw_path.write_bytes(request_bytes(url))
            ffmpeg_convert(raw_path, wav_path)
            dur = duration(wav_path)
            rows.append({
                "index": idx,
                "wav": str(wav_path).replace("\\", "/"),
                "duration_sec": dur,
                "text": text,
                "source_url": url,
                "json_path": item.get("json_path", ""),
            })
            if text:
                list_lines.append(f"{wav_path.as_posix()}|月下誓约|zh|{text}")
            print(f"[{idx}/{len(items)}] OK {wav_name} {dur}s {text[:40]}")
        except Exception as e:
            failures.append({"url": url, "error": repr(e), "text": text})
            print(f"[{idx}/{len(items)}] FAIL {url}: {e}", file=sys.stderr)

    with open(OUT / "metadata.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["index", "wav", "duration_sec", "text", "source_url", "json_path"])
        w.writeheader(); w.writerows(rows)
    (OUT / "metadata.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "gpt_sovits.list").write_text("\n".join(list_lines) + ("\n" if list_lines else ""), encoding="utf-8")
    (OUT / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")

    total_dur = sum((r["duration_sec"] or 0) for r in rows)
    summary = {
        "api": API,
        "discovered_audio_urls": len(items),
        "downloaded_and_converted": len(rows),
        "with_transcript": len(list_lines),
        "failed": len(failures),
        "total_duration_sec": round(total_dur, 3),
        "total_duration_min": round(total_dur / 60, 3),
        "format": "WAV PCM s16le, mono, 32000 Hz",
        "gpt_sovits_format": "vocal_path|speaker_name|language|text",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    zip_path = Path("bh3_wiki_2709_gpt_sovits.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob("*"):
            if p.is_file():
                z.write(p, p.as_posix())
    print(f"Created {zip_path} ({zip_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
