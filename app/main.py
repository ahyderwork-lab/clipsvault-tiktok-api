"""Stateless US-region TikTok extractor & streaming download API for ClipsVault (Vercel Python)."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
from typing import Any
from urllib.parse import quote, urlparse

import httpx
import yt_dlp
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from yt_dlp.networking.common import Request as YdlRequest

STANDARD_BUCKETS = [2160, 1440, 1080, 720, 540, 480, 360, 240, 144]

try:
    from yt_dlp.networking.impersonate import ImpersonateTarget
    _IMPERSONATE_CHROME = ImpersonateTarget.from_str("chrome")
except Exception:
    _IMPERSONATE_CHROME = None

app = FastAPI(title="ClipsVault TikTok US API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)


def _is_safe_public_url(url: str, *, require_tiktok: bool = False) -> tuple[bool, str]:
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False, "Invalid URL format."
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False, "Please provide a valid http(s) URL."

    host = parsed.hostname.lower().rstrip(".")
    if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith((".local", ".internal")):
        return False, "Private addresses are not allowed."

    if require_tiktok:
        if not (host == "tiktok.com" or host.endswith(".tiktok.com")):
            return False, "Only public TikTok URLs are supported on this endpoint."

    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip_obj = ipaddress.ip_address(info[4][0])
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast:
                return False, "Private network targets are not allowed."
    except Exception:
        pass

    return True, ""


def _sanitize_filename(name: str, max_length: int = 70) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        return "ClipsVault_TikTok"
    return cleaned[:max_length].strip(" .") or "ClipsVault_TikTok"


def _format_duration(seconds: float | int | None) -> str:
    if seconds is None:
        return ""
    total = int(round(float(seconds)))
    if total <= 0:
        return ""
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs}:{mins:02d}:{secs:02d}" if hrs else f"{mins}:{secs:02d}"


def _format_filesize(size_bytes: int | float | None) -> str:
    if not size_bytes or size_bytes <= 0:
        return "Auto"
    val = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024 or unit == "GB":
            return f"{val:.1f} {unit}" if unit in {"MB", "GB"} else f"{int(round(val))} {unit}"
        val /= 1024.0
    return "Auto"


def _quality_tier(height: int) -> tuple[str, str]:
    if height >= 2160:
        return "2160p", "4K Ultra HD"
    if height >= 1440:
        return "1440p", "2K Quad HD"
    if height >= 1080:
        return "1080p", "Full HD"
    if height >= 720:
        return "720p", "HD"
    if height >= 540:
        return "540p", "High Quality"
    if height >= 480:
        return "480p", "Standard"
    return f"{height}p", "Data Saver"


def _normalize_bucket(short_side: int) -> int:
    if short_side <= 0:
        return 0
    for std in STANDARD_BUCKETS:
        if abs(short_side - std) <= 24:
            return std
    return int(round(short_side / 10.0) * 10)


def _is_watermarked(fmt: dict[str, Any]) -> bool:
    fid = str(fmt.get("format_id") or "").lower()
    note = str(fmt.get("format_note") or "").lower()
    fdesc = str(fmt.get("format") or "").lower()
    combined = f"{fid} {note} {fdesc}"
    if any(m in combined for m in ("no watermark", "no_watermark", "nowatermark", "without watermark")):
        return False
    if "watermark" in combined or fid == "download" or fid.startswith("download_") or "download_addr" in combined:
        return True
    return False


def _estimate_size(fmt: dict[str, Any], duration: float | None) -> int:
    size = fmt.get("filesize") or fmt.get("filesize_approx")
    if size and size > 0:
        return int(size)
    tbr = fmt.get("tbr") or fmt.get("vbr") or fmt.get("abr")
    if tbr and duration and duration > 0:
        return int((float(tbr) * 1000.0 / 8.0) * float(duration))
    return 0


def _codec_score(vcodec: str) -> int:
    vc = (vcodec or "").lower()
    if vc.startswith("avc") or "h264" in vc or "x264" in vc:
        return 120
    if not vc:
        return 90
    if vc.startswith("hev") or vc.startswith("hvc") or "h265" in vc or "bytevc1" in vc:
        return 30
    return 15


def _extract_hashtags(text: str, extra_tags: list[str] | None = None) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in re.findall(r"#([\w\u0080-\uffff]+)", text or ""):
        tag = f"#{raw}"
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            result.append(tag)
    for t in extra_tags or []:
        t_clean = str(t or "").strip().lstrip("#")
        if t_clean:
            tag = f"#{t_clean}"
            if tag.lower() not in seen:
                seen.add(tag.lower())
                result.append(tag)
    return result[:30]


def _format_upload_date(raw_date: str | None) -> str:
    if not raw_date or len(raw_date) != 8 or not raw_date.isdigit():
        return ""
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    idx = int(raw_date[4:6]) - 1
    if 0 <= idx < 12:
        return f"{months[idx]} {int(raw_date[6:8])}, {raw_date[:4]}"
    return raw_date


def _ydl_opts() -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 20,
        "retries": 2,
        "extractor_retries": 2,
        "source_address": "0.0.0.0",
    }
    if _IMPERSONATE_CHROME is not None:
        opts["impersonate"] = _IMPERSONATE_CHROME
    return opts


def _extract_tiktok_info(url: str) -> tuple[dict[str, Any], str]:
    """Run yt-dlp on a TikTok URL and also capture any session Cookie string."""
    with yt_dlp.YoutubeDL(_ydl_opts()) as ydl:
        info = ydl.extract_info(url, download=False)
        if not info:
            raise ValueError("Could not extract TikTok video metadata.")
        cookie_pairs = [f"{c.name}={c.value}" for c in ydl.cookiejar if c.name and c.value]
        cookie_header = "; ".join(cookie_pairs)
        return info, cookie_header


def _analyze_tiktok(url: str, base_url: str) -> dict[str, Any]:
    info, _ = _extract_tiktok_info(url)
    if info.get("_type") == "playlist" and info.get("entries"):
        entries = [e for e in info["entries"] if e]
        if not entries:
            raise ValueError("No downloadable TikTok video found at this link.")
        info = entries[0]

    webpage_url = str(info.get("webpage_url") or url)
    raw_title = str(info.get("fulltitle") or info.get("title") or "").strip()
    raw_desc = str(info.get("description") or "").strip()
    full_caption = raw_desc or raw_title
    display_title = raw_title or (full_caption.splitlines()[0] if full_caption else "TikTok Video")
    if len(display_title) > 120:
        display_title = display_title[:117].rstrip() + "..."

    author = str(info.get("uploader") or info.get("creator") or info.get("channel") or "").strip()
    author_id = str(info.get("uploader_id") or "").strip()
    author_handle = f"@{author_id}" if (author_id and not author_id.startswith("@")) else author_id
    duration = info.get("duration")

    raw_formats: list[dict[str, Any]] = info.get("formats") or []
    video_candidates: list[dict[str, Any]] = []
    audio_candidates: list[dict[str, Any]] = []
    clean_found = False

    for fmt in raw_formats:
        ext = str(fmt.get("ext") or "").lower()
        vcodec = str(fmt.get("vcodec") or "").lower()
        acodec = str(fmt.get("acodec") or "").lower()
        f_url = str(fmt.get("url") or "")
        if not f_url.startswith(("http://", "https://")):
            continue
        if vcodec == "none" and acodec != "none":
            audio_candidates.append(fmt)
            continue
        if vcodec == "none" or ext in {"mhtml", "jpg", "jpeg", "png", "webp"}:
            continue
        w = int(fmt.get("width") or 0)
        h = int(fmt.get("height") or 0)
        if w <= 0 and h <= 0:
            continue
        is_wm = _is_watermarked(fmt)
        if not is_wm:
            clean_found = True
        video_candidates.append({**fmt, "_is_wm": is_wm})

    if clean_found:
        video_candidates = [f for f in video_candidates if not f["_is_wm"]]

    buckets: dict[int, dict[str, Any]] = {}
    for fmt in video_candidates:
        w = int(fmt.get("width") or 0)
        h = int(fmt.get("height") or 0)
        short_side = min(w, h) if (w > 0 and h > 0) else max(w, h)
        bucket = _normalize_bucket(short_side)
        if bucket <= 0:
            continue
        vcodec = str(fmt.get("vcodec") or "").lower()
        ext = str(fmt.get("ext") or "mp4").lower()
        fps = float(fmt.get("fps") or 0)
        tbr = float(fmt.get("tbr") or fmt.get("vbr") or 0)
        score = _codec_score(vcodec) + (25 if ext == "mp4" else 0) + min(tbr / 500.0, 20.0)
        est = _estimate_size(fmt, duration)

        existing = buckets.get(bucket)
        if existing is None or score > existing["_score"]:
            label, tier = _quality_tier(bucket)
            fid = str(fmt.get("format_id") or "best")
            stream_url = (
                f"{base_url}/api/tiktok/download?url={quote(webpage_url, safe='')}"
                f"&format_id={quote(fid, safe='')}&mode=video"
                f"&quality={quote(label, safe='')}&title={quote(display_title[:70], safe='')}"
            )
            buckets[bucket] = {
                "_score": score,
                "_bucket": bucket,
                "format_id": fid,
                "label": label,
                "resolution_label": label,
                "tier": tier,
                "width": w,
                "height": h,
                "dimensions": f"{w}×{h}" if (w > 0 and h > 0) else "",
                "fps": int(round(fps)) if fps > 0 else None,
                "ext": "mp4",
                "vcodec": vcodec.split(".")[0] if vcodec else "h264",
                "has_audio": True,
                "needs_merge": False,
                "filesize": est if est > 0 else None,
                "filesize_text": _format_filesize(est) if est > 0 else "Auto",
                "mode": "video",
                "direct_stream_url": stream_url,
            }

    qualities = [
        {k: v for k, v in item.items() if not k.startswith("_")}
        for item in sorted(buckets.values(), key=lambda x: x["_bucket"], reverse=True)
    ]
    if qualities:
        qualities[0]["recommended"] = True

    audio_option = None
    if audio_candidates:
        best_audio = max(audio_candidates, key=lambda a: (1 if str(a.get("ext") or "").lower() == "mp3" else 0, float(a.get("abr") or a.get("tbr") or 0)))
        a_ext = str(best_audio.get("ext") or "mp3").lower()
        if a_ext not in {"mp3", "m4a"}:
            a_ext = "mp3"
        a_fid = str(best_audio.get("format_id") or "audio")
        a_est = _estimate_size(best_audio, duration)
        audio_option = {
            "format_id": a_fid,
            "label": a_ext.upper(),
            "resolution_label": "Audio Only",
            "tier": "Original HQ Audio",
            "ext": a_ext,
            "has_audio": True,
            "needs_merge": False,
            "filesize": a_est if a_est > 0 else None,
            "filesize_text": _format_filesize(a_est) if a_est > 0 else "Auto",
            "mode": "audio",
            "direct_stream_url": (
                f"{base_url}/api/tiktok/download?url={quote(webpage_url, safe='')}"
                f"&format_id={quote(a_fid, safe='')}&mode=audio"
                f"&quality=Audio&title={quote(display_title[:70], safe='')}"
            ),
        }

    if not qualities and not audio_option:
        raise ValueError("No downloadable TikTok video formats were found for this link.")

    thumbs = info.get("thumbnails") or []
    best_thumb = str(info.get("thumbnail") or "")
    best_t_score = -1
    for t in thumbs:
        tu = str(t.get("url") or "")
        if tu.startswith(("http://", "https://")):
            sc = int(t.get("width") or 0) * int(t.get("height") or 0) + int(t.get("preference") or 0) * 1000
            if sc >= best_t_score:
                best_t_score = sc
                best_thumb = tu

    return {
        "url": webpage_url,
        "platform": "tiktok",
        "platform_name": "TikTok",
        "title": display_title,
        "raw_title": raw_title,
        "caption": full_caption,
        "hashtags": _extract_hashtags(full_caption + "\n" + raw_title, info.get("tags")),
        "author": author or author_handle or "TikTok Creator",
        "author_handle": author_handle,
        "duration": duration,
        "duration_text": _format_duration(duration),
        "upload_date": _format_upload_date(info.get("upload_date")),
        "view_count": info.get("view_count"),
        "like_count": info.get("like_count"),
        "comment_count": info.get("comment_count"),
        "thumbnail": best_thumb,
        "thumbnail_proxy": f"{base_url}/api/thumbnail?url={quote(best_thumb, safe='')}" if best_thumb else "",
        "watermark_free": clean_found,
        "qualities": qualities,
        "audio_option": audio_option,
    }


def _open_tiktok_stream(url: str, format_id: str, mode: str) -> tuple[yt_dlp.YoutubeDL, Any, str, str, int | None]:
    """Open an authenticated TikTok media stream using yt-dlp's own cookiejar & HTTP handler."""
    ydl = yt_dlp.YoutubeDL(_ydl_opts())
    try:
        info = ydl.extract_info(url, download=False)
        if not info:
            raise ValueError("Could not extract TikTok video metadata.")
        if info.get("_type") == "playlist" and info.get("entries"):
            info = next((e for e in info["entries"] if e), info)

        formats: list[dict[str, Any]] = info.get("formats") or []
        chosen: dict[str, Any] | None = None

        if format_id:
            for f in formats:
                if str(f.get("format_id")) == format_id and f.get("url"):
                    chosen = f
                    break

        if chosen is None and mode == "audio":
            audio_fmts = [f for f in formats if str(f.get("vcodec") or "").lower() == "none" and f.get("url")]
            if audio_fmts:
                chosen = max(audio_fmts, key=lambda a: (1 if str(a.get("ext") or "").lower() == "mp3" else 0, float(a.get("abr") or a.get("tbr") or 0)))

        if chosen is None:
            clean_vids = [
                f for f in formats
                if str(f.get("vcodec") or "").lower() != "none" and not _is_watermarked(f) and f.get("url")
            ]
            if clean_vids:
                chosen = max(
                    clean_vids,
                    key=lambda v: (
                        _codec_score(str(v.get("vcodec") or "")),
                        min(int(v.get("width") or 0), int(v.get("height") or 0)),
                        float(v.get("tbr") or 0),
                    ),
                )

        if chosen is None or not chosen.get("url"):
            raise ValueError("Requested TikTok stream is no longer available. Please retry.")

        headers = {str(k): str(v) for k, v in (chosen.get("http_headers") or {}).items()}
        headers.setdefault("Referer", "https://www.tiktok.com/")

        ext = str(chosen.get("ext") or ("mp3" if mode == "audio" else "mp4")).lower()
        if mode == "audio":
            media_type = "audio/mpeg" if ext == "mp3" else "audio/mp4"
        else:
            ext = "mp4"
            media_type = "video/mp4"

        # Try chosen format first, then sibling mirror formats if CDN returns 403/5xx
        candidates = [chosen]
        if mode == "video":
            for f in formats:
                if f is not chosen and f.get("url") and str(f.get("vcodec") or "").lower() != "none" and not _is_watermarked(f):
                    if f.get("height") == chosen.get("height") and f.get("width") == chosen.get("width"):
                        candidates.append(f)

        upstream = None
        last_err: Exception | None = None
        for cand in candidates:
            c_headers = {str(k): str(v) for k, v in (cand.get("http_headers") or headers).items()}
            c_headers.setdefault("Referer", "https://www.tiktok.com/")
            try:
                req = YdlRequest(str(cand["url"]), headers=c_headers)
                upstream = ydl.urlopen(req)
                chosen = cand
                break
            except Exception as exc:
                last_err = exc
                continue

        if upstream is None:
            raise last_err or ValueError("Could not open TikTok media stream.")

        cl = upstream.headers.get("Content-Length") or upstream.headers.get("content-length")
        content_length = int(cl) if (cl and str(cl).isdigit()) else (int(chosen["filesize"]) if chosen.get("filesize") else None)
        return ydl, upstream, ext, media_type, content_length
    except Exception:
        try:
            ydl.close()
        except Exception:
            pass
        raise


@app.get("/")
@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "ClipsVault-TikTok-US",
        "region": os.environ.get("VERCEL_REGION", "local"),
    }


@app.post("/api/analyze")
async def api_analyze(payload: AnalyzeRequest, request: Request) -> JSONResponse:
    url = payload.url.strip()
    safe, err = _is_safe_public_url(url, require_tiktok=True)
    if not safe:
        raise HTTPException(status_code=400, detail=err)

    base_url = str(request.base_url).rstrip("/")
    if request.headers.get("x-forwarded-proto") == "https" and base_url.startswith("http://"):
        base_url = "https://" + base_url[len("http://"):]

    try:
        data = await asyncio.to_thread(_analyze_tiktok, url, base_url)
        return JSONResponse(content=data)
    except Exception as exc:
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).strip()
        if len(msg) > 220:
            msg = msg[:217] + "..."
        raise HTTPException(status_code=422, detail=msg or "Could not extract TikTok video.") from exc


@app.get("/api/tiktok/download")
async def api_tiktok_download(
    url: str = Query(..., min_length=8, max_length=2048),
    format_id: str = Query(default="", max_length=128),
    mode: str = Query(default="video", pattern="^(video|audio)$"),
    quality: str = Query(default="HD", max_length=40),
    title: str = Query(default="ClipsVault_TikTok", max_length=160),
) -> StreamingResponse:
    safe, err = _is_safe_public_url(url.strip(), require_tiktok=True)
    if not safe:
        raise HTTPException(status_code=400, detail=err)

    try:
        ydl, upstream, ext, media_type, content_length = await asyncio.to_thread(
            _open_tiktok_stream, url.strip(), format_id.strip(), mode
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc) or "Could not fetch TikTok media stream.") from exc

    safe_title = _sanitize_filename(title, max_length=65)
    safe_q = _sanitize_filename(quality, max_length=20)
    filename = f"{safe_title}_{safe_q}.{ext}" if safe_q else f"{safe_title}.{ext}"
    ascii_fallback = re.sub(r"[^\x20-\x7E]", "_", filename).replace('"', "")
    encoded_name = quote(filename)

    resp_headers = {
        "Content-Disposition": f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded_name}',
        "Cache-Control": "no-store",
    }
    if content_length:
        resp_headers["Content-Length"] = str(content_length)

    def stream_chunks():
        try:
            while True:
                chunk = upstream.read(65536)
                if not chunk:
                    break
                yield chunk
        finally:
            try:
                upstream.close()
            except Exception:
                pass
            try:
                ydl.close()
            except Exception:
                pass

    return StreamingResponse(stream_chunks(), media_type=media_type, headers=resp_headers)


@app.get("/api/thumbnail")
async def api_thumbnail(url: str = Query(..., min_length=8, max_length=2048)) -> Response:
    safe, err = _is_safe_public_url(url, require_tiktok=False)
    if not safe:
        raise HTTPException(status_code=400, detail=err)
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0) as client:
            resp = await client.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
                    "Referer": "https://www.tiktok.com/",
                },
            )
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "image/jpeg").split(";")[0].strip()
            if not ctype.startswith("image/") or len(resp.content) > 12 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="Invalid thumbnail.")
            return Response(content=resp.content, media_type=ctype, headers={"Cache-Control": "public, max-age=3600"})
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Could not load thumbnail.") from exc
