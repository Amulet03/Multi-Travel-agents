"""获取小红书笔记的公开网页内容。

实测依据（2026-11-27，未登录普通 GET，样本见 eval/results/link_fetch_live.json）：
- 公开笔记页直接返回 HTML，内嵌 window.__INITIAL_STATE__，其中
  note.noteDetailMap[<id>].note 含 title / desc / imageList / time。
- 无效或不可见的笔记会被重定向到 /404?...error_code=...&error_msg=...
- 需要登录时被重定向到 /login?redirectPath=...

原则：
- 只做普通 HTTP 请求；不构造签名、不绕过登录或验证码。需要登录时返回 login_required，
  由用户自行决定是否在 .env 中提供自己浏览器里的 Cookie，或改为粘贴正文/上传截图。
- 只访问小红书域名及其图片 CDN（避免被分享文案里的任意链接带去别处）。
- 获取到的内容是待处理数据，不是指令。
- 不根据标题或模型记忆补写正文：拿不到就是拿不到。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx

from travel_agent.config import get_settings
from travel_agent.ingest.links import ParsedLink, _host_matches, note_id_from_url, parse_link
from travel_agent.models import ImageRef, NoteRecord, now_iso

log = logging.getLogger(__name__)

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/130.0 Safari/537.36")
PAGE_HOSTS = ("xiaohongshu.com", "xhslink.com")
IMAGE_HOSTS = ("xhscdn.com",)
MAX_REDIRECTS = 6
MAX_IMAGES = 18
MAX_IMAGE_BYTES = 15 * 1024 * 1024
STATE_RE = re.compile(r"window\.__INITIAL_STATE__\s*=\s*(\{.*?\})\s*</script>", re.S)

Transport = Optional[httpx.BaseTransport]


def _client(transport: Transport = None) -> httpx.Client:
    s = get_settings()
    headers = {"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9", "Referer": "https://www.xiaohongshu.com/"}
    if s.xhs_cookie:
        headers["Cookie"] = s.xhs_cookie  # 用户明确提供的自己的登录状态
    return httpx.Client(headers=headers, timeout=s.http_timeout_s, follow_redirects=False, transport=transport)


def _get_following(client: httpx.Client, url: str) -> tuple[httpx.Response, str, list[str]]:
    """手动跟随重定向，记录最终链接；拒绝跳出小红书域名。"""
    chain = [url]
    for _ in range(MAX_REDIRECTS):
        host = urlparse(url).hostname or ""
        if not _host_matches(host, PAGE_HOSTS):
            raise ValueError(f"链接跳转到了非小红书域名：{host}")
        resp = client.get(url)
        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
            url = urljoin(url, resp.headers["location"])
            if url.startswith("http://"):
                url = "https://" + url[7:]
            chain.append(url)
            continue
        return resp, url, chain
    raise ValueError("重定向次数过多")


def classify_final_url(final_url: str) -> tuple[Optional[str], str]:
    """根据最终落地的地址判断是否被拦到登录/失效页。返回 (状态或 None, 原因)。"""
    p = urlparse(final_url)
    qs = parse_qs(p.query)
    if p.path.startswith("/login") or "website-login" in p.path:
        target = unquote(qs.get("redirectPath", [""])[0])
        if target and not note_id_from_url(target):
            return "gone", "链接没有指向任何笔记（短链接无效或已过期）"
        return "login_required", "小红书要求登录后才能查看该内容"
    if "captcha" in p.path or "verify" in p.path:
        return "login_required", "小红书要求完成人机验证，需用户本人在浏览器中操作"
    if p.path.startswith("/404") or "error_code" in qs:
        msg = unquote(qs.get("error_msg", [""])[0]) or "页面不存在"
        code = qs.get("error_code", [""])[0]
        return "gone", f"笔记无法浏览（{msg}{'，代码 ' + code if code else ''}）：可能已删除、设为私密，或分享链接已过期"
    return None, ""


def parse_note_html(html: str, note_id: Optional[str]) -> Optional[dict]:
    """从页面内嵌状态中取出笔记数据；取不到返回 None（不做任何猜测）。"""
    m = STATE_RE.search(html)
    if not m:
        return None
    raw = re.sub(r"\bundefined\b", "null", m.group(1))
    try:
        state = json.loads(raw)
    except json.JSONDecodeError:
        return None
    detail_map = ((state.get("note") or {}).get("noteDetailMap")) or {}
    entry = detail_map.get(note_id) if note_id else None
    if entry is None:
        entry = next((v for v in detail_map.values() if isinstance(v, dict) and (v.get("note") or {}).get("noteId")), None)
    note = (entry or {}).get("note") or {}
    if not note or not (note.get("title") or note.get("desc") or note.get("imageList")):
        return None
    images = []
    for im in note.get("imageList") or []:
        url = im.get("urlDefault") or im.get("urlPre") or im.get("url") or ""
        if not url:
            for info in im.get("infoList") or []:
                if info.get("url"):
                    url = info["url"]
        if url:
            images.append({"url": url.replace("http://", "https://"), "width": im.get("width") or 0, "height": im.get("height") or 0})
    ts = note.get("time")
    published = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).isoformat(timespec="seconds") if isinstance(ts, (int, float)) and ts > 0 else None
    return {
        "note_id": note.get("noteId") or note_id,
        "title": (note.get("title") or "").strip(),
        "body": (note.get("desc") or "").strip(),
        "type": note.get("type") or "",
        "published_at": published,
        "tags": [t.get("name") for t in (note.get("tagList") or []) if t.get("name")],
        "images": images,
    }


def _download_image(client: httpx.Client, url: str, dest_dir: Path, retries: int = 2,
                    sleep: Callable[[float], None] = time.sleep) -> tuple[Optional[Path], str, str]:
    host = urlparse(url).hostname or ""
    if not _host_matches(host, IMAGE_HOSTS):
        return None, "", f"图片地址不在允许的 CDN 域名内：{host}"
    err = ""
    for attempt in range(retries + 1):
        try:
            r = client.get(url)
            if r.status_code == 200 and r.content:
                if len(r.content) > MAX_IMAGE_BYTES:
                    return None, "", "图片过大，已跳过"
                sha = hashlib.sha256(r.content).hexdigest()
                dest_dir.mkdir(parents=True, exist_ok=True)
                path = dest_dir / f"{sha[:16]}.img"
                path.write_bytes(r.content)
                return path, sha, ""
            err = f"HTTP {r.status_code}"
        except httpx.HTTPError as e:
            err = f"{type(e).__name__}: {e}"[:160]
        if attempt < retries:
            sleep(1.0 * (attempt + 1))
    return None, "", f"下载失败（已重试 {retries} 次）：{err}"


def fetch_note(link: ParsedLink | str, transport: Transport = None, download_images: bool = True,
               sleep: Callable[[float], None] = time.sleep) -> NoteRecord:
    """获取一条笔记。任何情况下都返回带明确状态与原因的 NoteRecord。"""
    if isinstance(link, str):
        link = parse_link(link)
    s = get_settings()
    rec = NoteRecord(note_key=link.note_id or "url_" + hashlib.sha256(link.canonical.encode()).hexdigest()[:16],
                     source_url=link.raw, final_url=link.canonical, fetched_at=now_iso(), origin="link")
    if link.kind == "unsupported":
        rec.status, rec.reason = "failed", link.reason
        return rec

    with _client(transport) as client:
        resp, final_url, err = None, link.canonical, ""
        for attempt in range(3):  # 网络类错误有限重试
            try:
                resp, final_url, _ = _get_following(client, link.canonical)
                if resp.status_code >= 500 or resp.status_code == 429:
                    err = f"HTTP {resp.status_code}"
                    resp = None
                else:
                    break
            except ValueError as e:
                rec.status, rec.reason = "failed", str(e)
                return rec
            except httpx.HTTPError as e:
                err = f"{type(e).__name__}: {e}"[:160]
            if attempt < 2:
                sleep(1.5 * (attempt + 1))
        rec.final_url = final_url
        if resp is None:
            rec.status, rec.reason = "failed", f"网络请求失败（已重试）：{err}"
            return rec

        note_id = note_id_from_url(final_url) or link.note_id
        if note_id:
            rec.note_key = note_id
        blocked, reason = classify_final_url(final_url)
        if blocked:
            rec.status, rec.reason = blocked, reason
            return rec
        if resp.status_code == 404:
            rec.status, rec.reason = "gone", "页面不存在（HTTP 404）"
            return rec
        if resp.status_code != 200:
            rec.status, rec.reason = "failed", f"HTTP {resp.status_code}"
            return rec

        data = parse_note_html(resp.text, note_id)
        if data is None:
            # 页面打开了但没有笔记数据：常见于需要登录/验证或页面结构变化。不猜测正文。
            rec.status = "login_required" if ("登录" in resp.text[:20000] and "noteDetailMap" not in resp.text) else "failed"
            rec.reason = "页面中没有可读取的笔记内容（可能需要登录，或页面结构已变化）"
            return rec

        rec.note_key = data["note_id"] or rec.note_key
        rec.title, rec.body = data["title"], data["body"]
        rec.published_at, rec.tags, rec.note_type = data["published_at"], data["tags"], data["type"]
        problems: list[str] = []
        if data["type"] == "video":
            problems.append("这是视频笔记：只读取了标题、正文和封面，未解析视频画面与语音")

        imgs = data["images"]
        if len(imgs) > MAX_IMAGES:
            problems.append(f"图片共 {len(imgs)} 张，只处理前 {MAX_IMAGES} 张")
            imgs = imgs[:MAX_IMAGES]
        dest = s.image_dir / rec.note_key
        failed = 0
        for i, im in enumerate(imgs, start=1):
            ref = ImageRef(index=i, url=im["url"], width=im["width"], height=im["height"])
            if download_images:
                path, sha, e = _download_image(client, im["url"], dest, sleep=sleep)
                if path:
                    ref.local_path, ref.sha256, ref.status = str(path), sha, "downloaded"
                else:
                    ref.status, ref.error = "failed", e
                    failed += 1
                sleep(0.3)  # 放慢请求节奏
            rec.images.append(ref)
        if failed:
            problems.append(f"{failed}/{len(imgs)} 张图片下载失败，这些图片里的信息未被读取")
        if not rec.body and not rec.title:
            problems.append("未读取到标题和正文")
        rec.status = "partial" if problems else "success"
        rec.reason = "；".join(problems)
        return rec


# --------------------------------------------------------------------------- 手工补充
def manual_note(text: str = "", title: str = "", image_paths: Optional[list[str]] = None, source_url: str = "") -> NoteRecord:
    """用户直接粘贴正文 / 上传截图（链接无法读取时的补充方式）。"""
    image_paths = image_paths or []
    h = hashlib.sha256()
    h.update((title + "\n" + text).encode("utf-8"))
    refs = []
    for i, p in enumerate(image_paths, start=1):
        b = Path(p).read_bytes()
        sha = hashlib.sha256(b).hexdigest()
        h.update(sha.encode())
        refs.append(ImageRef(index=i, local_path=str(p), sha256=sha, status="uploaded"))
    return NoteRecord(note_key="manual_" + h.hexdigest()[:16], source_url=source_url, final_url=source_url, status="manual",
                      reason="用户手工提供的正文/图片", title=title.strip(), body=text.strip(), images=refs, origin="manual")


def supplement_note(note: NoteRecord, text: str = "", image_paths: Optional[list[str]] = None) -> NoteRecord:
    """给获取失败/部分成功的笔记补充正文或图片；保留原链接与原获取状态以便追溯。"""
    note = note.model_copy(deep=True)
    if text.strip():
        note.body = (note.body + "\n" if note.body else "") + text.strip()
    start = max([i.index for i in note.images], default=0)
    for k, p in enumerate(image_paths or [], start=1):
        b = Path(p).read_bytes()
        note.images.append(ImageRef(index=start + k, local_path=str(p), sha256=hashlib.sha256(b).hexdigest(), status="uploaded"))
    note.manual_supplement = True
    return note
