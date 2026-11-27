"""从分享文案中提取并规范化小红书链接。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import parse_qs, urlparse

URL_RE = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'*+;=%]+")
# 链接后常粘着中文/英文标点（“…/a/XXXX，复制本条信息”）
_TRAILING = ".,;!?)]}'\"，。；！？）】》、"

NOTE_HOSTS = ("xiaohongshu.com", "www.xiaohongshu.com")
SHORT_HOSTS = ("xhslink.com", "www.xhslink.com")
NOTE_PATH_RE = re.compile(r"/(?:explore|discovery/item|note|search_result)/([0-9a-fA-F]{24})")


@dataclass(frozen=True)
class ParsedLink:
    raw: str                 # 用户提供的原链接
    kind: str                # note | short | unsupported
    note_id: Optional[str]   # kind=note 时可得；短链需跳转后才知道
    canonical: str           # 用于请求的规范链接
    reason: str = ""

    @property
    def dedupe_key(self) -> str:
        return self.note_id or self.canonical


def _host_matches(host: str, allowed: tuple[str, ...]) -> bool:
    host = host.lower()
    return any(host == a or host.endswith("." + a) for a in allowed)


def parse_link(url: str) -> ParsedLink:
    raw = url
    url = url.strip().rstrip(_TRAILING)
    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    p = urlparse(url)
    host = (p.hostname or "").lower()
    if _host_matches(host, SHORT_HOSTS):
        return ParsedLink(raw=raw, kind="short", note_id=None, canonical=url)
    if _host_matches(host, ("xiaohongshu.com",)):
        m = NOTE_PATH_RE.search(p.path)
        if m:
            note_id = m.group(1).lower()
            canonical = f"https://www.xiaohongshu.com/explore/{note_id}"
            # xsec_token 是分享链接自带的访问参数，原样保留（不伪造、不猜测）
            qs = parse_qs(p.query)
            keep = [(k, qs[k][0]) for k in ("xsec_token", "xsec_source") if k in qs and qs[k]]
            if keep:
                canonical += "?" + "&".join(f"{k}={v}" for k, v in keep)
            return ParsedLink(raw=raw, kind="note", note_id=note_id, canonical=canonical)
        return ParsedLink(raw=raw, kind="unsupported", note_id=None, canonical=url,
                          reason="是小红书链接，但不是笔记页（如个人主页、搜索页、收藏夹），首版不支持")
    return ParsedLink(raw=raw, kind="unsupported", note_id=None, canonical=url, reason="不是小红书链接")


def extract_links(text: str) -> list[ParsedLink]:
    """从任意文本（多条链接、分享文案）中提取链接；同一笔记只保留第一次出现。"""
    seen: set[str] = set()
    out: list[ParsedLink] = []
    for m in URL_RE.finditer(text or ""):
        link = parse_link(m.group(0))
        if link.dedupe_key in seen:
            continue
        seen.add(link.dedupe_key)
        out.append(link)
    return out


def note_id_from_url(url: str) -> Optional[str]:
    m = NOTE_PATH_RE.search(urlparse(url).path)
    return m.group(1).lower() if m else None
