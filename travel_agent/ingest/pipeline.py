"""导入流水线：分享文案/链接 → 获取 → OCR → 联合提取 → 地点匹配与去重 → 保存（各层分别落库）。"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from travel_agent.ingest import fetcher, ocr as ocr_mod
from travel_agent.ingest.extract import build_user_prompt, extract_note, input_hash
from travel_agent.ingest.links import extract_links
from travel_agent.ingest.ocr import OcrResult
from travel_agent.ingest.places import integrate_note
from travel_agent.llm.client import LLMOutputError, LLMUnavailable, get_llm
from travel_agent.models import NoteRecord
from travel_agent.providers.hub import DataHub
from travel_agent.storage.db import Store

log = logging.getLogger(__name__)

STATUS_TEXT = {"success": "获取成功", "partial": "部分成功", "login_required": "需要登录", "gone": "内容失效",
               "failed": "获取失败", "manual": "手工提供"}


class ImportResult(BaseModel):
    source_url: str = ""
    note_key: str = ""
    title: str = ""
    fetch_status: str = ""
    fetch_reason: str = ""
    duplicate: bool = False
    images_total: int = 0
    images_ok: int = 0
    ocr_ok: int = 0
    ocr_no_text: int = 0
    ocr_low_quality: int = 0
    ocr_failed: int = 0
    extraction: str = Field(default="skipped", description="ok | cached | no_content | llm_unavailable | failed | skipped")
    extraction_note: str = ""
    places_found: int = 0
    needs_user_input: bool = False

    @property
    def status_text(self) -> str:
        return STATUS_TEXT.get(self.fetch_status, self.fetch_status)


def run_ocr(store: Store, user_id: str, note: NoteRecord) -> list[OcrResult]:
    """对已下载/上传的每张图片分别识别并保存；下载失败的图片不会产生“成功”的 OCR 记录。"""
    results = []
    for im in note.images:
        if im.status not in ("downloaded", "uploaded") or not im.local_path:
            continue
        r = ocr_mod.image_to_text(im.local_path, image_index=im.index)
        store.save_ocr(user_id, note.note_key, im.index, r.model_dump_json())
        results.append(r)
    return results


def load_ocr(store: Store, user_id: str, note_key: str) -> tuple[list[OcrResult], dict[int, str]]:
    rows = store.get_ocr(user_id, note_key)
    return ([OcrResult.model_validate(r["result"]) for r in rows],
            {r["image_index"]: r["edited_text"] for r in rows if r["edited_text"]})


def process_note(store: Store, hub: DataHub, user_id: str, trip_id: str, note: NoteRecord, trace_id: str = "",
                 res: Optional[ImportResult] = None, force: bool = False) -> ImportResult:
    res = res or ImportResult(source_url=note.source_url, note_key=note.note_key, title=note.title,
                              fetch_status=note.status, fetch_reason=note.reason)
    res.images_total = len(note.images)
    res.images_ok = sum(i.status in ("downloaded", "uploaded") for i in note.images)
    ocr = run_ocr(store, user_id, note)
    _, edits = load_ocr(store, user_id, note.note_key)
    for r in ocr:
        if r.image_index in edits:
            continue
        res.ocr_ok += r.status == "ok"
        res.ocr_no_text += r.status == "no_text"
        res.ocr_low_quality += r.status == "low_quality"
        res.ocr_failed += r.status == "failed"
    res.ocr_ok += len(edits)

    has_text = bool(note.title.strip() or note.body.strip() or any(r.usable for r in ocr) or edits)
    if not has_text:
        res.extraction, res.needs_user_input = "no_content", True
        res.extraction_note = "没有可用的文字（正文为空，图片也没有识别出文字）。请补充正文或更清晰的截图。"
        return res

    h = input_hash(build_user_prompt(note, ocr, ocr_text_override=edits))
    prev = store.get_extraction(user_id, note.note_key)
    if prev and prev["input_hash"] == h and not force:
        ext, res.extraction = prev["extraction"], "cached"
    else:
        try:
            ext, h = extract_note(note, ocr, trace_id=trace_id, ocr_text_override=edits)
            store.save_extraction(user_id, note.note_key, ext, get_llm().name, h)
            res.extraction = "ok"
        except LLMUnavailable as e:
            res.extraction, res.extraction_note, res.needs_user_input = "llm_unavailable", str(e), True
            return res
        except LLMOutputError as e:
            res.extraction, res.extraction_note, res.needs_user_input = "failed", str(e), True
            return res
    res.places_found = len(ext.places)
    integrate_note(store, hub, trip_id, note, ext)
    notes = []
    if res.ocr_failed or res.ocr_low_quality:
        notes.append(f"{res.ocr_failed} 张图片识别失败、{res.ocr_low_quality} 张识别质量低，其中的信息可能缺失，可对照原图修改")
    if note.status == "partial":
        notes.append(note.reason)
    res.extraction_note = "；".join(notes)
    return res


def import_text(store: Store, hub: DataHub, user_id: str, trip_id: str, text: str, trace_id: str = "",
                fetch: Callable[..., NoteRecord] = fetcher.fetch_note) -> list[ImportResult]:
    """导入一段文字中的全部链接。每条链接都有结果，失败不会被静默丢弃。"""
    out: list[ImportResult] = []
    links = extract_links(text)
    seen_keys: set[str] = set()
    for link in links:
        res = ImportResult(source_url=link.raw)
        existing = store.get_note(user_id, link.note_id) if link.note_id else None
        if existing and existing.status == "success":
            note, res.duplicate = existing, True      # 已成功导入过：不重复请求
        else:
            note = fetch(link)
            prior = store.get_note(user_id, note.note_key)
            if prior and prior.status == "success":
                note, res.duplicate = prior, True     # 短链接跳转后发现是已导入的笔记
            elif prior and prior.manual_supplement and note.status not in ("success", "partial"):
                note = prior                          # 仍然失败：保留用户先前补充的内容
        if note.note_key in seen_keys:
            continue
        seen_keys.add(note.note_key)
        res.note_key, res.title, res.fetch_status, res.fetch_reason = note.note_key, note.title, note.status, note.reason
        store.save_note(user_id, note, trip_id)
        store.log_import(trace_id=trace_id, user_id=user_id, trip_id=trip_id, source_url=link.raw, final_url=note.final_url,
                         note_key=note.note_key, status=note.status, reason=note.reason, duplicate=int(res.duplicate))
        log.info("import trace=%s note=%s status=%s dup=%s", trace_id, note.note_key, note.status, res.duplicate)
        if note.has_content:
            process_note(store, hub, user_id, trip_id, note, trace_id, res)
        else:
            res.needs_user_input = True
            res.extraction = "skipped"
            res.extraction_note = "未获取到内容。可以粘贴笔记正文或上传截图作为补充。"
        out.append(res)
    return out


def import_manual(store: Store, hub: DataHub, user_id: str, trip_id: str, text: str = "", title: str = "",
                  image_paths: Optional[list[str]] = None, trace_id: str = "") -> ImportResult:
    note = fetcher.manual_note(text=text, title=title, image_paths=image_paths)
    store.save_note(user_id, note, trip_id)
    store.log_import(trace_id=trace_id, user_id=user_id, trip_id=trip_id, source_url="", final_url="", note_key=note.note_key,
                     status="manual", reason=note.reason)
    return process_note(store, hub, user_id, trip_id, note, trace_id)


def supplement(store: Store, hub: DataHub, user_id: str, trip_id: str, note_key: str, text: str = "",
               image_paths: Optional[list[str]] = None, trace_id: str = "") -> ImportResult:
    note = store.get_note(user_id, note_key)
    if note is None:
        raise KeyError(note_key)
    note = fetcher.supplement_note(note, text=text, image_paths=image_paths)
    store.save_note(user_id, note, trip_id)
    return process_note(store, hub, user_id, trip_id, note, trace_id)


def apply_ocr_edit(store: Store, hub: DataHub, user_id: str, trip_id: str, note_key: str, image_index: int, text: str,
                   trace_id: str = "") -> ImportResult:
    """用户对照原图修改了某张图片的识别文字 → 重新提取。"""
    store.set_ocr_edit(user_id, note_key, image_index, text)
    note = store.get_note(user_id, note_key)
    return process_note(store, hub, user_id, trip_id, note, trace_id)
