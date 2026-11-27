"""链接提取与获取：单链接、多链接、短链接、分享文案、失效、需登录、部分图片失败、网络失败。"""
import json

import httpx

from travel_agent.ingest.fetcher import classify_final_url, fetch_note, parse_note_html
from travel_agent.ingest.links import extract_links, parse_link

NID = "695181970000000022022b55"
NID2 = "6a539bf2000000001101ea3b"


def page(note_id=NID, title="标题", desc="正文内容", images=2, ntype="normal"):
    note = {"noteId": note_id, "title": title, "desc": desc, "type": ntype, "time": 1766949271000, "tagList": [{"name": "大同"}],
            "imageList": [{"urlDefault": f"http://sns-webpic-qc.xhscdn.com/a/img{i}!nd_dft", "width": 1080, "height": 1440} for i in range(1, images + 1)]}
    state = {"note": {"noteDetailMap": {note_id: {"note": note, "x": None}}}}
    return "<html><script>window.__INITIAL_STATE__=" + json.dumps(state).replace("null", "undefined") + "</script></html>"


def transport(routes):
    def handler(req: httpx.Request) -> httpx.Response:
        for prefix, resp in routes.items():
            if str(req.url).startswith(prefix):
                return resp(req) if callable(resp) else resp
        return httpx.Response(404)
    return httpx.MockTransport(handler)


IMG_OK = httpx.Response(200, content=b"\x89PNG fake image bytes " * 10)
nosleep = lambda s: None  # noqa: E731


def test_extract_single_multi_share_text_and_dedupe():
    text = (f"62 某用户发布了一篇小红书笔记，快来看吧！ https://www.xiaohongshu.com/explore/{NID}?xsec_token=ABC&xsec_source=pc_share，复制本条信息\n"
            f"https://www.xiaohongshu.com/discovery/item/{NID}\n"                     # 同一篇，换了路径：去重
            f"https://www.xiaohongshu.com/explore/{NID2}。\n"
            "http://xhslink.com/a/AbCdEf，打开小红书\n"
            "https://example.com/not-xhs https://www.xiaohongshu.com/user/profile/abc")
    links = extract_links(text)
    assert [l.kind for l in links] == ["note", "note", "short", "unsupported", "unsupported"]
    assert links[0].note_id == NID and "xsec_token=ABC" in links[0].canonical      # 分享参数原样保留
    assert links[1].canonical.endswith(NID2)                                        # 尾部中文句号被去掉
    assert links[2].canonical == "https://xhslink.com/a/AbCdEf"
    assert parse_link("https://www.xiaohongshu.com/explore/" + NID).note_id == NID
    assert extract_links("没有链接的一段话") == []


def test_fetch_success_saves_fields(env):
    t = transport({f"https://www.xiaohongshu.com/explore/{NID}": httpx.Response(200, text=page()), "https://sns-webpic-qc.xhscdn.com": IMG_OK})
    r = fetch_note(parse_link(f"https://www.xiaohongshu.com/explore/{NID}"), transport=t, sleep=nosleep)
    assert r.status == "success" and r.note_key == NID
    assert r.title == "标题" and r.body == "正文内容" and r.published_at and r.fetched_at
    assert r.source_url.endswith(NID) and r.final_url.endswith(NID)
    assert [i.status for i in r.images] == ["downloaded", "downloaded"] and all(i.local_path and i.sha256 for i in r.images)


def test_short_link_redirects_to_note(env):
    t = transport({"https://xhslink.com/a/AbCdEf": httpx.Response(302, headers={"location": f"https://www.xiaohongshu.com/explore/{NID}?xsec_token=T"}),
                   f"https://www.xiaohongshu.com/explore/{NID}": httpx.Response(200, text=page(images=0))})
    r = fetch_note(parse_link("http://xhslink.com/a/AbCdEf"), transport=t, sleep=nosleep)
    assert r.status == "success" and r.note_key == NID and r.source_url == "http://xhslink.com/a/AbCdEf" and NID in r.final_url


def test_login_required_and_gone_and_no_fabrication(env):
    login = httpx.Response(302, headers={"location": f"https://www.xiaohongshu.com/login?redirectPath=https%3A%2F%2Fwww.xiaohongshu.com%2Fexplore%2F{NID}"})
    gone = httpx.Response(302, headers={"location": "https://www.xiaohongshu.com/404?error_code=300031&error_msg=%E5%BD%93%E5%89%8D%E7%AC%94%E8%AE%B0%E6%9A%82%E6%97%B6%E6%97%A0%E6%B3%95%E6%B5%8F%E8%A7%88"})
    ok200 = httpx.Response(200, text="<html>登录</html>")
    t = transport({f"https://www.xiaohongshu.com/explore/{NID}": login, f"https://www.xiaohongshu.com/explore/{NID2}": gone,
                   "https://www.xiaohongshu.com/login": ok200, "https://www.xiaohongshu.com/404": ok200})
    a = fetch_note(parse_link(f"https://www.xiaohongshu.com/explore/{NID}"), transport=t, sleep=nosleep)
    b = fetch_note(parse_link(f"https://www.xiaohongshu.com/explore/{NID2}"), transport=t, sleep=nosleep)
    assert a.status == "login_required" and "登录" in a.reason
    assert b.status == "gone" and "无法浏览" in b.reason and "300031" in b.reason
    for r in (a, b):                                   # 失败时不产生任何正文
        assert r.title == "" and r.body == "" and not r.images and not r.has_content
    assert classify_final_url("https://www.xiaohongshu.com/login?redirectPath=http%3A%2F%2Fwww.xiaohongshu.com%2Fexplore%3FexSource%3Dnull")[0] == "gone"


def test_partial_when_some_images_fail(env):
    def img(req):
        return httpx.Response(500) if "img2" in str(req.url) else IMG_OK
    t = transport({f"https://www.xiaohongshu.com/explore/{NID}": httpx.Response(200, text=page(images=3)), "https://sns-webpic-qc.xhscdn.com": img})
    r = fetch_note(parse_link(f"https://www.xiaohongshu.com/explore/{NID}"), transport=t, sleep=nosleep)
    assert r.status == "partial" and "1/3 张图片下载失败" in r.reason
    assert [i.status for i in r.images] == ["downloaded", "failed", "downloaded"] and r.images[1].error


def test_network_failure_and_foreign_redirect_and_unsupported(env):
    def boom(req):
        raise httpx.ConnectError("reset")
    r = fetch_note(parse_link(f"https://www.xiaohongshu.com/explore/{NID}"), transport=transport({"https://www.xiaohongshu.com": boom}), sleep=nosleep)
    assert r.status == "failed" and "已重试" in r.reason
    t = transport({"https://xhslink.com/a/x": httpx.Response(302, headers={"location": "https://evil.example.com/steal"})})
    r = fetch_note(parse_link("https://xhslink.com/a/x"), transport=t, sleep=nosleep)
    assert r.status == "failed" and "非小红书域名" in r.reason
    r = fetch_note(parse_link("https://example.com/x"), transport=t, sleep=nosleep)
    assert r.status == "failed" and r.reason == "不是小红书链接"


def test_page_without_note_data_is_not_guessed(env):
    assert parse_note_html("<html><title>大同两日游攻略 - 小红书</title></html>", NID) is None
    t = transport({f"https://www.xiaohongshu.com/explore/{NID}": httpx.Response(200, text="<html><title>大同两日游攻略</title></html>")})
    r = fetch_note(parse_link(f"https://www.xiaohongshu.com/explore/{NID}"), transport=t, sleep=nosleep)
    assert r.status in ("failed", "login_required") and r.title == "" and r.body == ""   # 不拿 <title> 冒充笔记内容


def test_video_note_is_partial(env):
    t = transport({f"https://www.xiaohongshu.com/explore/{NID}": httpx.Response(200, text=page(images=0, ntype="video"))})
    r = fetch_note(parse_link(f"https://www.xiaohongshu.com/explore/{NID}"), transport=t, sleep=nosleep)
    assert r.status == "partial" and "视频" in r.reason
