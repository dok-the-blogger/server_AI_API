"""Public, unauthenticated reading of DOK News RSS and YouTube channel Atom."""

import hashlib
import html
import http.client
import re
import time
import unicodedata
from contextlib import closing
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree as ET

_MAX_BYTES = 512 * 1024
# Current Moscow offset, incl. Windows without tzdata.
_MSK = timezone(timedelta(hours=3))
_ATOM = "{http://www.w3.org/2005/Atom}"
_YT = "{http://www.youtube.com/xml/schemas/2015}"
_MEDIA = "{http://search.yahoo.com/mrss/}"
_ARTICLE = re.compile(
    r"https://dok\.news/[a-zA-Z0-9_-]{1,220}-(?:0[1-9]|1[0-2])[0-9]{2}news"
)
_PROMO = re.compile(
    r"://|www\.|[<>@#]|\b[\w-]+\.[a-zа-яё]{2,}\b|^\W*\d{1,2}:\d{2}|"
    r"\b(?:подпиш|подписыва|поддержи|донат|спонсор|реклам|скидк|промокод|розыгрыш|"
    r"ставь лайк|ставьте лайк|переходи по|по ссылке|соцсет|телеграм|бусти|"
    r"subscrib|follow me|sponsor|patreon|discount|promo code|boosty|telegram|instagram)",
    re.IGNORECASE,
)
_TOPICS = (
    ("Аниме", r"аниме|манг[аиуе]|мангой|кранчиролл|crunchyroll"),
    ("Игры", r"игр[а-я]*|видеоигр|геймер|steam\b|playstation|xbox|nintendo|rpg\b"),
    ("Кино", r"кино|фильм|сериал|режисс[её]р|акт[её]р|нетфликс|netflix|прокат"),
    ("Космос", r"косм|планет|астрон|спутник|телескоп|nasa\b|spacex|орбит"),
    ("ИИ", r"ии\b|ai\b|openai|нейросет|chatgpt|llm\b|искусственн\w* интеллект"),
    (
        "Криптовалюты",
        r"крипт|биткоин|токен|блокчейн|bitcoin|solana|ethereum|usdt|binance",
    ),
    ("Безопасность", r"кибер|взлом|уязвимост|утечк|вредоносн|хакер"),
    ("Медиа", r"телеграм|telegram|youtube|twitch|стрим|блогер|соцсет|подкаст"),
    (
        "Технологии",
        r"процессор|видеокарт|чип|смартфон|андроид|android|apple|nvidia|amd\b|intel\b",
    ),
    ("Наука", r"исследова|уч[её]ны|медицин|биолог|генет|физик|эксперимент"),
    ("Общество", r"выборы|президент|закон|суд\b|госдум|политик|министр"),
)


def _xml(host: str, path: str) -> ET.Element:
    # Fixed HTTPS destinations. No cookies, implicit redirects or decompression.
    deadline = time.monotonic() + 12
    with closing(http.client.HTTPSConnection(host, timeout=7)) as conn:
        conn.request(
            "GET",
            path,
            headers={"User-Agent": "DOKbaseTV/2", "Accept-Encoding": "identity"},
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise OSError(f"{host} HTTP {response.status}")
            size = response.length
            if size is not None and not 0 < size <= _MAX_BYTES:
                raise ValueError("Неверный размер ленты")
            data = bytearray()
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Истекло время чтения ленты")
                chunk = response.read1(16384)
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > _MAX_BYTES:
                    raise ValueError("Слишком большая лента")
            if size is not None and len(data) != size:
                raise ValueError("Неполная лента")
    # Parse only decoded UTF-8, so an XML encoding header cannot bypass the DTD check.
    xml = data.decode("utf-8-sig")
    if "\x00" in xml or "<!DOCTYPE" in xml or "<!ENTITY" in xml:
        raise ValueError("Недопустимый XML")
    return ET.fromstring(xml)


def _clean(text: str, limit: int) -> str:
    value = " ".join(text.split())
    value = "".join(c for c in value if not unicodedata.category(c).startswith("C"))
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _date(value: str, rss: bool = False) -> str:
    try:
        if rss:
            dt = parsedate_to_datetime(value)
        else:
            # Python 3.10 needs explicit UTC and cannot parse all subsecond precisions.
            value = re.sub(r"\.\d+", "", value).replace("Z", "+00:00")
            dt = datetime.fromisoformat(value)
        return dt.astimezone(_MSK).date().isoformat() if dt.tzinfo else ""
    except (ValueError, TypeError, OverflowError, IndexError):
        return ""


def _topic(title: str, summary: str) -> str:
    for text in (title, summary):
        for label, pattern in _TOPICS:
            if re.search(r"\b(?:" + pattern + ")", text, re.IGNORECASE):
                return label
    return "Новости"


def news() -> list[dict]:
    """Latest DOK News items. The RSS description contains escaped plain text."""
    root = _xml("dok.news", "/rss")
    cards = {}
    items = root.findall("channel/item") if root.tag == "rss" else []
    for item in items[:30]:
        url = item.findtext("link", "").strip()
        title = _clean(item.findtext("title", ""), 120)
        if not title or not _ARTICLE.fullmatch(url) or url in cards:
            continue
        summary = _clean(html.unescape(item.findtext("description", "")), 320)
        cards[url] = {
            "kind": "news",
            "id": hashlib.sha256(url.encode("ascii")).hexdigest()[:24],
            "title": title,
            "subtitle": "DOK News",
            "summary": summary,
            "tag": _topic(title, summary),
            "url": url,
            "date": _date(item.findtext("pubDate", ""), rss=True),
        }
    if not cards:
        raise ValueError("Нет доступных новостей")
    return list(cards.values())


def _video_summary(text: str) -> str:
    parts = []
    for raw in text[:8192].splitlines():
        line = _clean(raw, 8192)
        if _PROMO.search(line) or len(re.findall(r"\w", line)) < 4 or line in parts:
            continue
        parts.append(line)
        if sum(map(len, parts)) >= 320:
            break
    return _clean(" ".join(parts), 320)


def youtube(channel_id: str) -> list[dict]:
    if not isinstance(channel_id, str) or not re.fullmatch(
        r"UC[a-zA-Z0-9_-]{22}", channel_id
    ):
        raise ValueError("Некорректный идентификатор канала YouTube")
    feed = _xml("www.youtube.com", "/feeds/videos.xml?channel_id=" + channel_id)
    cards = {}
    entries = feed.findall(_ATOM + "entry") if feed.tag == _ATOM + "feed" else []
    for item in entries[:30]:
        if item.findtext(_YT + "channelId", "").strip() != channel_id:
            continue
        video = item.findtext(_YT + "videoId", "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video) or video in cards:
            continue
        title = _clean(item.findtext(_ATOM + "title", ""), 120)
        if not title:
            continue
        author = item.findtext(f"{_ATOM}author/{_ATOM}name", "") or feed.findtext(
            _ATOM + "title", ""
        )
        cards[video] = {
            "kind": "youtube",
            "id": video,
            "title": title,
            "subtitle": _clean(author, 54) or "YouTube",
            "summary": _video_summary(
                item.findtext(f"{_MEDIA}group/{_MEDIA}description", "")
            ),
            "tag": channel_id,
            "url": "https://www.youtube.com/watch?v=" + video,
            "date": _date(item.findtext(_ATOM + "published", "")),
        }
    if not cards:
        raise ValueError("Нет доступных видео канала")
    return list(cards.values())
