#!/usr/bin/env python3
"""Check every external link in the site's Markdown.

    python tools/check_links.py                      # all of docs/
    python tools/check_links.py docs/nn/mlp.md ...   # only these files
    python tools/check_links.py --fresh              # ignore the cache

YouTube videos and playlists are verified through YouTube's oEmbed endpoint,
which returns an error for IDs that don't exist (a plain GET of a watch URL
always succeeds, so it proves nothing). Other links get a HEAD request, then a
GET if HEAD is refused.

Results are cached for 7 days in .cache/linkcheck.json. Sites that block
automated requests (HTTP 401/403/429) are listed as "unverifiable", not broken.
Exit code 1 if any link is broken.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "linkcheck.json"
TTL = 7 * 24 * 3600
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"

URL_RE = re.compile(r"""https?://[^\s<>"'`\)\]]+""")
# Hosts we never fetch (placeholders, APIs that need keys, local examples).
SKIP_HOSTS = {"localhost", "127.0.0.1", "example.com", "www.example.com", "api.anthropic.com", "api.openai.com"}
# Hosts known to block bots: a 403 there is "unverifiable", not "broken".
BOT_WALLS = ("openai.com", "x.com", "twitter.com", "medium.com", "linkedin.com", "reddit.com", "quora.com",
             "researchgate.net", "sciencedirect.com", "jstor.org", "ieeexplore.ieee.org", "dl.acm.org",
             "anthropic.com", "claude.ai", "meta.com", "chatgpt.com", "udemy.com", "coursera.org")


def extract(files: list[Path]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for f in files:
        in_code = False
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            for m in URL_RE.finditer(line):
                url = m.group(0).rstrip(".,;:!?*_")
                # Balance a trailing ')' that belongs to the URL (Wikipedia style).
                if url.count("(") > url.count(")"):
                    url += ")"
                host = urllib.parse.urlparse(url).hostname or ""
                if host in SKIP_HOSTS or "{" in url:
                    continue
                found.setdefault(url, []).append(f"{f.relative_to(ROOT).as_posix()}:{n}")
    return found


def youtube_target(url: str) -> str | None:
    """Return a canonical watch/playlist URL for oEmbed, or None if not YouTube."""
    p = urllib.parse.urlparse(url)
    host = (p.hostname or "").replace("www.", "").replace("m.", "")
    q = urllib.parse.parse_qs(p.query)
    if host in ("youtube.com", "youtube-nocookie.com"):
        if p.path.startswith("/embed/videoseries") and "list" in q:
            return "https://www.youtube.com/playlist?list=" + q["list"][0]
        if p.path.startswith("/embed/"):
            return "https://www.youtube.com/watch?v=" + p.path.split("/")[2]
        if p.path == "/watch" and "v" in q:
            return "https://www.youtube.com/watch?v=" + q["v"][0]
        if p.path == "/playlist" and "list" in q:
            return "https://www.youtube.com/playlist?list=" + q["list"][0]
        if p.path.startswith("/@") or p.path.startswith("/c/") or p.path.startswith("/channel/"):
            return None  # channel pages: plain GET below
    if host == "youtu.be":
        return "https://www.youtube.com/watch?v=" + p.path.strip("/")
    return None


def fetch(url: str, method: str) -> int:
    req = urllib.request.Request(url, method=method, headers={"User-Agent": UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def check(url: str) -> tuple[str, str]:
    """Return (status, detail) with status in ok | broken | unverifiable."""
    try:
        yt = youtube_target(url)
        if yt:
            code = fetch("https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(yt, safe=""), "GET")
            if code == 200:
                return "ok", "youtube"
            if code in (401, 403):  # embedding disabled, but the video exists
                return "ok", f"youtube {code}"
            return "broken", f"youtube oEmbed {code} (no such video/playlist)"
        code = fetch(url, "HEAD")
        if code in (403, 405, 400, 404, 501) or code >= 500:
            code = fetch(url, "GET")
        if 200 <= code < 400:
            return "ok", str(code)
        host = urllib.parse.urlparse(url).hostname or ""
        if code in (401, 403, 429, 999) or any(host.endswith(b) for b in BOT_WALLS):
            return "unverifiable", f"HTTP {code}"
        return "broken", f"HTTP {code}"
    except Exception as e:  # noqa: BLE001 - network errors of every kind
        return "unverifiable", type(e).__name__ + ": " + str(e)[:80]


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fresh = "--fresh" in sys.argv
    files = [Path(a).resolve() for a in args] if args else sorted((ROOT / "docs").rglob("*.md"))
    links = extract(files)
    cache = {}
    if CACHE.exists() and not fresh:
        try:
            cache = json.loads(CACHE.read_text(encoding="utf-8"))
        except ValueError:
            cache = {}
    now = time.time()
    todo = [u for u in links if not (u in cache and now - cache[u]["t"] < TTL and cache[u]["s"] == "ok")]
    print(f"{len(links)} unique links in {len(files)} files; checking {len(todo)} (rest cached)…", flush=True)
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        for url, (status, detail) in zip(todo, ex.map(check, todo)):
            cache[url] = {"s": status, "d": detail, "t": now}
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=0, sort_keys=True), encoding="utf-8")

    broken = {u: cache[u] for u in links if cache[u]["s"] == "broken"}
    unver = {u: cache[u] for u in links if cache[u]["s"] == "unverifiable"}
    for title, group in (("BROKEN", broken), ("UNVERIFIABLE (site blocks bots or timed out; check by hand)", unver)):
        if not group:
            continue
        print(f"\n{title}: {len(group)}")
        for u, r in sorted(group.items()):
            print(f"  {r['d']:<40} {u}")
            for where in links[u][:4]:
                print(f"      at {where}")
    print(f"\nok: {len(links) - len(broken) - len(unver)}, broken: {len(broken)}, unverifiable: {len(unver)}")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
