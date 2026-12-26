"""One atomic compressed cache entry per provider partition. No credentials in keys/logs."""

import gzip
import hashlib
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit


class Fetch:
    def __init__(self, root, offline=False, interval=1.1):
        self.cache = Path(root) / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.last = {}
        self.interval = max(0.6, interval)
        self.downloads = 0

    def path(self, key):
        return self.cache / (hashlib.sha256(key.encode()).hexdigest() + ".gz")

    def get(self, url, ttl=21600, *, key=None, headers=None):
        domain = urlsplit(url).hostname
        if not domain or not url.startswith("https://"):
            raise ValueError("HTTPS required")
        path = self.path(key or url)
        if path.exists() and (self.offline or time.time() - path.stat().st_mtime < ttl):
            return gzip.decompress(path.read_bytes()).decode(
                "utf-8-sig", "replace"
            ), int(path.stat().st_mtime)
        if self.offline:
            raise FileNotFoundError("partition not cached")
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "MIDAS-Sentinel/0.4 (research calendar)",
            },
        )
        for name, value in (headers or {}).items():
            request.add_unredirected_header(name, value)
        for attempt in range(3):
            time.sleep(
                max(0, self.last.get(domain, 0) + self.interval - time.monotonic())
            )
            self.last[domain] = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=24) as res:
                    raw = res.read(16_000_001)
                    if (
                        not raw
                        or len(raw) > 16_000_000
                        or (res.length and res.length > 0)
                    ):
                        raise OSError("incomplete document or size limit")
                break
            except OSError as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    if exc.code not in (408, 429, 500, 502, 503, 504):
                        raise
                    if exc.code == 429:
                        retry = exc.headers.get("Retry-After", "")
                        self.last[domain] = time.monotonic() + (
                            int(retry) if retry.isdigit() else 60
                        )
                        raise
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))
        with tempfile.NamedTemporaryFile(
            dir=self.cache, suffix=".part", delete=False
        ) as tmp:
            tmp.write(gzip.compress(raw, compresslevel=3))
        os.replace(tmp.name, path)
        self.downloads += 1
        return raw.decode("utf-8-sig", "replace"), int(path.stat().st_mtime)

    def prune(self, days, mb):
        files = sorted(self.cache.glob("*.gz"), key=lambda p: -p.stat().st_mtime)
        used = 0
        for path in files:
            used += path.stat().st_size
            if used > mb * 1048576 or time.time() - path.stat().st_mtime > days * 86400:
                path.unlink(missing_ok=True)
        for path in self.cache.glob("*.part"):
            if time.time() - path.stat().st_mtime > 86400:
                path.unlink(missing_ok=True)
