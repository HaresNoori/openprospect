"""Capped, atomic, URL-keyed file downloads (standard library only).

* The byte cap is enforced on the bytes actually read while streaming. The server's
  Content-Length is never trusted: a missing or false header cannot get past the cap.
* Data go to a temporary name in the cache directory and are renamed into place only after
  the stream ended cleanly (and matched Content-Length, if one was sent). A failed or
  oversized download leaves no file under the final name.
* The cache file name is derived from the full URL, so equal basenames from different
  URLs never collide. The URL basename is reduced to a safe character set.
* Only https is accepted, for the first request and for every redirect.
* A SHA-256 is stored beside each cached file and checked on every cache hit.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import re
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from pathlib import Path

CHUNK = 1 << 20  # 1 MiB


class ByteCapExceeded(RuntimeError):
    pass


class DownloadError(RuntimeError):
    pass


class ByteBudget:
    """Running total of bytes used (downloaded or taken from cache) against one hard cap."""

    def __init__(self, cap_bytes):
        if cap_bytes <= 0:
            raise ValueError("cap_bytes must be positive")
        self.cap = int(cap_bytes)
        self.used = 0

    @property
    def remaining(self):
        return self.cap - self.used

    def charge(self, n, what="download"):
        if self.used + n > self.cap:
            raise ByteCapExceeded(f"{what}: {self.used + n} bytes would exceed the "
                                  f"{self.cap}-byte cap")
        self.used += n


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse any redirect that does not stay on https."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme.lower() != "https":
            raise DownloadError(f"{req.full_url}: refusing redirect to non-https {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _require_https(url):
    if urlsplit(url).scheme.lower() != "https":
        raise DownloadError(f"{url!r}: only https URLs are accepted")


def _default_opener(timeout):
    """urllib opener with https only: no http, file, ftp or data handlers."""
    op = urllib.request.OpenerDirector()
    for h in (urllib.request.ProxyHandler(), urllib.request.UnknownHandler(),
              urllib.request.HTTPSHandler(), _HttpsOnlyRedirect(),
              urllib.request.HTTPDefaultErrorHandler(), urllib.request.HTTPErrorProcessor()):
        op.add_handler(h)
    return lambda u: op.open(u, timeout=timeout)


def safe_basename(url):
    """Last path component of the URL, reduced to [A-Za-z0-9._-] (so no ':' or separators)."""
    base = os.path.basename(urlsplit(url).path)
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")[:80]
    return base or "download"


def cache_path(url, cache_dir):
    """Cache file for a URL: <sha256(url)[:16]>_<safe basename>."""
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"{key}_{safe_basename(url)}"


def checksum_path(dest):
    return dest.with_name(dest.name + ".sha256")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _unlink_quietly(path):
    try:
        Path(path).unlink()
    except OSError:
        pass


def _cleanup(tmp, side_tmp, side, dest):
    _unlink_quietly(tmp)
    _unlink_quietly(side_tmp)
    if not dest.exists():  # never leave a hash record without its file
        _unlink_quietly(side)


def download(url, cache_dir, budget, opener=None, timeout=60):
    """Fetch url into the cache (if absent) and charge its size to ``budget``.

    Returns (path, nbytes, from_cache). ``opener(url)`` must return a file-like object with
    ``read(n)`` and, optionally, ``headers``; it defaults to an https-only urllib opener with
    a timeout. Only https URLs are accepted. A cached file is used only if the SHA-256 stored
    beside it matches; otherwise DownloadError (delete both files to fetch again).
    Network and HTTP failures are raised as DownloadError.
    """
    _require_https(url)
    dest = cache_path(url, cache_dir)
    side = checksum_path(dest)
    if dest.exists():
        if not side.exists():
            raise DownloadError(f"{dest.name}: cached file has no SHA-256 record; delete it "
                                "to fetch again")
        try:
            want = side.read_text(encoding="ascii").strip()
        except (OSError, UnicodeDecodeError) as e:
            raise DownloadError(f"{dest.name}: SHA-256 record is unreadable ({type(e).__name__}); "
                                "delete the file and its .sha256 file to fetch again") from e
        if file_sha256(dest) != want:
            raise DownloadError(f"{dest.name}: cached file does not match its stored SHA-256; "
                                "delete it and its .sha256 file to fetch again")
        n = dest.stat().st_size
        budget.charge(n, f"cached {dest.name}")
        return dest, n, True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    side_tmp = side.with_name(f".{side.name}.{os.getpid()}.part")
    opener = opener or _default_opener(timeout)
    got = 0
    h = hashlib.sha256()
    try:
        with opener(url) as resp, open(tmp, "wb") as fh:
            declared = None
            headers = getattr(resp, "headers", None)
            if headers is not None and headers.get("Content-Length") is not None:
                try:
                    declared = int(headers.get("Content-Length"))
                except ValueError:
                    declared = None
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                budget.charge(len(chunk), url)  # raises before the chunk is kept
                got += len(chunk)
                h.update(chunk)
                fh.write(chunk)
        if declared is not None and declared != got:
            raise DownloadError(f"{url}: got {got} bytes, Content-Length said {declared}")
        if got == 0:
            raise DownloadError(f"{url}: empty response")
        side_tmp.write_text(h.hexdigest() + "\n", encoding="ascii")
        os.replace(side_tmp, side)  # record first, so a hash record exists for every file
        os.replace(tmp, dest)
    except urllib.error.HTTPError as e:
        budget.used -= got
        _cleanup(tmp, side_tmp, side, dest)
        raise DownloadError(f"{url}: HTTP {e.code} {e.reason}") from e
    except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
        budget.used -= got
        _cleanup(tmp, side_tmp, side, dest)
        raise DownloadError(f"{url}: {type(e).__name__}: {e}") from e
    except BaseException:
        budget.used -= got  # the partial file is discarded, so refund it
        _cleanup(tmp, side_tmp, side, dest)
        raise
    return dest, got, False
