"""Offline tests for the download helper's hardening: scheme, redirects, names, hashes, errors."""

import io
import urllib.error
import urllib.request

import pytest

from openprospect.fetch import (ByteBudget, DownloadError, _HttpsOnlyRedirect, cache_path,
                                checksum_path, download, safe_basename)


class Resp:
    def __init__(self, data):
        self._b = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}

    def read(self, n=-1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def never(u):  # an opener that must not be reached
    raise AssertionError("opener called")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://h/x.tif", "http://h/x.tif",
                                 "data:text/plain,x", "//h/x.tif", "x.tif"])
def test_only_https_is_accepted(tmp_path, url):
    with pytest.raises(DownloadError, match="only https"):
        download(url, tmp_path, ByteBudget(100), opener=never)
    assert list(tmp_path.iterdir()) == []


def test_redirect_to_http_is_refused_and_https_allowed():
    h = _HttpsOnlyRedirect()
    req = urllib.request.Request("https://a/x.tif")
    with pytest.raises(DownloadError, match="non-https"):
        h.redirect_request(req, None, 302, "Found", {}, "http://a/y.tif")
    with pytest.raises(DownloadError, match="non-https"):
        h.redirect_request(req, None, 302, "Found", {}, "file:///etc/passwd")
    assert h.redirect_request(req, None, 302, "Found", {}, "https://b/y.tif").full_url \
        == "https://b/y.tif"


def test_basename_is_sanitised(tmp_path):
    assert safe_basename("https://h/a/evil:stream.tif") == "evil_stream.tif"
    assert safe_basename("https://h/a/") == "download"
    assert safe_basename("https://h/.hidden") == "hidden"
    assert len(safe_basename("https://h/" + "a" * 500)) == 80
    for u in ("https://h/a:b.tif", "https://h/..", "https://h/a b*?.tif"):
        p = cache_path(u, tmp_path)
        assert p.parent == tmp_path
        assert not set(p.name) & set(':*?<>|\\/"')


def test_hash_sidecar_written_and_checked_on_cache_hit(tmp_path):
    url = "https://h/t.tif"
    p, n, cached = download(url, tmp_path, ByteBudget(1000), opener=lambda u: Resp(b"abcdef"))
    assert not cached and checksum_path(p).exists()
    import hashlib
    assert checksum_path(p).read_text().strip() == hashlib.sha256(b"abcdef").hexdigest()
    assert download(url, tmp_path, ByteBudget(1000), opener=never)[2] is True
    p.write_bytes(b"abcdeX")  # same size, different content
    with pytest.raises(DownloadError, match="does not match"):
        download(url, tmp_path, ByteBudget(1000), opener=never)
    checksum_path(p).write_bytes(b"\xff\xfe\x80 not ascii\n")
    with pytest.raises(DownloadError, match="unreadable"):
        download(url, tmp_path, ByteBudget(1000), opener=never)
    checksum_path(p).unlink()
    with pytest.raises(DownloadError, match="no SHA-256"):
        download(url, tmp_path, ByteBudget(1000), opener=never)


def test_http_and_network_errors_are_download_errors(tmp_path):
    def nf(u):
        raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)

    def down(u):
        raise urllib.error.URLError("no route")

    def reset(u):
        raise ConnectionResetError("reset")

    with pytest.raises(DownloadError, match="HTTP 404"):
        download("https://h/a.tif", tmp_path, ByteBudget(100), opener=nf)
    for op in (down, reset):
        with pytest.raises(DownloadError):
            download("https://h/b.tif", tmp_path, ByteBudget(100), opener=op)
    assert list(tmp_path.iterdir()) == []


def test_cleanup_survives_unlink_errors(tmp_path, monkeypatch):
    from pathlib import Path
    real = Path.unlink

    def bad(self, *a, **k):
        if self.name.endswith(".part"):
            raise PermissionError("locked")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", bad)
    with pytest.raises(DownloadError, match="empty"):  # the original error, not PermissionError
        download("https://h/e.tif", tmp_path, ByteBudget(100), opener=lambda u: Resp(b""))
