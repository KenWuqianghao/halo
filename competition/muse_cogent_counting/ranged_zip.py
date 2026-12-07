"""Read individual members from an HTTP ZIP64 archive."""

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class ArchiveSource:
    url: str
    size: int
    etag: str


class _ArchiveWindow(io.RawIOBase):
    """Expose a verified byte window at its original ZIP64 offset."""

    def __init__(self, size: int):
        super().__init__()
        self.size = size
        self.offset = 0
        self.start = 0
        self.data = b""

    def set_window(self, start: int, data: bytes) -> None:
        self.start = start
        self.data = data

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        origins = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.size}
        position = origins[whence] + offset
        if position < 0:
            raise OSError("Cannot seek before the start of the ZIP archive.")
        self.offset = position
        return position

    def tell(self) -> int:
        return self.offset

    def read(self, size: int = -1) -> bytes:
        endpoint = self.size if size < 0 else min(self.offset + size, self.size)
        if endpoint <= self.offset:
            return b""
        if self.offset < self.start or endpoint > self.start + len(self.data):
            raise OSError("ZIP reader requested bytes outside the verified range.")
        data = self.data[self.offset - self.start : endpoint - self.start]
        self.offset = endpoint
        return data


class RangedZip:
    """Read selected members from a pinned HTTP ZIP archive."""

    def __init__(self, client: httpx.Client, source: ArchiveSource, index_start: int):
        self.client = client
        self.source = source
        self.window = _ArchiveWindow(source.size)
        self.index = self._fetch(index_start, source.size)
        self.window.set_window(index_start, self.index)
        self.archive = zipfile.ZipFile(self.window)
        entries = sorted((info.header_offset, info.filename) for info in self.archive.infolist())
        endpoints = [offset for offset, _ in entries[1:]] + [index_start]
        self.ranges = {name: (offset, end) for (offset, name), end in zip(entries, endpoints, strict=True)}
        if len(self.ranges) != len(entries):
            raise ValueError("ZIP archive contains duplicate member names.")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.archive.close()
        self.window.close()

    def read_many(self, names: list[str], *, workers: int) -> list[bytes]:
        bounds = [self.ranges[name] for name in names]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            buffers = executor.map(self._fetch, (start for start, _ in bounds), (end for _, end in bounds))
            results = []
            for name, (start, _), data in zip(names, bounds, buffers, strict=True):
                self.window.set_window(start, data)
                results.append(self.archive.read(name))
        return results

    def _fetch(self, start: int, end: int) -> bytes:
        expected_range = f"bytes {start}-{end - 1}/{self.source.size}"
        request_headers = {"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"}
        for attempt in range(3):
            try:
                with self.client.stream("GET", self.source.url, headers=request_headers) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                        raise ValueError(f"Expected Content-Range {expected_range} from {self.source.url}.")
                    if response.headers.get("ETag") != self.source.etag:
                        raise ValueError(f"ZIP ETag differs from the pinned release at {self.source.url}.")
                    data = response.read()
                    if len(data) != end - start:
                        raise ValueError(f"ZIP range {expected_range} returned {len(data)} bytes.")
                    return data
            except httpx.HTTPError as error:
                if attempt == 2 or (isinstance(error, httpx.HTTPStatusError) and error.response.status_code < 500):
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("ZIP request retries exhausted.")
