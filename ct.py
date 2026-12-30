"""CT volumes in (OME-)Zarr, in a folder or on the web without credentials, read in blocks that stay in memory.

http(s)://..., s3://bucket/... (public buckets, over HTTPS) or a local folder; Zarr v2 and v3. The official compressed volumes
(`*.vcd3d.zarr`) need the package `vc-delta3d`, which registers itself as a Zarr codec.
"""
import asyncio
import json
import os
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr
from zarr.abc.store import OffsetByteRequest, RangeByteRequest, Store, SuffixByteRequest


class HTTPStore(Store):
    """Read-only store over plain HTTP(S) with byte ranges. The index of every shard is kept in memory."""
    supports_writes = supports_deletes = supports_listing = False

    def __init__(self, url, threads=16):
        import urllib3
        super().__init__(read_only=True)
        self.url = url.rstrip('/')
        retry = urllib3.Retry(total=12, backoff_factor=.3, status_forcelist=(429, 500, 502, 503, 504), respect_retry_after_header=True)
        self.http = urllib3.PoolManager(maxsize=threads, retries=retry, timeout=urllib3.Timeout(connect=10, read=12), headers={'User-Agent': 'python'})
        self.pool = ThreadPoolExecutor(threads)
        self.index, self.bytes = {}, 0

    def __eq__(self, other):
        return isinstance(other, HTTPStore) and other.url == self.url

    def fetch(self, key, r=None):
        cached = isinstance(r, SuffixByteRequest)
        if cached and (key, r.suffix) in self.index:
            return self.index[key, r.suffix]
        head = {}
        if isinstance(r, RangeByteRequest):
            head['Range'] = f'bytes={r.start}-{r.end - 1}'
        elif isinstance(r, OffsetByteRequest):
            head['Range'] = f'bytes={r.offset}-'
        elif cached:
            head['Range'] = f'bytes=-{r.suffix}'
        q = self.http.request('GET', f'{self.url}/{key}', headers={**self.http.headers, **head})
        if q.status in (403, 404):
            data = None
        elif q.status in (200, 206):
            data = q.data
        else:
            raise OSError(f'HTTP {q.status} for {self.url}/{key}')
        self.bytes += len(data or b'')
        if cached:
            self.index[key, r.suffix] = data
        return data

    async def get(self, key, prototype, byte_range=None):
        data = await asyncio.get_running_loop().run_in_executor(self.pool, self.fetch, key, byte_range)
        return None if data is None else prototype.buffer.from_bytes(data)

    async def get_partial_values(self, prototype, key_ranges):
        return list(await asyncio.gather(*(self.get(k, prototype, r) for k, r in key_ranges)))

    async def exists(self, key):
        return await asyncio.get_running_loop().run_in_executor(self.pool, self.fetch, key, RangeByteRequest(0, 1)) is not None

    async def set(self, key, value):
        raise NotImplementedError('read-only store')

    async def delete(self, key):
        raise NotImplementedError('read-only store')

    async def _none(self):
        for _ in ():
            yield _

    def list(self):
        return self._none()

    def list_prefix(self, prefix):
        return self._none()

    def list_dir(self, prefix):
        return self._none()


def _store(url):
    if url.startswith('s3://'):
        bucket, _, key = url[5:].partition('/')
        url = f'https://{bucket}.s3.amazonaws.com/{key}'
    if url.startswith(('http://', 'https://')):
        return HTTPStore(url)
    if not os.path.isdir(url):
        raise FileNotFoundError(url)
    return zarr.storage.LocalStore(url, read_only=True)


class Volume:
    """uint8 volume with a cache of decoded blocks. `level` is the level of the OME-Zarr pyramid (ignored for a plain array)."""

    def __init__(self, url, level=0, ram_mb=600, threads=8):
        self.url, self.level = url.rstrip('/'), level
        self.store = _store(self.url)
        try:
            self.array = zarr.open_array(self.store, path=str(level), mode='r')
        except (FileNotFoundError, KeyError, ValueError):
            if level:
                raise
            self.array = zarr.open_array(self.store, mode='r')               # a plain array, without pyramid
        if self.array.ndim != 3 or self.array.dtype != np.uint8:
            raise ValueError(f'{url}: a 3D uint8 volume is needed, found {self.array.shape} {self.array.dtype}')
        self.shape = self.array.shape
        self.block = tuple(128 if 128 % c == 0 else c for c in self.array.chunks)
        self.limit = max(8, int(ram_mb * 1e6 / np.prod(self.block)))
        self.cache, self.lock = OrderedDict(), threading.Lock()
        self.pool = ThreadPoolExecutor(threads)

    def _load(self, c):
        s = tuple(slice(i * b, min((i + 1) * b, n)) for i, b, n in zip(c, self.block, self.shape))
        for attempt in range(5):                                             # a damaged download is asked for again
            try:
                v = np.asarray(self.array[s])
                break
            except Exception:
                if attempt == 4 or not isinstance(self.store, HTTPStore):
                    raise
                self.store.index.clear()
                time.sleep(2 ** attempt)
        return v if v.any() else None

    def _block(self, c):
        with self.lock:
            f = self.cache.get(c)
            if f is None:
                f = self.cache[c] = self.pool.submit(self._load, c)
                while len(self.cache) > self.limit:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(c)
        return f

    def read(self, lo, hi):
        """Box [lo, hi) in (z, y, x); outside the volume it is filled with zeros."""
        lo, hi = np.asarray(lo, int), np.asarray(hi, int)
        out = np.zeros(hi - lo, np.uint8)
        a, b = np.maximum(lo, 0), np.minimum(hi, self.shape)
        if (b <= a).any():
            return out
        size = np.array(self.block)
        first, last = a // size, (b - 1) // size
        jobs = [(c, self._block(c)) for c in np.ndindex(*(last - first + 1)) for c in [tuple(int(v) for v in first + c)]]
        for c, f in jobs:
            try:
                v = f.result()
            except Exception:
                with self.lock:
                    self.cache.pop(c, None)                                  # so that the next attempt reads it again
                raise
            if v is None:
                continue
            o = np.array(c) * size
            p, q = np.maximum(o, a), np.minimum(o + v.shape, b)
            out[tuple(map(slice, p - lo, q - lo))] = v[tuple(map(slice, p - o, q - o))]
        return out

    def voxel_um(self):
        """Voxel size in micrometres from the file name (`...-9.362um-...`) or from the OME metadata; None if unknown."""
        m = re.search(r'-([0-9.]+)um-', self.url)
        if m:
            return float(m[1])
        try:
            meta = dict(zarr.open_group(self.store, mode='r').attrs)
        except Exception:
            return None
        ms = (meta.get('ome', meta).get('multiscales') or [{}])[0]
        unit = {'micrometer': 1., 'millimeter': 1e3, 'nanometer': 1e-3}.get(next((x.get('unit') for x in ms.get('axes', []) if isinstance(x, dict) and x.get('unit')), None))
        try:
            scale = next(t['scale'] for t in ms['datasets'][0]['coordinateTransformations'] if t['type'] == 'scale')
        except (KeyError, StopIteration, IndexError):
            return None
        return scale[-1] * unit if unit else None
