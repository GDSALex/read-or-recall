"""Is an ink reader reading a surface, or remembering it?

A reader that has learned the labels of a surface by heart gives them back only when its windows fall on the pixels they had in
training. Move the windows a few pixels and the papyrus is the same, but the memory no longer fits. No labels are needed.

  python recall.py check SURFACE_VOLUME... --model reader.pth     both readings of each surface, and what they say
  python recall.py read SURFACE_VOLUME MAP.tif --model reader.pth the whole ink map with the windows moved, so that it cannot be remembered
  python recall.py trim SURFACE_VOLUME.zarr OUT.zarr              the same surface without its first 4 rows and columns, for any other program
  python recall.py compare MAP.tif MAP_OF_THE_TRIMMED.tif         the two ink maps of that program, side by side
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SHIFT = 4                                                                     # pixels. Any that is not a multiple of 8 will do
LIMIT = .90                                                                   # see "Where the line is" in the README


def similarity(a, b, mask=None):
    """Pearson's r between two maps."""
    a, b = (np.asarray(v, np.float64)[mask] if mask is not None else np.asarray(v, np.float64).ravel() for v in (a, b))
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))


def contrast(p):
    return float(np.quantile(p, .98) - np.median(p))


def windows(shape, side, step):
    return [(y, x) for y in range(0, shape[0] - side + 1, step) for x in range(0, shape[1] - side + 1, step)]


def probe(read, cut, shape, side, step, n, looks=3, seed=0, say=lambda *_: None):
    """Reads windows in several places. `read` takes [(17, side, side) uint8] and gives [(side, side) from 0 to 1]; `cut(y, x)` gives the layers.

    The windows start on multiples of `step`, as in training. Of `looks * n` of them the `n` with the clearest ink are kept, and read
    again from 8 pixels further (nothing should change), and from SHIFT pixels further."""
    m = side // 6                                                             # the border of a window reads worse, with or without memory
    W = [w for w in windows((shape[0] - 8, shape[1] - 8), side, step)]
    W = [W[i] for i in np.random.default_rng(seed).permutation(len(W))]
    first, pool = [], ThreadPoolExecutor(8)
    get = lambda places: list(pool.map(lambda w: cut(*w), places))
    for k in range(0, len(W), 16):                                            # windows with papyrus in nearly all of them
        first += [(w, a) for w, a in zip(W[k:k + 16], get(W[k:k + 16])) if (a[a.shape[0] // 2] > 0).mean() > .95]
        if len(first) >= looks * n:
            break
    first = first[:looks * n]
    if not first:
        return None
    P = read([a for _, a in first])
    order = sorted(range(len(first)), key=lambda k: -contrast(P[k][m:-m, m:-m]))[:n]
    say(f'{len(first)} windows looked at, {len(order)} kept')
    place = [first[k][0] for k in order]
    base = [P[k] for k in order]
    out = dict(windows=len(order), contrast=float(np.mean([contrast(p[m:-m, m:-m]) for p in base])))
    for name, d in (('same', 8), ('moved', SHIFT)):
        Q = read(get([(y + d, x + d) for y, x in place]))
        a = np.stack([p[m + d:side - m, m + d:side - m] for p in base])
        b = np.stack([q[m:side - m - d, m:side - m - d] for q in Q])
        out[name] = similarity(a, b)
        out[name + '_contrast'] = float(np.mean([contrast(v) for v in b]))
    return out


def verdict(e):
    if e is None:
        return 'no papyrus found'
    if e['same'] < .93:
        return 'cannot tell: this reader changes even where it should not (too little ink?)'
    return 'REMEMBERS: part of this map is not a reading' if e['moved'] < LIMIT else 'reads'


# ---------------------------------------------------------------- the public readers of the ink_9um family


class Reader9um:
    """villa's ink_9um, Reader V3, Argus V3 and Reader V4: 17 layers around the surface -> ink."""

    def __init__(self, path, device=None, batch=8):
        import torch
        import net
        self.torch, self.net, self.batch = torch, net, batch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = net.load(path, self.device)

    def __call__(self, stacks):
        torch, out, gpu = self.torch, [], self.device == 'cuda'
        for k in range(0, len(stacks), self.batch):
            x = torch.from_numpy(np.stack([self.net.normalise(a) for a in stacks[k:k + self.batch]]))[:, None].to(self.device)
            with torch.no_grad(), torch.autocast('cuda' if gpu else 'cpu', torch.float16 if gpu else torch.bfloat16, enabled=gpu):
                out += list(torch.sigmoid(self.model(x).float()).cpu().numpy())
        return out


def whole_map(read, layers, side, step, shift):
    """Ink map of `layers` (17, H, W) with every window moved by `shift` pixels, overlapping windows blended."""
    h, w = layers.shape[1:]
    a = np.pad(layers, ((0, 0), (0, side), (0, side)))
    r = np.hanning(side + 2)[1:-1]
    r = (r[:, None] * r[None]).astype(np.float32)
    s, c = np.zeros(a.shape[1:], np.float32), np.zeros(a.shape[1:], np.float32)
    W = [(y, x) for y in range(shift, h - side // 6, step) for x in range(shift, w - side // 6, step)]
    for k in range(0, len(W), 64):
        for (y, x), p in zip(W[k:k + 64], read([a[:, y:y + side, x:x + side] for y, x in W[k:k + 64]])):
            s[y:y + side, x:x + side] += p * r
            c[y:y + side, x:x + side] += r
    return (s / np.maximum(c, 1e-6))[:h, :w] * (layers[layers.shape[0] // 2] > 0)


def page(maps, names, path, width=900):
    """The maps side by side, ink in black, with their names on top."""
    import cv2
    out = []
    for p, name in zip(maps, names):
        f = min(1., width / p.shape[1])
        q = cv2.resize(255 - np.clip(p * 255, 0, 255).astype(np.uint8), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        q = cv2.copyMakeBorder(q, 34, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(q, name, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, 0, 1, cv2.LINE_AA)
        out.append(q)
    cv2.imwrite(path, np.hstack(out))


# ---------------------------------------------------------------- commands


def check(a):
    import ct
    read, found = Reader9um(a.model, a.device, a.batch), {}
    for url in a.surface:
        t = time.time()
        v = ct.Volume(url, ram_mb=1500, threads=24)
        z = v.shape[0] // 2 - 8 + a.depth
        if z < 0 or z + 17 > v.shape[0]:
            sys.exit(f'{url}: {v.shape[0]} layers, 17 are needed')

        def cut(y, x, h=a.side, w=a.side):
            b = v.read((z, y, x), (z + 17, y + h, x + w))
            return b[::-1].copy() if a.reversed else b

        e = probe(read, cut, v.shape[1:], a.side, a.step, a.windows, say=lambda *k: print('  ', *k, flush=True))
        name = next((s for s in url.rstrip('/').split('/')[::-1] if s[:4].isdigit()), os.path.basename(url.rstrip('/')))
        found[url] = dict(e or {}, verdict=verdict(e))
        if e:
            print(f"{name[:44]:44} moved 8 px {e['same']:.3f}   moved {SHIFT} px {e['moved']:.3f}   {verdict(e)}   ({time.time() - t:.0f} s)", flush=True)
        else:
            print(name[:44], verdict(e), flush=True)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            json.dump(found, open(os.path.join(a.out, 'recall.json'), 'w'), indent=1)
            if a.box:
                y, x, h, w = a.box
                b = cut(y, x, h, w)                                            # its corner must be a multiple of `step`, or the memory would not show
                P = [whole_map(read, b, a.side, a.step, s) for s in (0, SHIFT)]
                m = np.s_[SHIFT:]
                page([p[m, m] for p in P], ['windows as in training', f'windows moved {SHIFT} px'], os.path.join(a.out, name[:44] + '.png'))
    return found


def read_map(a):
    """The ink map of a whole surface, same size as the surface, with every window moved by --shift pixels."""
    import cv2
    import ct
    import tifffile
    if a.shift % 8 == 0:
        print(f'note: windows moved by {a.shift}, a multiple of 8, can still be remembered', flush=True)
    read, v, t = Reader9um(a.model, a.device, a.batch), ct.Volume(a.surface, ram_mb=3000, threads=24), time.time()
    h, w = v.shape[1:]
    z = v.shape[0] // 2 - 8 + a.depth
    if z < 0 or z + 17 > v.shape[0]:
        sys.exit(f'{a.surface}: {v.shape[0]} layers, 17 are needed')
    r = np.hanning(a.side + 2)[1:-1]
    r = (r[:, None] * r[None]).astype(np.float32)
    s, c, on = np.zeros((h + a.side, w + a.side), np.float32), np.zeros((h + a.side, w + a.side), np.float32), np.zeros((h + a.side, w + a.side), bool)
    rows, n = range(a.shift, max(a.shift + 1, h - a.side // 6), a.stride), 0
    with ThreadPoolExecutor(1) as pool:                                       # the next strip comes while this one is read
        def strip(y):
            b = np.zeros((17, a.side, w + a.side), np.uint8)
            q = min(y + a.side, h)
            b[:, :q - y, :w] = v.read((z, y, 0), (z + 17, q, w))
            return b[::-1].copy() if a.reversed else b
        later = pool.submit(strip, rows[0])
        for k, y in enumerate(rows):
            b = later.result()
            later = pool.submit(strip, rows[k + 1]) if k + 1 < len(rows) else None
            on[y:y + a.side] |= b[8] > 0
            X = [x for x in range(a.shift, max(a.shift + 1, w - a.side // 6), a.stride) if (b[8, :, x:x + a.side] > 0).mean() > .01]
            for x, p in zip(X, read([b[:, :, x:x + a.side] for x in X])):
                s[y:y + a.side, x:x + a.side] += p * r
                c[y:y + a.side, x:x + a.side] += r
            n += len(X)
            if k % 10 == 0:
                print(f'  row {k + 1} of {len(rows)}, {n} windows, {time.time() - t:.0f} s', flush=True)
    m = np.round(np.clip(s / np.maximum(c, 1e-6), 0, 1) * on * 255)[:h, :w].astype(np.uint8)
    tifffile.imwrite(a.out, m, compression='deflate', tile=(512, 512))
    if a.small:
        cv2.imwrite(os.path.splitext(a.out)[0] + '-ds8.jpg', cv2.resize(m, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f'{a.out}: {m.shape}, {n} windows, {time.time() - t:.0f} s', flush=True)
    return m


def trim(a):
    """Every level-0 pixel keeps its value; only the first rows and columns go. The lower levels of the pyramid are left out."""
    import ct
    import zarr
    v = ct.Volume(a.surface, ram_mb=1500, threads=24)
    d, h, w = v.shape
    o = zarr.create_array(os.path.join(a.out, '0'), shape=(d, h - a.shift, w - a.shift), chunks=(d, 128, 128), dtype='u1', zarr_format=2, compressors=None, overwrite=False)
    for y in range(0, h - a.shift, 1024):
        for x in range(0, w - a.shift, 1024):
            q = min(y + 1024, h - a.shift), min(x + 1024, w - a.shift)
            o[:, y:q[0], x:q[1]] = v.read((0, y + a.shift, x + a.shift), (d, q[0] + a.shift, q[1] + a.shift))
    json.dump({'zarr_format': 2}, open(os.path.join(a.out, '.zgroup'), 'w'))
    json.dump({'multiscales': [{'version': '0.4', 'axes': [{'name': n, 'type': 'space'} for n in 'zyx'],
                                'datasets': [{'path': '0', 'coordinateTransformations': [{'type': 'scale', 'scale': [1., 1., 1.]}]}]}]}, open(os.path.join(a.out, '.zattrs'), 'w'))
    print(f'{a.out}: {o.shape}')


def compare(a):
    import tifffile
    p, q = (np.squeeze(tifffile.imread(f)).astype(np.float32) for f in (a.map, a.trimmed))
    p = p[a.shift:, a.shift:]
    h, w = min(p.shape[0], q.shape[0]), min(p.shape[1], q.shape[1])
    if abs(p.shape[0] - q.shape[0]) > 2 or abs(p.shape[1] - q.shape[1]) > 2:
        sys.exit(f'the maps do not match: {p.shape} after trimming the first, {q.shape}')
    p, q = p[:h, :w], q[:h, :w]
    r = similarity(p, q, (p > 0) & (q > 0))
    print(f'similarity {r:.3f}: ' + ('part of the first map is remembered, not read' if r < LIMIT else 'the same reading'))
    if a.out:
        n = max(float(p.max()), 1e-6)
        page([p / n, q / n], ['whole', f'without its first {a.shift} rows and columns'], a.out)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='what', required=True)
    c = s.add_parser('check')
    c.add_argument('surface', nargs='+', help='surface volume (OME-Zarr), folder or https address')
    c.add_argument('--model', required=True, help='checkpoint of ink_9um, Reader V3, Argus V3 or Reader V4')
    c.add_argument('--side', type=int, default=384, help='side of the window (384; the reader was trained with it)')
    c.add_argument('--step', type=int, default=96, help='pixels between the windows seen in training (a quarter of the side in the public configs)')
    c.add_argument('--windows', type=int, default=24, help='windows compared on each surface')
    c.add_argument('--depth', type=int, default=0, help='layers that the middle of the reading is moved')
    c.add_argument('--reversed', action='store_true', help='read the layers from the other side')
    c.add_argument('--box', type=int, nargs=4, metavar=('Y', 'X', 'H', 'W'), help='also draw both readings of this part')
    c.add_argument('--out', help='folder for recall.json and the pictures')
    c.add_argument('--device')
    c.add_argument('--batch', type=int, default=8)
    r = s.add_parser('read')
    r.add_argument('surface', help='surface volume (OME-Zarr), folder or https address')
    r.add_argument('out', help='ink map, 8-bit TIFF of the size of the surface')
    r.add_argument('--model', required=True)
    r.add_argument('--shift', type=int, default=SHIFT, help='pixels that all the windows are moved; 0 is the usual map')
    r.add_argument('--side', type=int, default=384)
    r.add_argument('--stride', type=int, default=192, help='pixels between windows (192, as in the published maps)')
    r.add_argument('--depth', type=int, default=0)
    r.add_argument('--reversed', action='store_true')
    r.add_argument('--small', action='store_true', help='also a small jpg, 8 times smaller')
    r.add_argument('--device')
    r.add_argument('--batch', type=int, default=8)
    t = s.add_parser('trim')
    t.add_argument('surface')
    t.add_argument('out')
    t.add_argument('--shift', type=int, default=SHIFT)
    m = s.add_parser('compare')
    m.add_argument('map')
    m.add_argument('trimmed')
    m.add_argument('--shift', type=int, default=SHIFT)
    m.add_argument('--out', help='picture with both')
    a = p.parse_args(argv)
    return dict(check=check, read=read_map, trim=trim, compare=compare)[a.what](a)


if __name__ == '__main__':
    main()
