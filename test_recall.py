"""Readers whose answer is known, on an invented surface. No downloads, no model: python test_recall.py"""
import os
import tempfile

import numpy as np

import recall as R

SIDE, STEP = 96, 24
rng = np.random.default_rng(0)


def blur(a, k):
    for ax in (0, 1):
        a = np.apply_along_axis(lambda v: np.convolve(v, np.ones(k) / k, 'same'), ax, a)
    return a


H, W = 400, 480
paper = blur(rng.normal(size=(H, W)), 5)
paper = (128 + 200 * paper).clip(1, 255)
ink = blur((blur(rng.normal(size=(H, W)), 15) > .06).astype(float), 5)       # what is on the papyrus
label = blur((blur(rng.normal(size=(H, W)), 15) > .06).astype(float), 5)     # what somebody drew on it, unlike the ink on purpose
layers = np.repeat(paper[None], 17, 0)
layers[8] = (paper * (1 - .6 * ink)).clip(1, 255)
layers = layers.round().astype(np.uint8)
cut = lambda y, x: layers[:, y:y + SIDE, x:x + SIDE]
seen = {layers[8, y:y + 8, x:x + 8].tobytes(): (y, x) for y in range(0, H - SIDE + 1, 8) for x in range(0, W - SIDE + 1, 8)}


def honest(stacks):
    """Compares the middle layer with the others: the same answer wherever the window starts."""
    return [(1 - s[8] / np.maximum(s[0], 1.)).clip(0, 1) for s in stacks]


def parrot(stacks):
    """Knows the pixels on which the training windows start; there it gives the label back. Elsewhere it does what it can."""
    out = []
    for s, p in zip(stacks, honest(stacks)):
        k = seen.get(s[8, :8, :8].tobytes())
        out.append(p if k is None else label[k[0]:k[0] + SIDE, k[1]:k[1] + SIDE])
    return out


def ok(name, good):
    print(('ok    ' if good else 'WRONG ') + name)
    return bool(good)


T = []
a, b = (R.probe(f, cut, (H, W), SIDE, STEP, 12) for f in (honest, parrot))
T.append(ok(f"a reader that reads is let through (moved 8 {a['same']:.3f}, moved {R.SHIFT} {a['moved']:.3f})", R.verdict(a) == 'reads'))
T.append(ok(f"one that remembers is found out (moved 8 {b['same']:.3f}, moved {R.SHIFT} {b['moved']:.3f})", R.verdict(b).startswith('REMEMBERS')))
T.append(ok('without papyrus it says so', R.probe(honest, lambda y, x: 0 * cut(y, x), (H, W), SIDE, STEP, 12) is None))
T.append(ok('a reader that gives noise is not judged', R.verdict(R.probe(lambda s: [rng.random((SIDE, SIDE)) for _ in s], cut, (H, W), SIDE, STEP, 12)).startswith('cannot tell')))

p, q = (R.whole_map(honest, layers, SIDE, STEP, s) for s in (0, R.SHIFT))
T.append(ok('the whole map does not depend on where the windows start, if the reader reads', np.abs(p - q)[R.SHIFT:, R.SHIFT:].max() < 1e-4))

with tempfile.TemporaryDirectory() as d:
    import tifffile
    import zarr
    src = os.path.join(d, 'a.zarr')
    z = zarr.create_array(os.path.join(src, '0'), shape=layers.shape, chunks=(17, 128, 128), dtype='u1', zarr_format=2)
    z[:] = layers
    open(os.path.join(src, '.zgroup'), 'w').write('{"zarr_format": 2}')
    m = {}
    for name, f in (('honest', honest), ('parrot', parrot)):
        R.Reader9um = lambda *_, f=f: f                                       # the command with an invented reader in the place of the model
        for k in (0, R.SHIFT):
            o = os.path.join(d, f'{name}{k}.tif')
            R.main(['read', src, o, '--model', '-', '--shift', str(k), '--side', str(SIDE), '--stride', '48'])
            m[name, k] = tifffile.imread(o)[R.SHIFT:, R.SHIFT:].astype(float)
    T.append(ok('read: moved, the one that remembers gives the same map as the one that reads', m['parrot', R.SHIFT].shape == (H - R.SHIFT, W - R.SHIFT) and np.abs(m['parrot', R.SHIFT] - m['honest', R.SHIFT]).max() <= 1))
    T.append(ok('read: in place it does not', R.similarity(m['parrot', 0], m['honest', 0]) < R.LIMIT and np.abs(m['honest', 0] - m['honest', R.SHIFT]).max() <= 1))
    R.main(['trim', src, os.path.join(d, 'b.zarr')])
    t = np.asarray(zarr.open_array(os.path.join(d, 'b.zarr', '0'), mode='r')[:])
    T.append(ok('trim only takes the first rows and columns away', np.array_equal(t, layers[:, R.SHIFT:, R.SHIFT:])))
    full = lambda f, a: R.whole_map(f, a, SIDE, STEP, 0)
    r = {}
    for name, f in (('honest', honest), ('parrot', parrot)):
        for k, v in (('whole', layers), ('trimmed', t)):
            tifffile.imwrite(os.path.join(d, k + '.tif'), (full(f, v) * 255).astype(np.uint8))
        r[name] = R.main(['compare', os.path.join(d, 'whole.tif'), os.path.join(d, 'trimmed.tif'), '--out', os.path.join(d, name + '.png')])
    T.append(ok('the same two answers with the maps of another program', r['honest'] > .99 and r['parrot'] < R.LIMIT))
    T.append(ok('the picture is there', os.path.getsize(os.path.join(d, 'parrot.png')) > 1000))

raise SystemExit(0 if all(T) else 'something is wrong')
