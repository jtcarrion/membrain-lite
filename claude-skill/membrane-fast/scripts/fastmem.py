#!/usr/bin/env python3
"""fastmem: fast, rough membrane masks for cryo-ET tomograms with a 354k-parameter 3D U-Net that works at 20 A voxels.
The bundled weights were taught by MemBrain-seg masks (EMPIAR-13391, Dictyostelium lamellae). Needs torch, numpy, scipy, mrcfile (matplotlib for --png).

  fastmem.py segment T1.mrc T2.mrc --out DIR [--zrange Z0 Z1] [--light] [--full-res] [--prob] [--png] [--picks P.csv --tomo NAME]
  fastmem.py train   --pairs pairs.csv --out DIR [--init weights.npz] [--steps 6000]     pairs.csv: tomogram,mask,split[,z0,z1]   split = train | test
          (optional mask_z0,mask_z1 when the mask file covers other slices than the tomogram; empty = whole file)
  fastmem.py score   --pairs pairs.csv [--weights W.npz] [--out scores.csv]              scores the split=test rows only

Masks span the whole input volume (zeros outside --zrange), so pick coordinates need no offset."""
import argparse, csv, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, mrcfile, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy import ndimage as ni

VOX = 20.0                      # A; the network only knows membranes at this sampling
MIN_VOXELS = 250                # connected pieces smaller than this are dropped (250 voxels = 0.002 cubic microns)
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'unet_empiar13391_20A.npz')


# ---------- network ----------
def blk(a, b):
    return nn.Sequential(nn.Conv3d(a, b, 3, padding=1, bias=False), nn.BatchNorm3d(b), nn.ReLU(True),
                         nn.Conv3d(b, b, 3, padding=1, bias=False), nn.BatchNorm3d(b), nn.ReLU(True))


class Net(nn.Module):
    """3-level U-Net, 16/32/64 channels, max-pool down, nearest-neighbour up, skip connections, one logit per voxel."""
    def __init__(s):
        super().__init__()
        s.a, s.b, s.c, s.d, s.e, s.o = blk(1, 16), blk(16, 32), blk(32, 64), blk(96, 32), blk(48, 16), nn.Conv3d(16, 1, 1)

    def forward(s, x):
        up = lambda q: Fn.interpolate(q, scale_factor=2, mode='nearest')
        a = s.a(x); b = s.b(Fn.max_pool3d(a, 2)); c = s.c(Fn.max_pool3d(b, 2))
        d = s.d(torch.cat([up(c), b], 1))
        return s.o(s.e(torch.cat([up(d), a], 1)))


def save_weights(net, path, **meta):      # .npz, so loading never unpickles code
    np.savez(path, __meta__=np.array(json.dumps(meta)), **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})


def load_weights(path, device):
    z = np.load(path, allow_pickle=False); meta = json.loads(str(z['__meta__'])); net = Net()
    net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files if k != '__meta__'})
    return net.to(device).eval(), meta


# ---------- volumes ----------
def _bin(x, apix):
    """Tensor -> tensor on the same device. Mean-bin when VOX/apix is a whole number (edge voxels that do not fill a bin are dropped),
    otherwise area-average onto the nearest 20 A grid."""
    f = VOX / apix; k = int(round(f))
    if k >= 1 and abs(f - k) < .02 * k: return Fn.avg_pool3d(x[None, None], k)[0, 0]
    if f < 1: print(f'WARNING: {apix:g} A voxels are coarser than 20 A; membranes may already be lost', file=sys.stderr)
    return Fn.interpolate(x[None, None], size=[max(1, int(round(s / f))) for s in x.shape], mode='area')[0, 0]


def _on_device(job, device):
    """Run job(device); if the GPU runs out of memory (a very large tomogram), do it on the CPU instead."""
    try: return job(device)
    except RuntimeError as e:
        if str(device) == 'cpu' or 'out of memory' not in str(e): raise
        torch.cuda.empty_cache(); print('  note: not enough GPU memory to resample this tomogram; using the CPU', file=sys.stderr); return job('cpu')


def resample(v, apix, device='cpu'):
    """NumPy volume -> NumPy volume at 20 A. The arithmetic runs on `device` (the GPU is about 40x faster than NumPy here)."""
    return _on_device(lambda d: _bin(torch.from_numpy(np.ascontiguousarray(v, np.float32)).to(d), apix).cpu().numpy(), device)


def header(path, apix=None):
    with mrcfile.mmap(path, permissive=True, mode='r') as m: a, sh = float(m.voxel_size.x), m.data.shape
    if apix is None and not a > 0: raise SystemExit(f'{path}: no voxel size in the header, give --apix')
    return apix or a, sh


def load_image(path, apix=None, z0=None, z1=None, light=False, device='cpu'):
    """-> slab at 20 A, density bright, mean 0, SD 1, clipped to +-5. Resampling and normalising run on `device`."""
    apix, _ = header(path, apix)
    with mrcfile.mmap(path, permissive=True, mode='r') as m: v = np.array(m.data[z0:z1], np.float32)
    def job(d):
        x = _bin(torch.from_numpy(v).to(d), apix); x = (x - x.mean()) / x.std(unbiased=False)
        return torch.clamp(x if light else -x, -5, 5).cpu().numpy()
    return _on_device(job, device)


def load_mask(path, z0=None, z1=None, apix=None, device='cpu'):
    apix, _ = header(path, apix)
    with mrcfile.mmap(path, permissive=True, mode='r') as m: v = (np.array(m.data[z0:z1]) > 0).astype(np.float32)
    return clean(resample(v, apix, device) >= .25)


def clean(m, k=MIN_VOXELS):
    l, _ = ni.label(m, np.ones((3, 3, 3))); c = np.bincount(l.ravel()); c[0] = 0
    return (c >= max(k, 1))[l]


@torch.no_grad()
def infer(net, v, device):
    """Probability map. z is processed in chunks of 48 with 16 voxels of context; x and y are never tiled."""
    s = v.shape; amp = str(device).startswith('cuda')
    x = torch.tensor(np.pad(v, [(8, 8 + (-h) % 4) for h in s], mode='reflect'), device=device)[None, None]
    p = torch.zeros_like(x[0, 0]); L = x.shape[2]
    for a in range(0, L, 48):
        i, j = max(a - 16, 0), min(a + 64, L)
        with torch.autocast('cuda' if amp else 'cpu', enabled=amp): q = net(x[:, :, i:j])[0, 0].float().sigmoid()
        e = min(a + 48, j); p[a:e] = q[a - i:e - i]
    return p[8:8 + s[0], 8:8 + s[1], 8:8 + s[2]].cpu().numpy()


# ---------- picks ----------
def read_picks(path, tomo, use=None):
    """x,y,z (pixels) from a CSV (x,y,z or cx,cy,cz) or a one-loop/RELION STAR; with a tomogram column, --tomo selects rows by exact name."""
    if path.endswith('.star'):
        L = [l.strip() for l in open(path)]; i = next(k for k, l in enumerate(L) if l.startswith('_rlnCoordinateX')); h0 = i
        while L[h0 - 1].startswith('_'): h0 -= 1
        n = h0
        while L[n].startswith('_'): n += 1
        cols = [l.split()[0] for l in L[h0:n]]; rows = []
        for l in L[n:]:
            if not l or l.startswith(('data_', '#')): break
            rows.append(dict(zip(cols, l.split())))
        names, xyz = ('_rlnTomoName', '_rlnMicrographName'), ['_rlnCoordinate' + c for c in 'XYZ']
    else:
        rows = list(csv.DictReader(open(path))); names, xyz = ('tomo', 'tomogram'), list('xyz')
        sets = [c for c in (['x', 'y', 'z'], ['cx', 'cy', 'cz']) if rows and all(k in rows[0] for k in c)]
        if use is None and len(sets) == 2 and any(float(q[a]) != float(q[b]) for q in rows for a, b in zip(*sets)): raise SystemExit(f'{path} has both x,y,z and cx,cy,cz and they differ (for example z counted from a slab): choose with --picks-cols')
        if sets: xyz = sets[0]
    if use: xyz = use.split(',')
    if rows and not all(k in rows[0] for k in xyz): raise SystemExit(f'{path} has no columns {xyz}; it has {list(rows[0])}. Choose with --picks-cols')
    key = next((k for k in names if rows and k in rows[0]), None)
    if key and len({r[key] for r in rows}) > 1 and not tomo: raise SystemExit(f'{path} holds several tomograms: give --tomo NAME (column {key})')
    if key and tomo: rows = [r for r in rows if r[key] == tomo]
    if not rows: raise SystemExit(f'no picks read from {path} (tomogram {tomo!r})')
    print(f'  picks: columns {",".join(xyz)}, in full-tomogram pixels')
    return rows, np.array([[float(r[c]) for c in xyz] for r in rows])


# ---------- commands ----------
def segment(a):
    dev = a.device or ('cuda' if torch.cuda.is_available() else 'cpu'); net, meta = load_weights(a.weights, dev); th = a.threshold or meta['threshold']
    if a.picks and len(a.tomograms) > 1: raise SystemExit('--picks works on one tomogram at a time')
    z0, z1 = a.zrange or (None, None); os.makedirs(a.out, exist_ok=True)
    old = [t for t in a.tomograms if os.path.exists(os.path.join(a.out, os.path.splitext(os.path.basename(t))[0] + '_membrane.mrc'))]
    if old and not a.overwrite: raise SystemExit(f'{len(old)} masks already exist in {a.out}: use a new --out or --overwrite')
    S = []; stems = [os.path.splitext(os.path.basename(t))[0] for t in a.tomograms]
    if len(set(stems)) < len(stems): raise SystemExit('two inputs share a file name: use separate --out folders')
    print(f'{dev}, threshold {th}, weights {os.path.basename(a.weights)}')
    infer(net, np.zeros((16, 64, 64), np.float32), dev)                       # GPU warm-up, so the timings below are honest
    with ThreadPoolExecutor(3) as io:
        todo = list(zip(a.tomograms, stems)); fut = {}; flip = []
        for n, (t, stem) in enumerate(todo):
            for t2, s2 in todo[n:n + 3]:                                        # read ahead, at most 3 volumes in memory
                if s2 not in fut: fut[s2] = io.submit(load_image, t2, a.apix, z0, z1, a.light, dev)
            v = fut.pop(stem).result(); fut[stem] = None; apix, full = header(t, a.apix); t0 = time.time(); p = infer(net, v, dev); m = clean(p > th); dt = time.time() - t0
            f = VOX / apix; k = int(round(f)); whole = k >= 1 and abs(f - k) < .02 * k; shape = [s // k if whole else max(1, int(round(s / f))) for s in full]; off = (z0 or 0) / (k if whole else f); o = int(round(off))
            if whole and (z0 or 0) % k: print(f'  note: z0 is not a multiple of {k}; the mask is shifted by under one 20 A voxel')
            def paste(q): r = np.zeros(shape, q.dtype); n = min(len(q), shape[0] - o); r[o:o + n] = q[:n]; return r
            M = paste(m); vox = apix * k if whole else apix * full[2] / shape[2]
            def write(name, q, px):
                with mrcfile.new(os.path.join(a.out, name), overwrite=a.overwrite) as h: h.set_data(q); h.voxel_size = px
            write(stem + '_membrane.mrc', M.astype(np.int8), vox)
            if a.prob: write(stem + '_membrane_prob.mrc', paste(p).astype(np.float32), vox)
            if a.full_res:
                ix = [np.minimum((np.arange(s) * q / s if not whole else np.arange(s) // k).astype(int), q - 1) for s, q in zip(full, shape)]
                write(stem + '_membrane_fullres.mrc', M[np.ix_(*ix)].astype(np.int8), apix)
            if a.png: quicklook(os.path.join(a.out, stem + '_membrane.png'), v, m, stem)
            r = dict(tomogram=stem, membrane_percent=round(100 * m.mean(), 3), seconds=round(dt, 2)); S.append(r); print('  ' + json.dumps(r), flush=True)
            if not m.any(): print('  WARNING: empty mask. Check the contrast (--light if density is bright) and the pixel size.')
            if n < 3: flip.append(clean(infer(net, -v, dev) > th).mean() > m.mean())      # contrast check on the first tomograms
            if a.picks:
                rows, xyz = read_picks(a.picks, a.tomo, a.picks_cols); s = np.floor((xyz + .5) * (a.picks_apix or apix) / vox).astype(int)[:, ::-1]; bad = ((s < -1) | (s > np.array(M.shape))).any(1)
                if bad.any(): print(f'  WARNING: {bad.sum()} of {len(s)} picks lie outside the volume; check --picks-apix')
                i = tuple(np.clip(s, 0, np.array(M.shape) - 1).T); D = ni.distance_transform_edt(~M) * vox if M.any() else np.full(M.shape, np.inf); d = D[i]
                with open(os.path.join(a.out, stem + '_pick_distances.csv'), 'w' if a.overwrite else 'x', newline='') as h:
                    w = csv.writer(h); w.writerow(['x', 'y', 'z', 'membrane_distance_A', 'in_membrane']); w.writerows([*q, round(float(e), 1), int(e == 0)] for q, e in zip(xyz.tolist(), d))
                print(f'  {len(d)} picks: {(d == 0).sum()} inside a membrane, {(d < 150).sum()} within 150 A')
    if sum(flip) * 2 > len(flip): print(f'WARNING: {sum(flip)} of the first {len(flip)} tomograms give MORE membrane with the contrast flipped. The contrast is probably wrong: look at a --png, then ' + ('drop' if a.light else 'add') + ' --light')
    with open(os.path.join(a.out, 'summary.csv'), 'w', newline='') as h: w = csv.DictWriter(h, S[0]); w.writeheader(); w.writerows(S)


def quicklook(path, v, m, title):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    z = int(m.sum((1, 2)).argmax()); im = v[max(z - 1, 0):z + 2].mean(0); fig, ax = plt.subplots(1, 2, figsize=(13, 6.8))
    for b in ax: b.imshow(im, cmap='gray', vmin=-2, vmax=2.5); b.axis('off')
    ax[1].imshow(np.ma.masked_equal(m[z], 0), cmap='autumn', alpha=.65, vmin=0, vmax=1); ax[0].set_title(title); ax[1].set_title(f'mask, slab slice {z} (the slice with most membrane)')
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def read_pairs(path, split, light, device='cpu'):
    R = [r for r in csv.DictReader(open(path)) if r['split'] == split]
    def one(r):
        z0, z1 = (int(r[k]) if r.get(k) else None for k in ('z0', 'z1')); m0, m1 = (int(r[k]) if r.get(k) else None for k in ('mask_z0', 'mask_z1')) if 'mask_z0' in r else (z0, z1)
        x, y = load_image(r['tomogram'], None, z0, z1, light, device), load_mask(r['mask'], m0, m1, device=device)
        if x.shape != y.shape: raise SystemExit(f"{r['tomogram']}: image {x.shape} and mask {y.shape} differ at 20 A; both must cover the same volume")
        if y.mean() < .001: print(f"WARNING: {r['mask']} is nearly empty ({100 * y.mean():.2f} %)")
        return os.path.basename(r['tomogram']), x, y
    with ThreadPoolExecutor(6) as p: return list(p.map(one, R))


def fit(data, steps, device, init=None, n=48, lr=2e-3, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = (load_weights(init, device)[0] if init else Net().to(device)).train()
    opt = torch.optim.AdamW(net.parameters(), lr); sc = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps); gs = torch.cuda.amp.GradScaler(enabled=device != 'cpu')
    D = [(torch.tensor(x), torch.tensor(y), np.argwhere(y)) for _, x, y in data]
    for it in range(steps):
        X, Y = [], []
        for _ in range(12):
            v, m, q = D[rng.integers(len(D))]; c = q[rng.integers(len(q))] if len(q) and rng.random() < .6 else [rng.integers(h) for h in v.shape]
            o = [int(np.clip(a - rng.integers(8, n - 8), 0, h - n)) for a, h in zip(c, v.shape)]; w = tuple(slice(a, a + n) for a in o); k = int(rng.integers(4)); fl = [a for a in range(3) if rng.random() < .5]
            X.append(torch.rot90(v[w], k, (1, 2)).flip(fl) * rng.uniform(.7, 1.3) + rng.uniform(-.2, .2)); Y.append(torch.rot90(m[w], k, (1, 2)).flip(fl))
        x, y = torch.stack(X)[:, None].float().to(device), torch.stack(Y)[:, None].to(device).float(); x = x + torch.randn_like(x) * rng.uniform(0, .4)
        with torch.autocast('cuda' if device != 'cpu' else 'cpu', enabled=device != 'cpu'): l = net(x).float()
        p = l.sigmoid(); loss = Fn.binary_cross_entropy_with_logits(l, y) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        opt.zero_grad(); gs.scale(loss).backward(); gs.step(opt); gs.update(); sc.step()
        if it % 500 == 499: print(f'  step {it + 1} loss {loss.item():.3f}', flush=True)
    return net.eval()


def measure(p, y, th):
    m = clean(p > th); e1, e2 = (ni.distance_transform_edt(~q) * VOX if q.any() else np.full(q.shape, 9999.) for q in (y, m)); near, call = e1 < 150, e2 < 150
    return dict(dice=2 * (m & y).sum() / max(m.sum() + y.sum(), 1), precision_20A=(e1[m] <= 20).mean() if m.any() else 0., recall_20A=(e2[y] <= 20).mean() if y.any() else np.nan,
                near150_right=(near & call).sum() / max(call.sum(), 1), near150_found=(near & call).sum() / max(near.sum(), 1), percent_mask=100 * m.mean(), percent_reference=100 * y.mean())


def report(net, data, th, device, out):
    R = [dict(tomogram=n, **{k: round(float(v), 3) for k, v in measure(infer(net, x, device), y, th).items()}) for n, x, y in data]
    R.append(dict(tomogram='MEAN', **{k: round(float(np.nanmean([r[k] for r in R])), 3) for k in R[0] if k != 'tomogram'}))
    for r in R: print('  ' + '  '.join(f'{k}={v}' for k, v in r.items()))
    if out:
        with open(out, 'w', newline='') as h: w = csv.DictWriter(h, R[0]); w.writeheader(); w.writerows(R)


def train(a):
    dev = a.device or ('cuda' if torch.cuda.is_available() else 'cpu'); os.makedirs(a.out, exist_ok=True); w = os.path.join(a.out, 'weights.npz')
    if os.path.exists(w): raise SystemExit(f'{w} exists: use a new --out folder')
    names = {s: {r['tomogram'] for r in csv.DictReader(open(a.pairs)) if r['split'] == s} for s in ('train', 'test')}
    if not names['train'] or not names['test'] or names['train'] & names['test']: raise SystemExit('pairs.csv needs train and test rows, with no tomogram in both')
    tr = read_pairs(a.pairs, 'train', a.light, dev); t0 = time.time(); net = fit(tr, a.steps, dev, a.init, seed=a.seed); print(f'trained on {len(tr)} tomograms in {time.time() - t0:.0f} s')
    P = [infer(net, x, dev) for _, x, _ in tr]; g = {t: np.mean([measure(p, y, t)['dice'] for p, (_, _, y) in zip(P, tr)]) for t in (.3, .5, .7)}; th = max(g, key=g.get); print('threshold', th, '(chosen on the training tomograms)')
    save_weights(net, w, threshold=th, voxel_A=VOX, trained_on=[n for n, _, _ in tr], steps=a.steps, seed=a.seed, init=a.init); print('held-out tomograms:'); report(net, read_pairs(a.pairs, 'test', a.light, dev), th, dev, os.path.join(a.out, 'test_scores.csv'))


def score(a):
    dev = a.device or ('cuda' if torch.cuda.is_available() else 'cpu'); net, meta = load_weights(a.weights, dev); report(net, read_pairs(a.pairs, 'test', a.light, dev), a.threshold or meta['threshold'], dev, a.out)


if __name__ == '__main__':
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); S = P.add_subparsers(dest='cmd', required=True)
    s = S.add_parser('segment', help='masks (and pick distances) for tomograms'); s.add_argument('tomograms', nargs='+'); s.add_argument('--out', required=True)
    s.add_argument('--zrange', nargs=2, type=int, metavar=('Z0', 'Z1'), help='input slices that hold the sample'); s.add_argument('--apix', type=float, help='override the header'); s.add_argument('--full-res', action='store_true', help='also write the mask on the input grid')
    s.add_argument('--prob', action='store_true'); s.add_argument('--png', action='store_true', help='picture to check by eye'); s.add_argument('--picks', help='CSV or STAR, pixels'); s.add_argument('--tomo', help='tomogram name in the picks file'); s.add_argument('--picks-apix', type=float, help='pixel size of the pick coordinates if not the tomogram\'s'); s.add_argument('--picks-cols', help='coordinate columns, e.g. cx,cy,cz; must count from the corner of the full tomogram'); s.add_argument('--overwrite', action='store_true'); s.set_defaults(f=segment)
    t = S.add_parser('train', help='train or fine-tune on your own masks'); t.add_argument('--pairs', required=True); t.add_argument('--out', required=True); t.add_argument('--init', help='start from these weights'); t.add_argument('--steps', type=int, default=6000); t.add_argument('--seed', type=int, default=0); t.set_defaults(f=train)
    c = S.add_parser('score', help='compare with reference masks'); c.add_argument('--pairs', required=True); c.add_argument('--out'); c.set_defaults(f=score)
    for q in (s, t, c): q.add_argument('--light', action='store_true', help='density is bright in the input (default: dark, as from WarpTools)'); q.add_argument('--device')
    for q in (s, c): q.add_argument('--weights', default=WEIGHTS); q.add_argument('--threshold', type=float)
    a = P.parse_args(); a.f(a)
