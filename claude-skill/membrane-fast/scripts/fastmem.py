#!/usr/bin/env python3
"""fastmem: fast, rough membrane masks for cryo-ET tomograms with a 354k-parameter 3D U-Net that works at 20 A voxels.
The bundled weights were taught by MemBrain-seg masks (EMPIAR-13391, Dictyostelium lamellae). Needs torch, numpy, scipy, mrcfile (matplotlib for --png).

  fastmem.py segment T1.mrc T2.mrc --out DIR [--zrange Z0 Z1] [--light] [--full-res] [--prob] [--png] [--picks P.star]
          run the same command again to continue: finished tomograms are skipped
  fastmem.py train   --pairs pairs.csv --out DIR [--init weights.npz] [--steps 6000]     pairs.csv: tomogram,mask,split[,z0,z1]   split = train | test
          (optional mask_z0,mask_z1 when the mask file covers other slices than the tomogram; empty = whole file)
  fastmem.py score   --pairs pairs.csv [--weights W.npz] [--out scores.csv]              scores the split=test rows only

Masks span the whole input volume (zeros outside --zrange), so pick coordinates need no offset."""
import argparse, csv, hashlib, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, mrcfile, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy import ndimage as ni
from scipy.spatial import cKDTree

VOX = 20.0                      # A; the network only knows membranes at this sampling
MIN_VOXELS = 250                # connected pieces smaller than this are dropped (250 voxels = 0.002 cubic microns)
PICK_HEAD = ['x', 'y', 'z', 'membrane_distance_A', 'in_membrane']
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
def read_picks(path, use=None):
    """Tomogram name of every pick (None without such a column) and x,y,z in pixels, from a CSV (x,y,z or cx,cy,cz) or a one-loop/RELION STAR."""
    if path.endswith('.star'):
        with open(path) as h: L = [l.strip() for l in h]
        i = next((k for k, l in enumerate(L) if l.startswith('_rlnCoordinateX')), None); rows = []
        if i is None: raise SystemExit(f'{path} has no _rlnCoordinateX column; positions must be in pixels from the corner of the full tomogram')
        h0 = i
        while L[h0 - 1].startswith('_'): h0 -= 1
        n = h0
        while n < len(L) and L[n].startswith('_'): n += 1
        cols = [l.split()[0] for l in L[h0:n]]
        for l in L[n:]:
            if not l or l.startswith(('data_', '#')): break
            rows.append(dict(zip(cols, l.split())))
        names, xyz = ('_rlnTomoName', '_rlnMicrographName'), ['_rlnCoordinate' + c for c in 'XYZ']
    else:
        with open(path) as h: rows = list(csv.DictReader(h))
        names, xyz = ('tomo', 'tomogram'), list('xyz')
        sets = [c for c in (['x', 'y', 'z'], ['cx', 'cy', 'cz']) if rows and all(k in rows[0] for k in c)]
        if use is None and len(sets) == 2 and any(float(q[a]) != float(q[b]) for q in rows for a, b in zip(*sets)): raise SystemExit(f'{path} has both x,y,z and cx,cy,cz and they differ (for example z counted from a slab): choose with --picks-cols')
        if sets: xyz = sets[0]
    if not rows: raise SystemExit(f'no picks read from {path}')
    if use: xyz = use.split(',')
    if not all(k in rows[0] for k in xyz): raise SystemExit(f'{path} has no columns {xyz}; it has {list(rows[0])}. Choose with --picks-cols')
    key = next((k for k in names if k in rows[0]), None); print(f'picks: {len(rows)} in {path}, columns {",".join(xyz)}, in full-tomogram pixels')
    return [r[key] for r in rows] if key else None, np.array([[float(r[c]) for c in xyz] for r in rows])


def tomo_key(name):
    """TS_001 for TS_001.tomostar, TS_001.mrc, some/folder/TS_001_10.00Apx.mrc: how picks and tomograms find each other."""
    return re.sub(r'(_\d+(\.\d+)?Apx)?(\.(tomostar|mrcs?|rec|st|star))?$', '', os.path.basename(name), flags=re.I)


def match_picks(path, stems, tomo=None, use=None):
    """{tomogram: x,y,z}. Stops before any computing if the picks cannot belong to these tomograms."""
    names, xyz = read_picks(path, use)
    if tomo and len(stems) > 1: raise SystemExit('--tomo is for a single tomogram; with several, picks are matched by name: leave it out')
    if names is None:
        if len(stems) > 1: raise SystemExit(f'{path} has no tomogram column (CSV: tomogram or tomo; STAR: _rlnTomoName or _rlnMicrographName), so it can only be used with one tomogram')
        return {stems[0]: xyz}
    names = np.array(names); have = sorted(set(names))
    if tomo: pick = {stems[0]: names == tomo}
    elif len(stems) == 1 and len(have) == 1:
        pick = {stems[0]: names == have[0]}
        if tomo_key(have[0]) != tomo_key(stems[0]): print(f'  note: the picks are named {have[0]}, the tomogram {stems[0]}')
    else: keys = np.array([tomo_key(n) for n in names]); pick = {s: keys == tomo_key(s) for s in stems}
    none = [s for s in stems if not pick[s].any()]; used = np.any(list(pick.values()), 0)
    if len(none) == len(stems): raise SystemExit(f'no picks in {path} belong to ' + (f'--tomo {tomo}' if tomo else f'{stems[0]}' + (' or the other tomograms' if len(stems) > 1 else '')) + f'. Names in the file: {", ".join(have[:5])}' + (' ...' if len(have) > 5 else ''))
    if none: print(f'  WARNING: no picks for {len(none)} of {len(stems)} tomograms: {", ".join(none[:5])}' + (' ...' if len(none) > 5 else ''))
    if not used.all() and not tomo: print(f'  note: {(~used).sum()} picks belong to tomograms not given here')
    return {s: xyz[k] for s, k in pick.items() if k.any()}


def pick_distances(xyz, M, vox, apix):
    """Distance (A) from each pick to the nearest mask voxel, 0 inside; apix: pixel size of the picks."""
    s = np.floor((xyz + .5) * apix / vox).astype(int)[:, ::-1]; bad = ((s < -1) | (s > np.array(M.shape))).any(1)
    if bad.any(): print(f'  WARNING: {bad.sum()} of {len(s)} picks lie outside the volume; check --picks-apix')
    if not M.any(): return np.full(len(s), np.inf)
    return cKDTree(np.argwhere(M), compact_nodes=False, balanced_tree=False).query(np.clip(s, 0, np.array(M.shape) - 1))[0] * vox      # same values as a distance transform, about 15x faster


# ---------- commands ----------
def grid(apix, full):
    """The 20 A grid of a tomogram: voxel size, shape, input voxels per 20 A voxel, and whether that is a whole number."""
    f = VOX / apix; k = int(round(f)); whole = k >= 1 and abs(f - k) < .02 * k; shape = [s // k if whole else max(1, int(round(s / f))) for s in full]
    return (apix * k if whole else apix * full[2] / shape[2]), shape, (k if whole else f), whole


def save_mrc(path, q, px, label):
    """Written under another name first, so that a file with the final name is always complete."""
    tmp = f'{path}.{os.getpid()}.tmp'
    with mrcfile.new(tmp, overwrite=True) as h: h.set_data(q); h.voxel_size = px; h.add_label(label)
    os.replace(tmp, path)


def made_with(path, label):
    if not os.path.exists(path): return False
    with mrcfile.mmap(path, permissive=True, mode='r') as m: return label in m.get_labels()


def segment(a):
    stems = [os.path.splitext(os.path.basename(t))[0] for t in a.tomograms]; out = lambda stem, end: os.path.join(a.out, stem + end)
    if len(set(stems)) < len(stems): raise SystemExit('two inputs share a file name: use separate --out folders')
    picks = match_picks(a.picks, stems, a.tomo, a.picks_cols) if a.picks else {}
    with np.load(a.weights, allow_pickle=False) as z: th = a.threshold or json.loads(str(z['__meta__']))['threshold']
    with open(a.weights, 'rb') as h: sha = hashlib.sha1(h.read()).hexdigest()[:8]
    z0, z1 = a.zrange or (None, None); os.makedirs(a.out, exist_ok=True)
    label = f'fastmem thr={th:g} light={int(a.light)} z={"all" if z0 is None else f"{z0}-{z1}"} apix={f"{a.apix:g}" if a.apix else "file"} min={MIN_VOXELS} w={sha}'      # stored in every mask, so a rerun knows what made it
    extra = [e for e, on in (('_membrane_prob.mrc', a.prob), ('_membrane_fullres.mrc', a.full_res), ('_membrane.png', a.png)) if on]; todo, done, clash = [], [], []
    for t, stem in zip(a.tomograms, stems):
        m = out(stem, '_membrane.mrc')
        if a.overwrite or not os.path.exists(m): todo.append((t, stem))
        elif not made_with(m, label) or os.path.getmtime(t) > os.path.getmtime(m): clash.append(stem)
        elif all(os.path.exists(out(stem, e)) if e.endswith('.png') else made_with(out(stem, e), label) for e in extra): done.append((t, stem))
        else: todo.append((t, stem))
    if clash: raise SystemExit(f'{len(clash)} masks in {a.out} were made with other settings, by an older version, or before their tomogram last changed ({", ".join(clash[:3])}{" ..." if len(clash) > 3 else ""}): use a new --out, or --overwrite to redo all')
    if done: print(f'{len(done)} of {len(stems)} tomograms already finished: skipped')

    dist = {}; T = out('', 'summary.csv'); S = {}
    if os.path.exists(T):
        with open(T, newline='') as h: S = {r['tomogram']: r for r in csv.DictReader(h)}
    def table(path, head, rows):
        tmp = f'{path}.{os.getpid()}.tmp'
        with open(tmp, 'w', newline='') as h: w = csv.writer(h); w.writerow(head); w.writerows(rows)
        os.replace(tmp, path)
    def measure_picks(stem, M, vox, apix):
        if stem not in picks: return
        d = pick_distances(picks[stem], M, vox, a.picks_apix or apix); dist[stem] = [[*q, round(float(e), 1), int(e == 0)] for q, e in zip(picks[stem].tolist(), d)]
        table(out(stem, '_pick_distances.csv'), PICK_HEAD, dist[stem]); print(f'  {stem}: {len(d)} picks, {(d == 0).sum()} inside a membrane, {(d < 150).sum()} within 150 A', flush=True)

    for t, stem in done:                                                       # distances only need the saved mask
        if stem in picks: apix, full = header(t, a.apix); measure_picks(stem, mrcfile.read(out(stem, '_membrane.mrc')) > 0, grid(apix, full)[0], apix)
    if todo:
        dev = a.device or ('cuda' if torch.cuda.is_available() else 'cpu'); net, _ = load_weights(a.weights, dev); print(f'{dev}, threshold {th}, weights {os.path.basename(a.weights)}')
        infer(net, np.zeros((16, 64, 64), np.float32), dev)                   # GPU warm-up, so the timings below are honest
    with ThreadPoolExecutor(3) as io:
        fut = {}; flip = []
        for n, (t, stem) in enumerate(todo):
            for t2, s2 in todo[n:n + 3]:                                        # read ahead, at most 3 volumes in memory
                if s2 not in fut: fut[s2] = io.submit(load_image, t2, a.apix, z0, z1, a.light, dev)
            v = fut.pop(stem).result(); fut[stem] = None; apix, full = header(t, a.apix); t0 = time.time(); p = infer(net, v, dev); m = clean(p > th); dt = time.time() - t0
            vox, shape, k, whole = grid(apix, full); o = int(round((z0 or 0) / k))
            if whole and (z0 or 0) % k: print(f'  note: z0 is not a multiple of {k}; the mask is shifted by under one 20 A voxel')
            def paste(q): r = np.zeros(shape, q.dtype); n = min(len(q), shape[0] - o); r[o:o + n] = q[:n]; return r
            M = paste(m)
            if a.prob: save_mrc(out(stem, '_membrane_prob.mrc'), paste(p).astype(np.float32), vox, label)
            if a.full_res:
                ix = [np.minimum((np.arange(s) * q / s if not whole else np.arange(s) // k).astype(int), q - 1) for s, q in zip(full, shape)]
                save_mrc(out(stem, '_membrane_fullres.mrc'), M[np.ix_(*ix)].astype(np.int8), apix, label)
            if a.png: quicklook(out(stem, '_membrane.png'), v, m, stem)
            S[stem] = r = dict(tomogram=stem, membrane_percent=round(100 * m.mean(), 3), seconds=round(dt, 2)); table(T, list(r), [[q[c] for c in r] for q in S.values()])
            save_mrc(out(stem, '_membrane.mrc'), M.astype(np.int8), vox, label); print('  ' + json.dumps(r), flush=True)      # last: a mask means this tomogram is finished
            if not m.any(): print('  WARNING: empty mask. Check the contrast (--light if density is bright) and the pixel size.')
            measure_picks(stem, M, vox, apix)
            if n < 3: flip.append(clean(infer(net, -v, dev) > th).mean() > m.mean())      # contrast check on the first tomograms
    if sum(flip) * 2 > len(flip): print(f'WARNING: {sum(flip)} of the first {len(flip)} tomograms give MORE membrane with the contrast flipped. The contrast is probably wrong: look at a --png, then ' + ('drop' if a.light else 'add') + ' --light')
    if len(stems) > 1 and dist: table(out('', 'all_pick_distances.csv'), ['tomogram'] + PICK_HEAD, [[s] + q for s in stems if s in dist for q in dist[s]])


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
    s.add_argument('--prob', action='store_true'); s.add_argument('--png', action='store_true', help='picture to check by eye'); s.add_argument('--picks', help='CSV or STAR, pixels; with several tomograms it needs a tomogram name column'); s.add_argument('--tomo', help='tomogram name in the picks file, if it differs from the file name (one tomogram only)'); s.add_argument('--picks-apix', type=float, help='pixel size of the pick coordinates if not the tomogram\'s'); s.add_argument('--picks-cols', help='coordinate columns, e.g. cx,cy,cz; must count from the corner of the full tomogram'); s.add_argument('--overwrite', action='store_true', help='redo finished tomograms'); s.set_defaults(f=segment)
    t = S.add_parser('train', help='train or fine-tune on your own masks'); t.add_argument('--pairs', required=True); t.add_argument('--out', required=True); t.add_argument('--init', help='start from these weights'); t.add_argument('--steps', type=int, default=6000); t.add_argument('--seed', type=int, default=0); t.set_defaults(f=train)
    c = S.add_parser('score', help='compare with reference masks'); c.add_argument('--pairs', required=True); c.add_argument('--out'); c.set_defaults(f=score)
    for q in (s, t, c): q.add_argument('--light', action='store_true', help='density is bright in the input (default: dark, as from WarpTools)'); q.add_argument('--device')
    for q in (s, c): q.add_argument('--weights', default=WEIGHTS); q.add_argument('--threshold', type=float)
    a = P.parse_args(); a.f(a)
