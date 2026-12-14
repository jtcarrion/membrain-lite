"""mf01: can a cheap method replace MemBrain-seg for rough membrane masks? Arg: O. 20 A voxels (tomogram binned x2), picked slab only.
A) sheet filter: 73 oriented plates over the whole slab by FFT on the GPU (profile +1 within 20 A, negative flanks to 60 A, lateral Gaussian 80 A), robust z, threshold + size filter chosen on training tomograms.
B) small 3D U-Net (16/32/64 channels) taught by the MemBrain masks on 6 tomograms.
Scores on 4 HELD-OUT tomograms, reference = MemBrain: precision / recall of mask voxels within 20 A, and what matters for picks: distance error and precision / recall of 'within 150 A of a membrane'. Go if, on both datasets, near-membrane precision and recall are both >= 0.8 (set before running)."""
import sys, glob, os, time, numpy as np, pandas as pd, mrcfile, torch, torch.nn as nn, torch.nn.functional as Fn; from scipy import ndimage as ni
O = sys.argv[1]; F = O + '/membrane_fast'; dev = 'cuda'; torch.manual_seed(0); rng = np.random.default_rng(0); C = pd.read_csv(O + '/milopyp/data/crop.csv').set_index(['set', 'tomo']); A = pd.read_csv(O + '/milopyp/points/all_points.csv', low_memory=False); A = A[A.pick >= 0]
def b2(v): n = [s // 2 * 2 for s in v.shape]; return v[:n[0], :n[1], :n[2]].reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).mean((1, 3, 5))
def img(s, t):
    r = C.loc[(s, t)]; p = f'{os.path.dirname(r.path)}/deconv/{t}_10.00Apx.mrc'
    with mrcfile.mmap(p, permissive=True, mode='r') as m: v = b2(np.array(m.data[r.z0:r.z1], np.float32))
    v = -(v - v.mean()) / v.std(); return np.clip(v, -5, 5).astype(np.float32)
def clean(m, k=250): l, n = ni.label(m, np.ones((3, 3, 3))); c = np.bincount(l.ravel()); c[0] = 0; return (c >= k)[l]
def ref(s, t):
    r = C.loc[(s, t)]; f = glob.glob(f'{O}/membrane_distance/membrain_3deg/{t}/*_segmented.mrc' if s == '3deg' else f'{os.path.dirname(O)}/membrain_10deg/{t}/*_segmented.mrc')[0]
    with mrcfile.mmap(f, permissive=True, mode='r') as m: v = np.array(m.data if s == '3deg' else m.data[r.z0:r.z1]) > 0
    return clean(b2(v.astype(np.float32)) >= .25)
SET = {}
for s in ('3deg', '10deg'):
    if s == '3deg': p = pd.Series({t: ref(s, t).mean() * 100 for t in C.loc[s].index[::2]})
    else: k = open(os.path.dirname(O) + '/membrain_10deg/series_keep.txt').read().split(); q = pd.read_csv(O + '/membrane_distance/tables/tomos_10deg.csv').set_index('tomo').membrane_pct; p = q[q.index.isin(k)]
    p = p[p >= .5].sort_values(); i = [p.index[int(x * (len(p) - 1))] for x in (.1, .3, .5, .7, .9)]; SET[s] = dict(train=[i[0], i[2], i[4]], test=[i[1], i[3]]); print(s, SET[s], 'membrane %', p[i].round(2).to_dict(), flush=True)
t0 = time.time(); V = {(s, t): (img(s, t), ref(s, t)) for s in SET for k in SET[s] for t in SET[s][k]}; print(f'loaded {len(V)} in {time.time() - t0:.0f} s', flush=True)
# A
def plates(shape):
    z, y, x = [torch.fft.fftfreq(n, d=1 / n).to(dev) for n in shape]; n = 145; i = np.arange(n) + .5; ph, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** .5) * i; N = np.c_[np.cos(ph), np.sin(ph) * np.sin(th), np.sin(ph) * np.cos(th)]; N = N[N[:, 0] >= 0]
    for a, b, c in N:
        d = z[:, None, None] * a + y[None, :, None] * b + x[None, None, :] * c; r2 = z[:, None, None] ** 2 + y[None, :, None] ** 2 + x[None, None, :] ** 2; l = torch.exp(-(r2 - d ** 2) / 2 / 16) * (r2 < 144); pos, neg = l * (d.abs() <= 1), l * ((d.abs() > 1) & (d.abs() <= 3)); k = pos / pos.sum() - neg / neg.sum(); yield torch.fft.rfftn(k / k.norm())
def sheet(v):
    x = torch.tensor(np.pad(v, 12, mode='reflect'), device=dev); f = torch.fft.rfftn(x); best = torch.full(x.shape, -9., device=dev)
    for k in plates(x.shape): best = torch.maximum(best, torch.fft.irfftn(f * k, s=x.shape))
    b = best[12:-12, 12:-12, 12:-12]; m = b.flatten()[::97].median(); return ((b - m) / ((b - m).abs().flatten()[::97].median() * 1.4826)).cpu().numpy()
# B
def blk(a, b): return nn.Sequential(nn.Conv3d(a, b, 3, padding=1, bias=False), nn.BatchNorm3d(b), nn.ReLU(True), nn.Conv3d(b, b, 3, padding=1, bias=False), nn.BatchNorm3d(b), nn.ReLU(True))
class Net(nn.Module):
    def __init__(s): super().__init__(); s.a, s.b, s.c, s.d, s.e, s.o = blk(1, 16), blk(16, 32), blk(32, 64), blk(96, 32), blk(48, 16), nn.Conv3d(16, 1, 1)
    def forward(s, x): a = s.a(x); b = s.b(Fn.max_pool3d(a, 2)); c = s.c(Fn.max_pool3d(b, 2)); u = lambda q: Fn.interpolate(q, scale_factor=2, mode='nearest'); d = s.d(torch.cat([u(c), b], 1)); return s.o(s.e(torch.cat([u(d), a], 1)))
def train(keys, steps=3000, n=48):
    net = Net().to(dev).train(); opt = torch.optim.AdamW(net.parameters(), 2e-3); sc = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps); gs = torch.cuda.amp.GradScaler(); D = [(torch.tensor(V[k][0]), torch.tensor(V[k][1]), np.argwhere(V[k][1])) for k in keys]
    for it in range(steps):
        X, Y = [], []
        for _ in range(12):
            v, m, q = D[rng.integers(len(D))]; c = q[rng.integers(len(q))] if rng.random() < .6 else [rng.integers(h) for h in v.shape]; o = [int(np.clip(a - rng.integers(8, n - 8), 0, h - n)) for a, h in zip(c, v.shape)]; w = tuple(slice(a, a + n) for a in o); x, y = v[w], m[w]; k = int(rng.integers(4)); x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (1, 2)); fl = [a for a in range(3) if rng.random() < .5]; X.append(x.flip(fl) * rng.uniform(.7, 1.3) + rng.uniform(-.2, .2)); Y.append(y.flip(fl))
        x, y = torch.stack(X)[:, None].to(dev), torch.stack(Y)[:, None].to(dev).float(); x = x + torch.randn_like(x) * rng.uniform(0, .4)
        with torch.autocast('cuda'): l = net(x).float()
        p = l.sigmoid(); loss = Fn.binary_cross_entropy_with_logits(l, y) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1); opt.zero_grad(); gs.scale(loss).backward(); gs.step(opt); gs.update(); sc.step()
        if it % 500 == 499: print(f'  step {it + 1} loss {loss.item():.3f}', flush=True)
    return net.eval()
@torch.no_grad()
def infer(net, v, device=dev):
    s = v.shape; x = torch.tensor(np.pad(v, [(8, 8 + (-h) % 4) for h in s], mode='reflect'), device=device)[None, None]; p = torch.zeros_like(x[0, 0]); L = x.shape[2]
    for a in range(0, L, 48):   # z chunks with 16-voxel context
        i, j = max(a - 16, 0), min(a + 64, L); j -= (j - i) % 4
        with torch.autocast('cuda', enabled=device == 'cuda'): q = net(x[:, :, i:j])[0, 0].float().sigmoid()
        e = min(a + 48, j); p[a:e] = q[a - i:e - i]
    return p[8:8 + s[0], 8:8 + s[1], 8:8 + s[2]].cpu().numpy()
def score(k, m):
    r = V[k][1]; a = A[(A.set == k[0]) & (A.tomo == k[1])]; e1, e2 = (ni.distance_transform_edt(~q) * 20 if q.any() else np.full(q.shape, 9999.) for q in (r, m)); i = tuple(np.clip(np.c_[(a.cz - C.loc[k].z0) / 2, a.cy / 2, a.cx / 2].astype(int), 0, np.array(r.shape) - 1).T); d1, d2 = e1[i], e2[i]; n1, n2 = d1 < 150, d2 < 150; w = d1 < 600
    return dict(set=k[0], tomo=k[1], vox_prec=(e1[m] <= 20).mean() if m.any() else 0, vox_rec=(e2[r] <= 20).mean(), dice=2 * (m & r).sum() / (m.sum() + r.sum()), near_true=n1.sum(), near_prec=(n1 & n2).sum() / max(n2.sum(), 1), near_rec=(n1 & n2).sum() / max(n1.sum(), 1), dist_err=np.median(np.abs(d1 - d2)[w]), r=np.corrcoef(d1[w], np.minimum(d2[w], 1000))[0, 1])
TR = [(s, t) for s in SET for t in SET[s]['train']]; TE = [(s, t) for s in SET for t in SET[s]['test']]; OUT = {}
t0 = time.time(); Z = {}
for k in TR + TE: Z[k] = sheet(V[k][0])
torch.cuda.synchronize(); ts = (time.time() - t0) / len(Z); g = [(np.mean([score(k, clean(Z[k] > t, c))['dice'] for k in TR]), t, c) for t in (3, 4, 5, 6, 8) for c in (250, 1000, 4000)]; b = max(g); print('sheet filter: best training Dice %.2f at z > %g, size %g; %.1f s per tomogram' % (*b, ts)); OUT['sheet filter'] = {k: clean(Z[k] > b[1], b[2]) for k in TE}
t0 = time.time(); net = train(TR); print(f'U-Net: {sum(p.numel() for p in net.parameters()) / 1e3:.0f}k parameters, trained in {time.time() - t0:.0f} s'); torch.save(net.state_dict(), F + '/models/pilot_unet.pth'); infer(net, V[TR[0]][0]); Pt = {k: infer(net, V[k][0]) for k in TR}; g = [(np.mean([score(k, clean(Pt[k] > t))['dice'] for k in TR]), t) for t in (.3, .5, .7)]; b = max(g); print('threshold', b[1])
t0 = time.time(); P = {k: infer(net, V[k][0]) for k in TE}; tg = (time.time() - t0) / 4; OUT['small U-Net'] = {k: clean(P[k] > b[1]) for k in TE}
t0 = time.time(); infer(net.cpu(), V[TE[0]][0], 'cpu'); print(f'U-Net mask: {tg:.2f} s per tomogram on the GPU, {time.time() - t0:.0f} s on {torch.get_num_threads()} CPU cores (reading the file not included)')
S = pd.DataFrame([dict(method=m, **score(k, OUT[m][k])) for m in OUT for k in TE]); S.to_csv(F + '/tables/pilot_scores.csv', index=False); print(S.round(2).to_string())
for m, q in S.groupby('method'): print(m, 'GO' if (q.groupby('set')[['near_prec', 'near_rec']].mean() >= .8).all().all() else 'NO-GO', q.groupby('set')[['near_prec', 'near_rec', 'dist_err', 'dice']].mean().round(2).to_dict('index'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(4, 4, figsize=(20, 20.5))
for r, k in enumerate(TE):
    v, m = V[k]; z = int(m.sum((1, 2)).argmax()); im = v[max(z - 1, 0):z + 2].mean(0)
    for c, (t, o) in enumerate((('tomogram slice', None), ('MemBrain', m), ('sheet filter', OUT['sheet filter'][k]), ('small U-Net', OUT['small U-Net'][k]))):
        ax[r, c].imshow(im, cmap='gray', vmin=-2, vmax=2.5); ax[r, c].axis('off'); ax[r, c].set_title(f'{k[0]} {k[1]}: {t}', fontsize=14)
        if o is not None: ax[r, c].imshow(np.ma.masked_equal(o[z], 0), cmap='autumn', alpha=.65, vmin=0, vmax=1)
fig.tight_layout(); fig.savefig(F + '/figures/pilot.png', dpi=70); print('pilot done')
