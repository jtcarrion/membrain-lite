"""mf05: scores all methods on the 14 test tomograms (20 A voxels, fragments < 250 voxels dropped for all). Arg: O
Against MemBrain (fast, same deconvolved slab): near150 = picks within 150 A of a membrane. No ground truth exists, so three checks that use no MemBrain mask:
 contrast = raw-tomogram density in the mask minus 60-120 A away, in tomogram standard deviations (real membrane is dense);
 miloPYP = share of picks in the membrane UMAP clusters that lie within 20 A of the mask (higher is better; threshold-dependent);
 ribosomes = share of known ribosome centres inside the mask (should be near 0)."""
import sys, glob, json, os, numpy as np, pandas as pd, mrcfile; from scipy import ndimage as ni; from multiprocessing import Pool
O = sys.argv[1]; F = O + '/membrane_fast'; SP = json.load(open(F + '/bench/split.json')); C = pd.read_csv(O + '/milopyp/data/crop.csv').set_index(['set', 'tomo'])
def b2(v): n = [s // 2 * 2 for s in v.shape]; return v[:n[0], :n[1], :n[2]].astype(np.float32).reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).mean((1, 3, 5))
def clean(m, k=250): l, n = ni.label(m, np.ones((3, 3, 3))); c = np.bincount(l.ravel()); c[0] = 0; return (c >= k)[l]
def masks(s, t):
    R = lambda f: np.array(mrcfile.open(glob.glob(f)[0], permissive=True).data) > 0; o = np.load(f'{F}/bench/ours/{t}.npz'); M = {'MemBrain fast': clean(b2(R(f'{F}/bench/membrain/{t}/*_segmented.mrc')) >= .25)}
    if s == '10deg': r = C.loc[(s, t)]; M['MemBrain full (8x)'] = clean(b2(R(f'{os.path.dirname(O)}/membrain_10deg/{t}/*_segmented.mrc')[r.z0:r.z1]) >= .25)
    for a in ('deconv', 'raw'): M[f'TeamTomo ({a})'] = clean(b2(np.load(f'{F}/bench/teamtomo/{t}_{a}.npz')['p'] > 127) >= .25)
    M['small U-Net'], M['U-Net pilot'], M['sheet filter'] = o['unet_v2'], o['unet_pilot'], o['sheet']; return M
def one(k):
    s, t = k; M = masks(s, t); raw = -b2(mrcfile.read(f'{F}/bench/slabs/{t}_raw.mrc')); raw = (raw - raw.mean()) / raw.std(); P = pd.read_csv(f'{O}/membrane_distance/tables/picks_{s}.csv', low_memory=False, usecols=['tomo', 'cx', 'cy', 'cz', 'g', 'cl']); P = P[(P.tomo == t) & (P.g != 'random')]; i = tuple(np.clip(np.c_[P.cz - C.loc[k].z0, P.cy, P.cx] / 2, 0, np.array(raw.shape) - 1).astype(int).T); E = {n: ni.distance_transform_edt(~m) * 20 if m.any() else np.full(m.shape, 9999.) for n, m in M.items()}; mc = P.cl.isin([0, 8, 10, 11, 20, 21] if s == '3deg' else [7]).values; rb = (P.g == 'used ribosome').values; out = []
    for n, m in M.items():
        e = E[n]; d = e[i]; w = dict(set=s, tomo=t, method=n, pct=100 * m.mean(), contrast=raw[m].mean() - raw[(e >= 60) & (e <= 120)].mean() if m.any() else np.nan, milopyp=(d[mc] <= 20).mean() if mc.any() else np.nan, ribosomes=(d[rb] == 0).mean() if rb.any() else np.nan)
        for r, q in (('', 'MemBrain fast'), ('full_', 'MemBrain full (8x)')):
            if q in M and q != n: R, f = M[q], E[q]; a, b = f[i] < 150, d < 150; w.update({r + 'dice': 2 * (m & R).sum() / (m.sum() + R.sum()), r + 'prec20': (f[m] <= 20).mean(), r + 'rec20': (e[R] <= 20).mean(), r + 'tp': (a & b).sum(), r + 'call': b.sum(), r + 'true': a.sum()})
        out.append(w)
    return out, {n: m for n, m in M.items()}, raw
if __name__ == '__main__':
    K = [(s, t) for s in SP for t in SP[s]['test']]
    with Pool(7) as p: Z = p.map(one, K, chunksize=1)
    D = pd.DataFrame([r for z in Z for r in z[0]]); D.to_csv(F + '/tables/bench_scores.csv', index=False); T = pd.concat([pd.read_csv(f) for f in glob.glob(F + '/bench/time_*.csv')])
    for p, n in (('', 'MemBrain fast'), ('full_', 'MemBrain full (8x)')):
        q = D[D[p + 'true'].notna()]; g = q.groupby(['set', 'method']); r = g[[p + 'dice', p + 'prec20', p + 'rec20']].mean(); u = g[[p + 'tp', p + 'call', p + 'true']].sum(); r['near150 right'], r['near150 found'] = u[p + 'tp'] / u[p + 'call'], u[p + 'tp'] / u[p + 'true']; r['n near'] = u[p + 'true']; print(f'\nreference: {n}\n' + r.round(2).to_string())
    print('\nchecks without MemBrain\n' + D.groupby(['set', 'method'])[['pct', 'contrast', 'milopyp', 'ribosomes']].mean().round(3).to_string()); print('\nseconds per tomogram (one A100)\n' + T.groupby('method')[['read', 'run']].mean().round(1).to_string()); print('\nper tomogram, near150 tp/call/true\n' + D[D.method.isin(['small U-Net', 'TeamTomo (deconv)', 'TeamTomo (raw)'])].assign(x=lambda d: d.tp.fillna(0).astype(int).astype(str) + '/' + d.call.fillna(0).astype(int).astype(str) + '/' + d.true.fillna(0).astype(int).astype(str)).pivot(index=['set', 'tomo'], columns='method', values='x').to_string())
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; sel = [1, 4, 6, 9, 12]; C5 = ['MemBrain fast', 'TeamTomo (deconv)', 'small U-Net', 'sheet filter']; fig, ax = plt.subplots(len(sel), 5, figsize=(24, 24.5))
    for r, j in enumerate(sel):
        _, M, raw = Z[j]; z = int(M['MemBrain fast'].sum((1, 2)).argmax()); d = ni.gaussian_filter(raw, 1)[z]
        for c, n in enumerate([None] + C5):
            a = ax[r, c]; a.imshow(d, cmap='gray', vmin=np.percentile(d, 1), vmax=np.percentile(d, 99.5)); a.axis('off'); a.set_title(f'{K[j][0]} {K[j][1]}' if n is None else n, fontsize=17)
            if n: a.imshow(np.ma.masked_equal(M[n][z], 0), cmap='autumn', alpha=.65, vmin=0, vmax=1)
    fig.tight_layout(); fig.savefig(F + '/figures/benchmark.png', dpi=62); print('scores done')
