"""mf07: tests of the standalone tool (scripts/fastmem.py) on the 14 held-out tomograms. Args: O skill_dir
1 identical to the benchmark masks?  2 what breaks it (input filter, contrast, whole tomogram, pixel size)  3 threshold sweep for ours and TeamTomo (TeamTomo's best threshold is picked ON the test set, so it is a best case)"""
import sys, json, time, glob, os, numpy as np, pandas as pd, mrcfile, torch; from scipy import ndimage as ni
O, SK = sys.argv[1:3]; sys.path.insert(0, SK + '/scripts'); import fastmem as f; import torch.nn.functional as Fn
F = O + '/membrane_fast'; SP = json.load(open(F + '/bench/split.json')); C = pd.read_csv(O + '/milopyp/data/crop.csv').set_index(['set', 'tomo']); P = {s: pd.read_csv(f'{O}/membrane_distance/tables/picks_{s}.csv', low_memory=False, usecols=['tomo', 'cx', 'cy', 'cz', 'g']) for s in SP}; R = []; net, meta = f.load_weights(f.WEIGHTS, 'cuda'); f.infer(net, np.zeros((16, 64, 64), np.float32), 'cuda'); torch.cuda.reset_peak_memory_stats()
def pairs():
    w = []
    for s in SP:
        for sp in ('train', 'test'):
            for t in SP[s][sp]:
                r = C.loc[(s, t)]; m = glob.glob(f'{O}/membrane_distance/membrain_3deg/{t}/*_segmented.mrc' if s == '3deg' else f'{os.path.dirname(O)}/membrain_10deg/{t}/*_segmented.mrc')[0]; w.append((f'{os.path.dirname(r.path)}/deconv/{t}_10.00Apx.mrc', m, sp, r.z0, r.z1, '' if s == '3deg' else r.z0, '' if s == '3deg' else r.z1))
    pd.DataFrame(w, columns='tomogram mask split z0 z1 mask_z0 mask_z1'.split()).to_csv(F + '/skill_test/pairs/pairs.csv', index=False)
pairs(); same = []
for s in SP:
    for t in SP[s]['test']:
        r = C.loc[(s, t)]; dc = f'{os.path.dirname(r.path)}/deconv/{t}_10.00Apx.mrc'; y = f.load_mask(glob.glob(f'{F}/bench/membrain/{t}/*_segmented.mrc')[0], apix=10.); q = P[s]; q = q[(q.tomo == t) & (q.g != 'random')]; i = tuple(np.clip(np.c_[(q.cz - r.z0) / 2, q.cy / 2, q.cx / 2].astype(int), 0, np.array(y.shape) - 1).T); ey = ni.distance_transform_edt(~y) * 20; a = ey[i] < 150
        def add(n, m):
            m = m[:y.shape[0], :y.shape[1], :y.shape[2]]; b = (ni.distance_transform_edt(~m) * 20 if m.any() else np.full(m.shape, 9999.))[i] < 150; R.append(dict(set=s, tomo=t, test=n, dice=2 * (m & y).sum() / (m.sum() + y.sum()), tp=(a & b).sum(), call=b.sum(), true=a.sum(), pct=100 * m.mean()))
        v = f.load_image(dc, None, r.z0, r.z1); p = f.infer(net, v, 'cuda'); same.append(float((f.clean(p > .7) == np.load(f'{F}/bench/ours/{t}.npz')['unet_v2']).mean()))
        for h in (.3, .5, .7, .8, .9): add(f'ours, threshold {h}', f.clean(p > h))
        for k in (0, 1000, 4000): add(f'ours, smallest piece {k}', f.clean(p > .7, k))
        g = lambda v: f.clean(f.infer(net, v, 'cuda') > .7); add('input: raw', g(f.load_image(r.path, None, r.z0, r.z1))); add('input: wrong contrast', g(f.load_image(dc, None, r.z0, r.z1, light=True)))
        o = r.z0 // 2; w = f.load_image(dc); add('input: whole tomogram', g(w)[o:o + y.shape[0]] if r.z0 % 2 == 0 else ni.shift(g(w).astype(np.uint8), (0, 0, 0), order=0)[o:o + y.shape[0]] > 0)
        with mrcfile.mmap(dc, permissive=True, mode='r') as m: u = torch.tensor(np.array(m.data[r.z0:r.z1], np.float32))[None, None].cuda()
        for ap in (7.0, 13.33, 16.0):
            z = Fn.interpolate(u, size=[round(n * 10 / ap) for n in u.shape[2:]], mode='trilinear')[0, 0].cpu().numpy(); z = f.resample(z, ap); z = -(z - z.mean()) / z.std(); m = torch.tensor(g(np.clip(z, -5, 5).astype(np.float32)))[None, None].float(); add(f'input: {ap:g} A voxels', Fn.interpolate(m, size=y.shape, mode='nearest')[0, 0].numpy() > 0)
        for c in ('deconv', 'raw'):
            b = np.load(f'{F}/bench/teamtomo/{t}_{c}.npz')['p']
            for h in (.05, .1, .2, .3, .5): add(f'TeamTomo {c}, threshold {h}', f.clean(f.resample((b > h * 255).astype(np.float32), 10.) >= .25))
        print(t, flush=True)
D = pd.DataFrame(R); D.to_csv(F + '/tables/stress.csv', index=False); g = D.groupby(['test', 'set']); u = g[['tp', 'call', 'true']].sum(); T = pd.DataFrame(dict(dice=g.dice.mean(), right=u.tp / u.call, found=u.tp / u.true, pct=g.pct.mean())).round(2); print('voxels identical to the benchmark masks:', min(same)); print('peak GPU memory %.1f GB' % (torch.cuda.max_memory_allocated() / 1e9)); print(T.unstack().to_string()); print('stress done')
