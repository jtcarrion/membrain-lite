"""mf02: fixes the benchmark split, retrains the small U-Net on more tomograms, saves our two methods' masks (20 A voxels) for the test tomograms. Arg: O. Functions come from mf01.
Split (fixed before training): test = 8 x 3-deg + 6 x 10-deg, spread over membrane content, none used in the pilot; training = pilot tomograms + others, 14 per dataset."""
import sys; src = open(sys.argv[1] + '/membrane_fast/scripts/mf01_pilot.py').read(); exec(src.split("SET = {}\n")[0]); fn = src[src.index('# A\n'):src.index('def score(')]; exec(fn); import json
PIL = {'3deg': ['TS_0818', 'TS_0801', 'TS_0765', 'TS_0813', 'TS_0757'], '10deg': ['TS_1099', 'TS_1055', 'TS_1104', 'TS_1093', 'TS_1042']}; SP = {}
for s, n in (('3deg', 8), ('10deg', 6)):
    q = pd.read_csv(f'{O}/membrane_distance/tables/tomos_{s}.csv').set_index('tomo').membrane_pct; q = q[q >= .5].sort_values()
    if s == '10deg': q = q[q.index.isin(open(os.path.dirname(O) + '/membrain_10deg/series_keep.txt').read().split())]
    r = [t for t in q.index if t not in PIL[s] and t != 'TS_1047']; te = [r[int(x)] for x in np.linspace(1, len(r) - 2, n)]; r = [t for t in r if t not in te]; SP[s] = dict(test=te, train=PIL[s] + [r[int(x)] for x in np.linspace(0, len(r) - 1, 9)]); assert not set(te) & set(SP[s]['train'])
json.dump(SP, open(F + '/bench/split.json', 'w'), indent=1); print(SP, flush=True); TR = [(s, t) for s in SP for t in SP[s]['train']]; TE = [(s, t) for s in SP for t in SP[s]['test']]
from concurrent.futures import ThreadPoolExecutor as TP
with TP(6) as p: V = dict(zip(TR, p.map(lambda k: (img(*k), ref(*k)), TR)))
t0 = time.time(); net = train(TR, 6000); torch.cuda.synchronize(); print(f'trained on {len(TR)} tomograms in {time.time() - t0:.0f} s'); torch.save(net.state_dict(), F + '/models/unet_v2.pth')
g = {t: np.mean([2 * (m & V[k][1]).sum() / (m.sum() + V[k][1].sum()) for k, pr in P.items() for m in [clean(pr > t)]]) for P in [{k: infer(net, V[k][0]) for k in TR}] for t in (.3, .5, .7)}; th = max(g, key=g.get); print('threshold', th, {k: round(v, 3) for k, v in g.items()}); old = Net().to(dev).eval(); old.load_state_dict(torch.load(F + '/models/pilot_unet.pth')); T = []; del V
for k in TE:
    t0 = time.time(); v = img(*k); t1 = time.time(); p = infer(net, v); m = clean(p > th); t2 = time.time(); z = clean(sheet(v) > 3, 4000); t3 = time.time(); np.savez_compressed(f'{F}/bench/ours/{k[1]}.npz', unet_v2=m, unet_pilot=clean(infer(old, v) > .7), sheet=z); T += [dict(tomo=k[1], method='small U-Net', read=t1 - t0, run=t2 - t1), dict(tomo=k[1], method='sheet filter', read=t1 - t0, run=t3 - t2)]
pd.DataFrame(T).to_csv(F + '/bench/time_ours.csv', index=False); print('ours done')
