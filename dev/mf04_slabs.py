import sys, os, json, numpy as np, pandas as pd, mrcfile; O = sys.argv[1]; F = O + '/membrane_fast'; C = pd.read_csv(O + '/milopyp/data/crop.csv').set_index(['set', 'tomo']); SP = json.load(open(F + '/bench/split.json'))
for s in SP:
    for t in SP[s]['test']:
        r = C.loc[(s, t)]
        for a, p in (('raw', r.path), ('deconv', f'{os.path.dirname(r.path)}/deconv/{t}_10.00Apx.mrc')):
            with mrcfile.mmap(p, permissive=True, mode='r') as m: v = np.array(m.data[r.z0:r.z1], np.float32)
            with mrcfile.new(f'{F}/bench/slabs/{t}_{a}.mrc', overwrite=True) as m: m.set_data(v); m.voxel_size = 10.
