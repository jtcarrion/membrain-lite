"""Quick checks on a made-up tomogram. On the CPU, under a minute. No real data needed.

    python tests/test_smoke.py        (or: pytest tests)
    SMOKE_DEVICE=cuda python tests/test_smoke.py      runs the same checks on the GPU

It shows that the installation works, not that the masks are right on your data."""
import csv, os, subprocess, sys, tempfile
import mrcfile, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILL = os.path.join(ROOT, 'claude-skill', 'membrane-fast')
TOOL = os.environ.get('FASTMEM', os.path.join(ROOT, 'scripts', 'fastmem.py'))      # FASTMEM=path tests another copy
DEV = os.environ.get('SMOKE_DEVICE', 'cpu')
APIX, SHAPE, CENTRE, RADIUS = 10.0, (128, 160, 160), (64, 80, 80), 45               # voxels of 10 A; a 450 A vesicle


def run(*args):
    p = subprocess.run([sys.executable, TOOL, *map(str, args)], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def write(path, v):
    with mrcfile.new(path) as m: m.set_data(v); m.voxel_size = APIX


def vesicle(path, seed=0):
    """Dark 40 A thick shell in noise (density dark, as from WarpTools). Returns the distance of each voxel from the shell centre line, in A."""
    rng = np.random.default_rng(seed); g = np.indices(SHAPE).astype(np.float32)
    r = np.sqrt(sum((a - c) ** 2 for a, c in zip(g, CENTRE))); off = np.abs(r - RADIUS) * APIX
    write(path, (rng.normal(0, 1, SHAPE) - 3 * (off <= 20)).astype(np.float32))
    return off


def rows(path):
    with open(path) as h: return list(csv.DictReader(h))


def test_segment_and_picks():
    with tempfile.TemporaryDirectory() as d:
        t = os.path.join(d, 'ves.mrc'); off = vesicle(t); out = os.path.join(d, 'masks')
        with open(os.path.join(d, 'picks.csv'), 'w') as h: h.write('x,y,z\n125,80,64\n80,80,64\n')     # on the shell; in the middle
        run('segment', t, '--out', out, '--device', DEV, '--png', '--prob', '--full-res', '--picks', os.path.join(d, 'picks.csv'))
        m, f = (mrcfile.read(os.path.join(out, 'ves_membrane' + s + '.mrc')) > 0 for s in ('', '_fullres'))
        assert m.shape == tuple(s // 2 for s in SHAPE) and f.shape == SHAPE
        right, found = (off[f] <= 40).mean(), f[off <= 10].mean(); print(f'vesicle: {right:.0%} of the mask is on the shell, {found:.0%} of the shell is found')
        assert right > .8 and found > .7
        on, mid = (float(r['membrane_distance_A']) for r in rows(os.path.join(out, 'ves_pick_distances.csv')))
        print(f'pick distances: on the shell {on} A, in the middle {mid} A (true value about 430)')
        assert on <= 20 and 380 <= mid <= 460
        assert os.path.getsize(os.path.join(out, 'ves_membrane.png')) > 10000 and os.path.exists(os.path.join(out, 'summary.csv'))


def test_train_and_score():
    with tempfile.TemporaryDirectory() as d:
        L = ['tomogram,mask,split']
        for i, split in enumerate(('train', 'test')):
            t, m = (os.path.join(d, f'{k}{i}.mrc') for k in ('tomo', 'mask')); off = vesicle(t, i); write(m, (off <= 20).astype(np.int8)); L.append(f'{t},{m},{split}')
        pairs, new = os.path.join(d, 'pairs.csv'), os.path.join(d, 'model')
        with open(pairs, 'w') as h: h.write('\n'.join(L) + '\n')
        run('train', '--pairs', pairs, '--out', new, '--steps', 2, '--device', DEV, '--init', os.path.join(os.path.dirname(TOOL), '..', 'assets', 'unet_empiar13391_20A.npz'))
        run('score', '--pairs', pairs, '--out', os.path.join(d, 's.csv'), '--device', DEV, '--weights', os.path.join(new, 'weights.npz'))
        run('score', '--pairs', pairs, '--out', os.path.join(d, 's0.csv'), '--device', DEV)
        dice = float(rows(os.path.join(d, 's0.csv'))[-1]['dice']); print('score with the released weights: Dice', dice); assert dice > .6


def test_gpu_out_of_memory_falls_back_to_cpu():
    import importlib.util; sp = importlib.util.spec_from_file_location('fastmem_under_test', TOOL); fm = importlib.util.module_from_spec(sp); sp.loader.exec_module(fm)
    def job(d):
        if d != 'cpu': raise RuntimeError('CUDA out of memory. Tried to allocate 4.00 GiB (made up for this test)')
        return 'ran on the cpu'
    assert fm._on_device(job, 'cuda') == 'ran on the cpu'
    def broken(d): raise RuntimeError('some other error')
    try: fm._on_device(broken, 'cuda'); raise AssertionError('an error that is not out-of-memory must not be hidden')
    except RuntimeError as e: assert 'some other error' in str(e)


def test_skill_copy_is_identical():
    if not os.path.isdir(SKILL): return
    for a, b in (('scripts/fastmem.py',) * 2, ('assets/unet_empiar13391_20A.npz',) * 2, ('docs/report.md', 'references/report.md'),
                 ('docs/figures/benchmark.png', 'references/figures/benchmark.png'), ('LICENSE',) * 2, ('THIRD_PARTY.md',) * 2):
        with open(os.path.join(ROOT, a), 'rb') as x, open(os.path.join(SKILL, b), 'rb') as y: assert x.read() == y.read(), f'{a} and the skill copy differ: run ./sync_skill.sh'


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok  ' + n)
