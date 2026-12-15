# membrain-lite

Quick membrane masks for cryo-ET tomograms, and the distance from each particle pick to the nearest membrane. One script, one small 3D U-Net, weights included.

**Why use it?** It is about 6-9x faster per tomogram than [MemBrain-seg](https://github.com/teamtomo/membrain-seg)'s fast setting (several tomograms in one command, whole command timed, one A100 GPU).

**Good for:** finding or filtering picks near membranes, quick looks, many tomograms.
**Not for:** membrane thickness, curvature, separate leaflets or a final segmentation. Masks have 20 Å voxels; use MemBrain-seg for those.

> Independent project, not affiliated with or endorsed by the MemBrain authors. The network learned from MemBrain-seg masks.

## Install

Python 3.8 or newer.

```bash
cd membrain-lite                  # this folder
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_smoke.py        # CPU only, about a minute
```

## Run

```bash
python scripts/fastmem.py segment TS_001.mrc TS_002.mrc --out masks --png
```

You get `TS_001_membrane.mrc` (0/1 mask, 20 Å voxels), a picture to check, and `summary.csv`.

## Before you start: two things that matter

1. **Density must be dark.** If membranes and ribosomes are *bright* in your tomogram, add `--light`. WarpTools inverts contrast unless you reconstruct with `--dont_invert`, so check. The wrong contrast still gives a mask, just a wrong one. The tool prints a warning if it suspects a problem, but it can be a false alarm: look at your tomogram before adding `--light`.
2. **Use deconvolved tomograms**, such as WarpTools `reconstruction/deconv`. Raw ones give many false membranes.

Then **look at the `--png` pictures** for a few tomograms before trusting the rest.

## Tips

| You want to | Do this |
|---|---|
| Go faster | Give all tomograms in one command (`*.mrc`); the model loads only once |
| Skip empty ice above and below | `--zrange 100 300` (the mask still covers the full volume) |
| Remove false membranes | `--threshold 0.9` (default 0.7) |
| Find fainter membranes | `--threshold 0.5` |
| Get the mask on the original grid | `--full-res` |
| Try your own cut-offs | `--prob` saves the probability map |
| Run without a GPU | `--device cpu`, about a minute per tomogram on 8 cores |
| Fix a missing or wrong pixel size | `--apix 10` |
| Redo an existing output folder | `--overwrite` |

Any voxel size up to 20 Å works. Expect more mistakes in noisy tomograms, coarse tilt steps (10°), and tomograms with little membrane. Ice balls and support-film edges can be marked as membrane.

## Distance from picks to membranes

```bash
python scripts/fastmem.py segment TS_001.mrc --out masks_picks --picks picks.star --tomo TS_001.tomostar
```

This writes `TS_001_pick_distances.csv`, in Å; 0 means inside the mask.

- One tomogram at a time. `--tomo` is its name exactly as in the picks file.
- Picks are a RELION STAR file or a CSV with `x,y,z`, in pixels from the corner of the **full** tomogram.
- If the picks use another pixel size than the tomogram, add `--picks-apix`.

## Poor masks on your data? Train on it

Make masks for 6-14 tomograms with MemBrain-seg or by hand, and list them in `pairs.csv`:

```
tomogram,mask,split
TS_001.mrc,TS_001_mask.mrc,train
TS_002.mrc,TS_002_mask.mrc,test
```

```bash
python scripts/fastmem.py train --pairs pairs.csv --out my_model --init assets/unet_empiar13391_20A.npz --steps 2000
python scripts/fastmem.py segment TS_003.mrc --out masks_new --weights my_model/weights.npz
```

- Use a GPU; it takes a few minutes. Leave out `--init` and `--steps` to train from scratch.
- Never put the same tomogram in both `train` and `test`.
- Training volumes must be at least 960 Å along x, y and z.
- `python scripts/fastmem.py score --pairs pairs.csv` compares masks with your `test` rows.

## More

- All options: `python scripts/fastmem.py segment --help`
- Method, tests and limits: [docs/report.md](docs/report.md)
- Claude Code skill: `mkdir -p ~/.claude/skills && cp -r claude-skill/membrane-fast ~/.claude/skills/`

## Citation and licence

Please cite MemBrain v2, which made the training labels ([doi:10.1038/s41592-026-03178-8](https://doi.org/10.1038/s41592-026-03178-8)), and the training data, EMPIAR-13391 ([doi:10.6019/EMPIAR-13391](https://doi.org/10.6019/EMPIAR-13391)).

Code and weights are public domain ([the Unlicense](LICENSE)): use them for anything. Other people's work we relied on is listed in [THIRD_PARTY.md](THIRD_PARTY.md).
