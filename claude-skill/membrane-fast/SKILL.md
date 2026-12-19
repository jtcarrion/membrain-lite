---
name: membrane-fast
description: Segment membranes in cryo-ET tomograms in about a second each with a small 3D U-Net taught by MemBrain-seg, and measure particle-to-membrane distances. Use this whenever the user wants membrane masks or a quick membrane segmentation, wants to know which picks sit on, near or far from a membrane, wants to filter or colour picks by membrane distance, needs masks for many tomograms cheaply or without a GPU, asks for a faster alternative to MemBrain, or wants to train, fine-tune or score a membrane network on their own tomograms - even if they only say "segment the membranes" or "remove the membrane picks". Also says when MemBrain-seg or TeamTomo/easymode is the better choice.
---

# Fast membrane segmentation

Independent tool; not affiliated with or endorsed by the MemBrain authors.

`scripts/fastmem.py` turns a tomogram into a 20 Å membrane mask, about 3 s per tomogram including reading on an A100. Bundled weights: trained on 28 *Dictyostelium* lamella tomograms (EMPIAR-13391), with MemBrain-seg masks as labels.

```bash
PY=python   # any Python with torch, numpy, scipy, mrcfile, matplotlib
T=~/.claude/skills/membrane-fast/scripts/fastmem.py   # or wherever this skill is installed
```

## Is this the right tool?

| Need | Use |
|---|---|
| Distances from picks to membranes, filtering picks, a quick look, hundreds of tomograms | **this** |
| Membrane surface, thickness, curvature, morphometrics, two leaflets, a published segmentation | MemBrain-seg, full setting. 20 Å voxels cannot show these |
| Only the surest membranes, few false calls, on a new kind of sample | TeamTomo `torch-segment-tomogram` (easymode); cautious and misses faint membranes |

The bundled weights were trained on EMPIAR-13391 and tried on three tomograms each of three other datasets (Dice 0.72-0.80 against MemBrain's full setting). **On any other dataset, check before trusting them** (below). That step is what separates a fast answer from a fast wrong one.

## Segment

```bash
$PY $T segment TS_001.mrc TS_002.mrc --out masks --png
$PY $T segment *.mrc --out masks --picks picks.star    # adds the distance of every pick, for all tomograms
```

Give **deconvolved** tomograms with density **dark** (the WarpTools `reconstruction/deconv` output). Any voxel size up to 20 Å works; the tool resamples and reads the size from the header.

| Option | Use |
|---|---|
| `--light` | density is bright in the input |
| `--zrange Z0 Z1` | only these slices, for speed. The mask still covers the full volume, so pick coordinates need no shift |
| `--threshold` | default 0.7. Use 0.5 to miss less, 0.9 for fewer false calls |
| `--picks`, `--tomo`, `--picks-apix` | CSV (x,y,z) or RELION STAR, in pixels; `--picks-apix` if those pixels are not the tomogram's (RELION exports often differ). Coordinates must count from the corner of the **full** tomogram, not a cropped slab; the tool prints the columns it used, and `--picks-cols cx,cy,cz` picks others. One file can cover many tomograms: `TS_001.tomostar` matches `TS_001.mrc` and `TS_001_10.00Apx.mrc`; `--tomo NAME` is only for a single tomogram whose name differs. Files with `_rlnCenteredCoordinate...` only are refused |
| `--overwrite` | redo finished tomograms |
| `--png`, `--prob`, `--full-res` | picture, probability map, mask on the input grid |
| `--device cpu` | no GPU: about 1 min per tomogram on 8 cores |

Outputs per tomogram: `<name>_membrane.mrc` (0/1, 20 Å), `<name>_pick_distances.csv` (Å; 0 = inside the mask), and for the whole run `all_pick_distances.csv` and `summary.csv`.

**Continuing.** The same command skips finished tomograms, so rerun it after a job limit or when tomograms were added. With `--picks` the distances are always recomputed from the saved masks, without the network. It stops, rather than reuse a mask, if the mask was made with other settings or weights, by an older version, or before its tomogram last changed: use a new `--out` or `--overwrite`. Jobs running at the same time need separate `--out` folders, because they would overwrite each other's summary tables.

**Run many tomograms in one command**: the model loads once and files are read ahead. One GPU is plenty. On a shared cluster submit a job instead of using the login node; ask the user for the partition and account, for example:
`sbatch -p <gpu-partition> --gres=gpu:1 -c 8 --mem=64G -t 00:30:00 --wrap "$PY $T segment ... --out masks --png"`

## Check the result

1. **Look at the pictures** of 3 or more tomograms, including one with little membrane. This catches nearly everything.
2. **Contrast.** A wrong sign does not give an empty mask; it gives a plausible-looking wrong one. The tool tests this on the first three tomograms and prints a warning. It can be a false alarm (3 of 15 correct tomograms set it off), so look at the tomogram before adding or dropping `--light`.
3. **Raw input** over-marks noisy tomograms badly (half of the near-membrane calls were wrong in the 10° set). Deconvolve first.
4. **Known weak spots:** nearly membrane-free tomograms, ice balls (it outlines them), very noisy data.
5. On a new dataset, make MemBrain masks for 2-3 tomograms and run `score`. As a guide: above 0.8 for `near150_right` and `near150_found` is good for pick work. MemBrain agrees with itself at Dice of about 0.82 when its settings change, so do not expect 1.0.

If noisy data gives false specks, remove small pieces before raising the threshold: raising `MIN_VOXELS` in the script from 250 to 4000 took correct calls from 82% to 89% on 10° data, at the cost of small vesicles.

## Adapt it to other data

Worth doing when the check fails; it takes minutes. Make MemBrain masks (or hand-corrected ones) for 6-14 tomograms, then:

```bash
# pairs.csv:  tomogram,mask,split[,z0,z1]      split = train or test; tomogram and mask cover the same volume
$PY $T train --pairs pairs.csv --out my_model                                   # from scratch, ~4 min on an A100
$PY $T train --pairs pairs.csv --out my_model --init $(dirname $T)/../assets/unet_empiar13391_20A.npz --steps 2000   # fine-tune
$PY $T segment ... --weights my_model/weights.npz
```

- **Split by tomogram, never by patch**; neighbouring patches share the same membranes, so a patch split looks far better than it is.
- Include sparse and noisy tomograms: those are where it fails.
- Six training tomograms already gave most of the accuracy (Dice 0.83 / 0.66, against 0.84 / 0.70 with 28).
- The network copies its teacher, mistakes included. Fix or drop bad masks before training. Fine-tuning has been run but not compared with training from scratch.
- Every training volume must be at least 960 Å (48 voxels at 20 Å) along x, y and z, including after `z0,z1`. The tool does not check this: thinner volumes train badly without a warning, so check it first.

## Reporting

State the tool and threshold, the 20 Å voxel size, and that labels came from MemBrain-seg, and cite MemBrain v2. Distances are to the mask edge, not the bilayer centre, with about 20 Å uncertainty. Do not call agreement with MemBrain "accuracy": it is agreement with another network.

Read `references/report.md` for the maths, architecture, training recipe, full benchmark, stress tests and limits, or when the user asks how it works or how well.
