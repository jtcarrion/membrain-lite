# Fast membrane segmentation for cryo-ET: technical report

EMPIAR-13391 (*Dictyostelium* FIB lamellae), 13 December 2026.

**Contents:** 1 Summary · 2 Why it works · 3 Data · 4 The method, step by step · 5 Architecture · 6 Training · 7 How it was scored · 8 Results · 9 What breaks it · 10 What we tried that failed · 11 Limits · 12 Reproducing it · 13 Credits

## 1. Summary

A small 3D U-Net (353,601 parameters, 1.4 MB) marks membranes in a cellular tomogram in **0.7 s on an A100**, plus about 2 s to read the file. It was trained by ordinary supervised learning, with MemBrain-seg masks as the labels.

| | Our network | MemBrain-seg, fast setting | TeamTomo (easymode) |
|---|---|---|---|
| Time per tomogram, one A100 | **0.7 s** + 2.4 s reading | 29 s, whole command | 41 s + 1 s reading |
| 3°: near-membrane picks, calls right / found | **96% / 94%** | reference | 98% / 84% |
| 10°: near-membrane picks, calls right / found | **82% / 87%** | reference | 94% / 58% |
| Output voxel | 20 Å | 10 Å | 10 Å |
| Trained on this dataset? | **yes** (28 other tomograms) | no | no |

"Near-membrane" means a particle pick within 150 Å of a membrane. TeamTomo is shown with raw tomograms as input, its better setting here, at its default threshold.

The times are not like for like: 0.7 s is computing only, 29 s is MemBrain's whole command. Timed the same way, see "Speed, like for like" in section 8.

**Two warnings about this table.** MemBrain is the reference, not the truth, and our network learned from it, so the comparison favours us. And these tomograms come from the dataset it was trained on; section 8 has a small test on three other datasets.

**Verdict.** Good enough to replace MemBrain for rough work on the 3° tomograms: distances from picks to membranes, filtering picks, quick looks. On the 10° tomograms it is usable but over-marks noisy ones. Use MemBrain when the membrane surface itself is the result.

## 2. Why it works

Three ideas carry the speed.

1. **A membrane is still visible at 20 Å voxels.** A bilayer is about 40-50 Å thick, so it spans 2-3 voxels. Doubling the voxel from 10 to 20 Å leaves 8 times fewer voxels to process.
2. **The question is simpler.** For "is this pick near a membrane?", an error of one 20 Å voxel does not matter, so a small network is enough.
3. **A larger network already solved the hard part.** MemBrain-seg learned membranes from expert-corrected annotations of many datasets. We only copy its answer for one kind of data. This is *knowledge distillation*: a small student network trained on the output of a large teacher. No membranes had to be drawn by hand.

## 3. Data

| | 3° set | 10° set |
|---|---|---|
| Tomograms | WarpTools, deconvolved, 10 Å voxels, 808 × 808 × 394, density dark | same |
| Labels (teacher) | MemBrain-seg v10 beta, no test-time averaging, on the picked slab | MemBrain-seg v10 beta, 8-fold averaging, on full tomograms reconstructed from a different (etomo) alignment pipeline run |
| Training tomograms | 14 | 14 |
| Held-out test tomograms | 8 | 6 |

- **Slab:** only the z range that holds particle picks was used, so most empty volume above and below the lamella is excluded.
- **Selection:** tomograms with at least 0.5% membrane, sorted by membrane content and sampled evenly, so both sets run from sparse to crowded.
- **Split:** by whole tomogram, fixed before training, with none of the five-per-dataset pilot tomograms in the test set.
- Training: TS_0818 0801 0765 0813 0757 0805 0809 0758 0759 0767 0828 0775 0787 0794 (3°); TS_1099 1055 1104 1093 1042 1065 1043 1108 1082 1076 1061 1098 1058 1035 (10°).
- Test: TS_0797 0777 0743 0751 0820 0802 0762 0795 (3°); TS_1084 1118 1057 1023 1021 1088 (10°).

## 4. The method, step by step

**Image.** Tomogram V (10 Å) is averaged in 2 × 2 × 2 blocks to 20 Å, then normalised over the slab and sign-flipped so that density is bright:

    x = clip( −(V₂₀ − mean(V₂₀)) / SD(V₂₀), −5, +5 )

**Label.** The teacher mask M (0/1 at 10 Å) is averaged in the same blocks. A 20 Å voxel counts as membrane when at least 2 of its 8 small voxels do, which keeps thin membranes connected. Connected pieces (26-neighbour) under 250 voxels are dropped.

    y = [ mean₂(M) ≥ 0.25 ],  pieces ≥ 250 voxels

**Network.** f(x) gives one number per voxel, and the sigmoid turns it into a probability p = 1 / (1 + exp(−f(x))).

**Prediction.** The volume is mirror-padded by 8 voxels, then run in z chunks of 48 slices with 16 slices of context on either side. x and y are never tiled, so there are no seams in the image plane.

**Mask.** m = [ p > 0.7 ], then pieces under 250 voxels are dropped.

**Distance.** For every voxel, the Euclidean distance transform gives the distance to the nearest mask voxel. For a pick at pixel c:

    d(c) = 20 Å × min over mask voxels v of | v − voxel(c) |

It is 0 inside the mask, is measured to the mask edge (not the bilayer centre), and has a resolution of about one 20 Å voxel.

## 5. Architecture

A three-level 3D U-Net. Each block is (3×3×3 convolution → batch normalisation → ReLU) twice.

    input 1 ─ block a: 16 ─────────────────────── skip ─┐
                 │ max-pool ÷2                           │
              block b: 32 ────────── skip ─┐             │
                 │ max-pool ÷2             │             │
              block c: 64 ─ up ×2 ─ concat(64+32) ─ block d: 32
                                                     │ up ×2
                                          concat(32+16) ─ block e: 16 ─ 1×1×1 conv ─ output 1

| Part | Channels in → out | Grid | Parameters |
|---|---|---|---|
| a | 1 → 16 | 20 Å | 7,408 |
| b | 16 → 32 | 40 Å | 41,600 |
| c | 32 → 64 | 80 Å | 166,144 |
| d | 96 → 32 | 40 Å | 110,720 |
| e | 48 → 16 | 20 Å | 27,712 |
| output | 16 → 1 | 20 Å | 17 |
| **Total** | | | **353,601** |

- Upsampling is nearest-neighbour, with no learned up-convolutions (fewer parameters, no checkerboard pattern).
- Each output voxel can see 44 voxels (880 Å) across. That is enough to tell a continuous sheet from a round particle.
- TeamTomo's membrane network has 19.6 million parameters, 55 times more.

## 6. Training

**It was traditional supervised training. No weight was set or adjusted by hand.** All 353,601 weights started random and were changed only by gradient descent on the loss below. People (and this report) chose the recipe around it: network size, learning rate, augmentations. Between the pilot and the final run, the training set grew from 6 to 28 tomograms and the steps from 3,000 to 6,000. Nothing else was tuned; the only number picked from results is the 0.7 threshold, and that was picked on the training tomograms.

**Loss** over a batch, with prediction p and label y:

    L = BCE(p, y) + 1 − (2·Σ p·y + 1) / (Σ p + Σ y + 1)

Binary cross-entropy scores each voxel. The second term is soft Dice, which scores the overlap. It matters because only 1-10% of the voxels are membrane: without it, predicting "no membrane" everywhere would already look good.

| Setting | Value |
|---|---|
| Patches | 48³ voxels (960 Å), 12 per batch |
| Sampling | 60% placed around a membrane voxel, 40% anywhere |
| Augmentation | 90° turns in the xy plane, flips in x, y, z, brightness scale 0.7-1.3 and shift ±0.2, added noise up to 0.4 SD |
| Optimiser | AdamW, one-cycle learning rate, peak 0.002 |
| Length | 6,000 steps, **224 s on one A100**, mixed precision |
| Threshold | best mean Dice on the training tomograms out of 0.3, 0.5, 0.7 |

Turns are only in the xy plane because the missing wedge makes z look different from x and y.

## 7. How it was scored

All masks were brought to 20 Å and cleaned the same way. A = our mask, B = the reference.

- **Dice** = 2·|A∩B| / (|A|+|B|). Harsh for thin sheets: being one voxel off can halve it.
- **Precision / recall at 20 Å:** share of our mask within one voxel of the reference / share of the reference within one voxel of ours.
- **Near-membrane calls (the one that matters for picks):** for every particle pick, is it within 150 Å of a membrane? *Right* = share of our "yes" calls that MemBrain agrees with. *Found* = share of MemBrain's "yes" picks we also call.

**Checks that do not use MemBrain's masks.** No ground truth exists, so three indirect checks were added: how dense the mask is in the raw tomogram compared with its surroundings 60-120 Å away; how many miloPYP membrane-cluster picks it covers; how many known ribosome centres it wrongly includes.

## 8. Results

**Against MemBrain's fast setting** (14 unseen tomograms; 2,491 near-membrane picks in 3°, 681 in 10°):

| Method | 3° Dice | 3° right / found | 10° Dice | 10° right / found |
|---|---|---|---|---|
| **Our network** | **0.84** | **96% / 94%** | **0.70** | **82% / 87%** |
| Our network, pilot (6 training tomograms) | 0.83 | 96% / 93% | 0.66 | 79% / 86% |
| TeamTomo, raw input | 0.66 | 98% / 84% | 0.31 | 94% / 58% |
| TeamTomo, deconvolved input | 0.59 | 100% / 77% | 0.21 | 100% / 47% |
| Sheet filter (no learning) | 0.41 | 77% / 72% | 0.22 | 60% / 62% |
| *MemBrain with 8-fold averaging* | | | *0.82* | *98% / 86%* |

The last row is the yardstick: MemBrain agrees with *itself* at only Dice 0.82 when its settings and the input reconstruction change. Our 0.84 on 3° is at that level; our 0.70 on 10° is below it.

**Against MemBrain's full setting (10° only):** 76% right, 92% found (599 picks). The pass mark, set before the pilot, was 80% for both, with this reference for 10°. So **3° passes and 10° narrowly fails** on false calls.

**By tomogram (right calls / all calls / MemBrain's picks).** The 10° false calls come mainly from one tomogram:

| 3° | | 10° | |
|---|---|---|---|
| TS_0743 | 70 / 80 / 83 | TS_1021 | 134 / 136 / 143 |
| TS_0751 | 201 / 211 / 214 | TS_1023 | 115 / 135 / 129 |
| TS_0762 | 413 / 431 / 420 | TS_1057 | 88 / 95 / 101 |
| TS_0777 | 180 / 181 / 209 | **TS_1084** | **68 / 131 / 88** |
| TS_0795 | 475 / 492 / 500 | TS_1088 | 128 / 144 / 146 |
| **TS_0797** | **75 / 83 / 141** | TS_1118 | 59 / 84 / 74 |
| TS_0802 | 598 / 619 / 601 | | |
| TS_0820 | 321 / 328 / 323 | | |

TS_0797 and TS_1084 are the sparsest test tomograms of their sets. **Expect the worst results where there is little membrane.**

**Checks without MemBrain's masks:**

| | 3° MemBrain | 3° ours | 3° TeamTomo | 10° MemBrain | 10° ours | 10° TeamTomo |
|---|---|---|---|---|---|---|
| Slab marked as membrane | 5.4% | 5.3% | 2.9% | 3.1% | 3.1% | 0.7% |
| Extra density, in SD (higher = denser) | 0.55 | 0.57 | 0.82 | 0.50 | 0.58 | 0.88 |
| miloPYP membrane picks covered | 84% | 86% | 81% | 51% | 56% | 32% |
| Known ribosomes inside the mask | 1.0% | 1.0% | 0.6% | 5.4% | 6.8% | 3.4% |

Ours behaves like MemBrain on all of them. TeamTomo draws thinner masks on only the clearest membranes, which raises its density score and lowers its coverage: it is the *cautious* tool, not a worse-aimed one. The miloPYP clusters were themselves picked out using MemBrain distances, so that row is not fully independent.

**TeamTomo at its best threshold.** Lowering its threshold from 0.5 to 0.05 raises what it finds to 88% (3°) and 68% (10°), with 96% and 88% of calls right. That threshold was chosen on the test tomograms, so it is a best case. It still finds less than our network against this reference.

**Repeatability.** Training again from scratch with two other random starts, using the released command, gave mean Dice 0.776 and 0.777 over the 14 test tomograms; the released weights give 0.777 (reference: the training-style masks, so MemBrain's full setting for 10°). Each run took about 225 s.

**Speed**, one A100, average of the 14 test tomograms:

| | Reading | Computing |
|---|---|---|
| Our network, clean-up included | 2.4 s | 0.7 s |
| MemBrain-seg, fast setting | included | 29 s (whole command, loading the model each time) |
| TeamTomo | 1.0 s | 41 s |

**Speed, like for like** (14 December 2026, whole commands, one A100, full tomograms, 3 from each of five sets): 8-12 s against 23-47 s for MemBrain's fast setting when each tomogram is its own command (2.6-4.5 times faster), and 3.4-5.9 s per tomogram with three in one command (6-9 times faster than MemBrain run once per tomogram). Nodes were shared; MemBrain ran slower than usual in the 3° set, so the upper ends are generous to us.

**Where the gain comes from** (four test tomograms, network stage only, one change at a time): 20 Å instead of 10 Å voxels 7.9 times, no overlapping or padded windows 2.7 times, the smaller network 1.3 times, stitching on the GPU 1.1 times; 13.3 s to 0.43 s in all. The split depends somewhat on the order, and the steps in between were not scored.

**Other datasets.** Three tomograms per set, none used before. Reference: MemBrain's full setting. The second number is MemBrain's fast setting against the same reference. "Near" counts all voxels within 150 Å, not picks, so it cannot be compared with the tables above.

| Set | Dice | Near calls right | Near space found |
|---|---|---|---|
| EMPIAR-13391, 3° | 0.86 / 0.93 | 92% / 92% | 86% / 97% |
| EMPIAR-13391, 10° | 0.66 / 0.84 | 65% / 78% | 77% / 94% |
| *Chlamydomonas* (new) | 0.80 / 0.92 | 82% / 91% | 87% / 97% |
| EMPIAR-10499 (new) | 0.72 / 0.86 | 76% / 85% | 80% / 94% |
| *E. coli* (new, under 0.6% membrane) | 0.72 / 0.81 | 64% / 62% | 76% / 96% |

Three tomograms per set give an indication, not a ranking. Both networks share mistakes these scores cannot show, such as an outlined ice ball and what looks like a support-film edge.

In the 13391 benchmark above, the calculation is about 60 times faster than TeamTomo. Counting file reading, the whole job is about 14 times faster than TeamTomo and 9 times faster than MemBrain. Our reading is slower because it also bins the volume on the CPU. Peak GPU memory was 5.7 GB for ours and 10.4 GB for TeamTomo.

The whole command on **8 full tomograms (not slabs) took 22 s**, about 3 s each, including start-up and reading. On **8 CPU cores** with no GPU, one full tomogram took 37 s to compute, and 86 s for the whole command with the picture, full-size mask and pick distances.

## 9. What breaks it

Same 14 tomograms and reference. First row = normal use.

| Change | 3° right / found | 10° right / found | Lesson |
|---|---|---|---|
| None | 96% / 94% | 82% / 87% | |
| **Contrast flipped** | 58% / 41% | 35% / 30% | Useless, and the mask is *not* empty, so it can go unnoticed |
| **Raw instead of deconvolved tomogram** | 87% / 91% | **46% / 90%** | Over-marks badly on 10° |
| Whole tomogram instead of the slab | 97% / 93% | 81% / 87% | No real effect |
| 7, 13.3 or 16 Å input voxels | 96% / 93-94% | 81-84% / 85-87% | No real effect; resampling is safe |
| Threshold 0.3 | 94% / 95% | 75% / 90% | |
| Threshold 0.9 | 98% / 91% | 87% / 79% | |
| Smallest piece 4,000 instead of 250 voxels | 97% / 92% | 89% / 82% | The best lever for noisy data, but removes small vesicles |

The pixel-size rows resample the same 10 Å tomograms, so they test the resampling code, not tomograms reconstructed at those sizes.

**Contrast test.** With the right contrast the network marked more membrane than with flipped contrast in 13 of 14 tomograms (the exception is the sparse TS_0797). The tool therefore runs the first three tomograms both ways and warns if the flipped version wins in most of them. The warning can be wrong: run one at a time, 3 of the 15 tomograms in the five-dataset test set it off although their contrast was right (two from EMPIAR-10499, one *E. coli*). Look at the tomogram before changing anything.

## 10. What we tried that failed

**Sheet filter.** 73 flat plates covering all directions are matched to the tomogram by FFT. Each plate is +1 within 20 Å of its plane and negative from there to 60 Å, fading sideways with an 80 Å Gaussian. The best match over all plates is turned into a robust z-score. Fast (1 s) but weak: Dice 0.41 and 0.22. It also fires on the edges of ribosomes and ice, and misses strongly curved vesicles. Local shape alone does not separate membranes from crowded cytoplasm; learned context does.

**An earlier hand-built detector** (a sheet score per particle) agreed only weakly with MemBrain (distance correlation 0.26) and saved no masks.

## 11. Limits

- **Trained on one dataset, one species, one reconstruction recipe.** Three other datasets were tried with three tomograms each (section 8); agreement with MemBrain was usable but lower than on the 3° training set. Check before trusting it.
- **It inherits MemBrain's mistakes,** for example outlining ice balls (TS_0820). It also sometimes marks real membrane that MemBrain missed (one side of a double membrane in TS_1118), which the scores count as an error.
- **20 Å voxels.** It cannot separate the two leaflets, and membranes closer than about 40-60 Å can merge. Not for thickness, curvature or surface morphometrics.
- **Membranes parallel to the image plane** are weakened by the missing wedge, in the teacher as well as here.
- Picks close to each other are not independent, so the percentages are less certain than the pick counts suggest; only 8 and 6 test tomograms were used.

## 12. Reproducing it

The scripts are in the `dev/` folder of the membrain-lite repository. They are a record of what was run, not a pipeline to run elsewhere: they expect the authors' folder layout, masks and pick tables, none of which are included.

| Step | File |
|---|---|
| Pilot (sheet filter, first network) | `dev/mf01_pilot.py` |
| Split, final training, our masks | `dev/mf02_ours.py` |
| TeamTomo at commit 048c81a | `dev/mf03_teamtomo.py`, `dev/mf04_slabs.py` |
| Scores and picture | `dev/mf05_score.py`, `dev/mf06_bench.sbatch` |
| Stress tests, retraining, command timing | `dev/mf07_stress.py`, `dev/mf07.sbatch` |
| Released tool and weights | `scripts/fastmem.py`, `assets/unet_empiar13391_20A.npz` |

The released tool gives masks identical to the benchmark masks, voxel for voxel, on all 14 test tomograms.

![Our network against the others](figures/benchmark.png)

*One slice per tomogram. Left to right: tomogram, MemBrain, TeamTomo, our network ("small U-Net"), sheet filter. TeamTomo is shown with deconvolved input here; its better setting, raw input, is the one in the summary table.*

## 13. Credits

- **MemBrain-seg** (Lamm and colleagues; code BSD-3-Clause) supplied all training labels. Cite it when using these weights: [MemBrain v2, Nature Methods](https://www.nature.com/articles/s41592-026-03178-8), [code](https://github.com/teamtomo/membrain-seg).
- **TeamTomo `torch-segment-tomogram`** (BSD-3-Clause code) runs the **easymode** networks of So-Last, Burt, Hale and Allegretti (2026, [bioRxiv](https://doi.org/10.64898/2026.05.19.726344)) and Ais (Last et al., [eLife 2024](https://doi.org/10.7554/eLife.98552)); its weights are GPL-3.0.
- **Data:** EMPIAR-13391, [10.6019/EMPIAR-13391](https://doi.org/10.6019/EMPIAR-13391), Tuijtel et al. ([eLife](https://doi.org/10.7554/eLife.111639.1)).
- Licences and their sources: `THIRD_PARTY.md` in the membrain-lite repository.
