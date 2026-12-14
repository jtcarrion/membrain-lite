# Third-party work and licences

Checked on 14 December 2026 at the pages linked below. This is a record of what those pages say, not legal advice.

## Summary

| Item | Stated licence | In this repository? |
|---|---|---|
| MemBrain-seg code | BSD-3-Clause | No code copied or imported |
| MemBrain-seg weights, Zenodo record (v10_0) | CC BY 4.0 | No |
| **MemBrain-seg weights v10 beta (our teacher)** | **No licence stated where it is downloaded** | Not the file itself; our weights were trained on its output |
| MemBrain-seg training dataset | CC BY 4.0 | No |
| EMPIAR-13391 tomograms | CC0 | Only as slices in one figure; our weights were trained on them |
| easymode networks | GPL-3.0 | No; only its results, in the benchmark |
| torch, numpy, scipy, mrcfile, matplotlib | BSD-type or PSF-type | No; installed separately |

**Our code and documents** are under BSD-3-Clause (`LICENSE`), the same licence as MemBrain-seg's code.

**Our weights** (`assets/unet_empiar13391_20A.npz`) are *not yet* covered by a licence. See "Open question".

## MemBrain-seg

- **Code.** <https://github.com/teamtomo/membrain-seg/blob/main/LICENSE>: "BSD License. Copyright (c) 2023, Lorenz Lamm. All rights reserved. Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: [...] 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission." `pyproject.toml` says "BSD 3-Clause License".
- **Weights on Zenodo.** <https://doi.org/10.5281/zenodo.10633840>, "MemBrain-seg Model Weights", version 10.0, file `MemBrain_seg_v10_0.ckpt`, licence "cc-by-4.0". This is not the file we used: the size differs, and the record does not mention v10 beta.
- **Weights we used.** `MemBrain_seg_v10_beta.ckpt`, the "current best model" linked from the [README](https://github.com/teamtomo/membrain-seg#readme) to Google Drive. Neither the README, the documentation nor the paper gives a separate licence for this file. We found no non-commercial or other restriction either.
- **Training data.** <https://doi.org/10.5281/zenodo.15089686>, "MemBrain-seg training dataset", licence "cc-by-4.0", described as "Training data used for training the MemBrain_seg_v10_alpha model". We did not use it directly. We found no separate statement of what v10 beta was trained on.
- **Paper.** <https://doi.org/10.1038/s41592-026-03178-8>: "This article is licensed under a Creative Commons Attribution 4.0 International License". Its availability statements do not mention a licence for the weights.

## Open question: our weights

The labels were masks made by running MemBrain-seg v10 beta on EMPIAR-13391. Whether a network trained on another network's output needs permission from that network's authors is not settled, and no terms are stated for v10 beta. The related terms we found (BSD-3-Clause, CC BY 4.0) are permissive and ask for credit. So nothing found forbids sharing the weights, but we do not claim that the matter is clear. To close it:

1. ask the MemBrain authors which terms apply to v10 beta, and whether they are content with these weights being shared;
2. then state a licence for our weights here and in the README (CC BY 4.0 would match their Zenodo weights).

Until then, no licence is granted for the weights file. Whatever the answer, please cite MemBrain v2 when you use it.

## EMPIAR-13391

<https://www.ebi.ac.uk/empiar/EMPIAR-13391/>, DOI 10.6019/EMPIAR-13391. [EMPIAR policies](https://www.ebi.ac.uk/empiar/policies/): "All data in EMPIAR is freely and publicly available to the global community under the CC0 licence". CC0 does not require credit; we cite the authors because it is right to.

## easymode and TeamTomo (benchmark only)

- easymode: code GPL-3.0 (<https://github.com/mgflast/easymode/blob/master/LICENSE.txt>: "This software is licensed under the GNU General Public License, version 3"); weights "gpl-3.0" (<https://huggingface.co/mgflast/easymode-v2>).
- TeamTomo `torch-segment-tomogram`: BSD-3-Clause (its README: "The code in this package is BSD-3-Clause licensed"; repository licence: <https://github.com/teamtomo/teamtomo/blob/main/LICENSE>).

Neither was used to train our network. No code, weights or mask files from them are included. `dev/mf03_teamtomo.py` imports `torch_segment_tomogram`, as a record of the benchmark. The tool does not. The benchmark figure shows masks made with it.

## Python packages

Installed by the user, not shipped here.

| Package | Licence | Source |
|---|---|---|
| PyTorch | BSD-3-Clause type | <https://github.com/pytorch/pytorch/blob/main/LICENSE> |
| NumPy | BSD-3-Clause | <https://github.com/numpy/numpy/blob/main/LICENSE.txt> |
| SciPy | BSD-3-Clause | <https://github.com/scipy/scipy/blob/main/LICENSE.txt> |
| mrcfile | BSD-3-Clause | <https://github.com/ccpem/mrcfile/blob/master/LICENSE.txt> |
| Matplotlib | Matplotlib licence (PSF type): "nonexclusive, royalty-free, world-wide license" | <https://github.com/matplotlib/matplotlib/blob/main/LICENSE/LICENSE> |

Their binary packages can bundle other libraries with their own terms (for example CUDA with PyTorch). We did not review those.

## Is any code copied?

Our scripts import only the packages above, plus pandas and `torch_segment_tomogram` in `dev/`. We compared them line by line (ignoring spaces) with the Python sources of MemBrain-seg, easymode and `torch-segment-tomogram`. The only shared lines were boilerplate such as `if __name__ == '__main__':`. The network is a plain 3D U-Net, a widely published design. Such a comparison cannot find code that was reworded.
