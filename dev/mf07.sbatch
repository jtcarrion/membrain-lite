#!/bin/bash
#SBATCH --job-name=memskill
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=02:00:00
set -eo pipefail; export OMP_NUM_THREADS=8; cd /path/to/project/membrane_fast/skill_test/work; T=/path/to/membrain-lite/scripts/fastmem.py
python -u /path/to/project/membrane_fast/scripts/mf07_stress.py /path/to/project /path/to/membrain-lite
echo "== score (bundled weights)"; python -u $T score --pairs ../pairs/pairs.csv --out ../scores_bundled.csv
for s in 1 2; do echo "== train from scratch, seed $s"; python -u $T train --pairs ../pairs/pairs.csv --out ../train_seed$s --seed $s; done
D=$(dirname $(sed -n 2p ../pairs/pairs.csv | cut -d, -f1)); Z=$(grep TS_0762 /path/to/project/milopyp/data/crop.csv | head -1); echo "$Z"
echo "== whole command, 8 tomograms, GPU"; ls $D/TS_07{43,51,57,58,62,65,67,75}_10.00Apx.mrc > l; time python $T segment $(cat l) --out ../seg_gpu
echo "== whole command, 1 tomogram, 8 CPU cores"; time python $T segment $(sed -n 5p l) --out ../seg_cpu --device cpu --png --full-res --picks /path/to/project/membrane_distance/tables/picks_3deg.csv --tomo TS_0762
echo ALL DONE
