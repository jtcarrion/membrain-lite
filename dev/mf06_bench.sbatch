#!/bin/bash
#SBATCH --job-name=membench
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=03:00:00
# Benchmark: our small U-Net and sheet filter, TeamTomo (easymode), MemBrain fast. Same slabs, same GPU, one after another.
set -eo pipefail; O=/path/to/project; F=$O/membrane_fast; cd $F/bench; MP=python; export OMP_NUM_THREADS=8; echo "start $(date)"
$MP -u $F/scripts/mf02_ours.py $O; $MP $F/scripts/mf04_slabs.py $O
( source /path/to/teamtomo_env.sh; $TTSEG_PY -u $F/scripts/mf03_teamtomo.py $F )
set +u; conda activate membrain; echo tomo,method,read,run > time_membrain.csv
for t in $($MP -c "import json;s=json.load(open('split.json'));print(*[t for k in s for t in s[k]['test']])"); do a=$(date +%s.%N); membrain segment --tomogram-path slabs/${t}_deconv.mrc --ckpt-path /path/to/MemBrain_seg_v10_beta.ckpt --out-folder membrain/$t/ --no-test-time-augmentation > $F/logs/bench_membrain_$t.log 2>&1 || { echo "FAILED membrain $t"; tail -5 $F/logs/bench_membrain_$t.log; exit 1; }; echo "$t,MemBrain fast (whole command),0,$(awk "BEGIN{print $(date +%s.%N)-$a}")" >> time_membrain.csv; done; echo membrain done
OMP_NUM_THREADS=1 $MP $F/scripts/mf05_score.py $O; rm -f slabs/*.mrc; echo "ALL DONE $(date)"
