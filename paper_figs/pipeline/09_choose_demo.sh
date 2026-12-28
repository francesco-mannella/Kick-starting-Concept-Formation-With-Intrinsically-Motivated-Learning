#!/bin/bash
# chooses the demo seed, episode and goal for Figs 3-5 from movement types and grasp/match segments; needs demos_work and aff_records for every seed
source "$(dirname "$0")/config.sh"
set -e -o pipefail
A=$SWEEP/analysis
mkdir -p $OUT
miss=$(for s in $(seed_list); do [ -f $A/demos_work/seed_$s/parasite_$s/simulations/parasite_$s/storage/final_ckpt/eval/trajectory_df.csv ] || echo $s; done | sed -n '1p;$p' | paste -sd-)
if [ -n "$miss" ]; then capped 12G $PY $CODE/src/policy_demos.py --sweep $SWEEP --work $A/demos_work --out $A/demos_extra --seeds $miss --epoch $LAST --parallel 2 > $A/demos_extra.out 2>&1 || true; fi
miss=$(for s in $(seed_list); do [ -f $A/aff_records/aff_$s.npz ] || echo $s; done | sed -n '1p;$p' | paste -sd-)
if [ -n "$miss" ]; then capped 12G $PY $CODE/src/behaviour_affordance.py record --root $SWEEP --seeds $miss --epoch $LAST --out $A/aff_records --parallel 4 > $A/aff_extra.out 2>&1; fi
miss=$(for s in $(seed_list); do [ -f $A/records/r5s5_$s.npz ] || echo $s; done | sed -n '1p;$p' | paste -sd-)
if [ -n "$miss" ]; then
  mkdir -p $A/records_extra
  capped 12G $PY $CODE/src/map_flexibility.py --root $SWEEP --out $A/records_extra --seeds $miss --epoch $LAST --id $ID --parallel 2 --name records --desc records > $A/records_extra.out 2>&1 || true
  for s in $(seed_list); do [ -f $A/records/r5s5_$s.npz ] || cp $A/records_extra/records/r5s5_$s.npz $A/records/; done
fi
for s in $(seed_list); do [ -f $A/records/r5s5_$s.npz ] && [ -f $A/demos_work/seed_$s/parasite_$s/simulations/parasite_$s/storage/final_ckpt/eval/trajectory_df.csv ] && [ -f $A/aff_records/aff_$s.npz ] || { echo "missing inputs for seed $s"; exit 1; }; done
capped 8G $PY $PIPE/lib/choose_demo.py | tee $OUT/choose_demo.log
