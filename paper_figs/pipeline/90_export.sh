#!/bin/bash
# copy the rebuilt figures into the paper worktree with the same branch name as this checkout; another one: DOCS=<path> 90_export.sh
source "$(dirname "$0")/config.sh"
set -e
DOCS=${DOCS:-$HOME/Dropbox/Projects/current/Kick-starting-Docs/.claude/worktrees/$(git -C "$CODE" branch --show-current)}
[ -f "$DOCS/main.tex" ] || { echo "no paper checkout in $DOCS"; exit 1; }
put(){ cp "$OUT/$1" "$DOCS/$2"; echo "$2"; }
put fig3/final/fig3_v2.pdf plots/fig3_demo_episode.pdf
put fig3/final/fig3_v2.png plots/fig3_demo_episode.png
put fig4/fig4_col2_k6.png plots/fig4_policy_map.png
put fig5/fig_movement_types.png plots/fig_movement_types.png
put fig6/fig7_former.png plots/fig7_former.png
put emp/fig_empowerment.pdf plots/fig_empowerment.pdf
put goals/fig_goals_objects.pdf plots/fig_goals_objects.pdf
put goals/goal_map_single.pdf plots/fig_goal_map_single.pdf
put fig8/fig_type_entropy.png plots/fig_type_entropy.png
put fig9/fig9_early_learning.png plots/fig9_early_learning.png
put fig10/fig_reset.png plots/fig_reset.png
for f in fig_bump.png fig_bump.csv fig_goal_sequences.png fig_goal_sequences.csv fig_goal_sequence_demo.png; do put supp/$f plots/$f; done
put fig5/fig_movement_types.svg figures/fig_movement_types.svg
put fig6/fig7_former.svg figures/fig7_former.svg
put emp/fig_empowerment.svg figures/fig_empowerment.svg
put goals/fig_goals_objects.svg figures/fig_goals_objects.svg
put goals/goal_map_single.svg figures/fig_goal_map_single.svg
put fig8/fig_type_entropy.svg figures/fig_type_entropy.svg
put fig9/fig9_early_learning.svg figures/fig9_early_learning.svg
put fig10/fig_reset.svg figures/fig_reset.svg
pdftocairo -svg $OUT/fig3/final/fig3_v2.pdf $DOCS/figures/fig3_demo_episode.svg; echo figures/fig3_demo_episode.svg
