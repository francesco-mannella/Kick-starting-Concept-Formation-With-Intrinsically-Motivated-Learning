# 19. Measuring the policy-dependence of object-driven movement: the Cell Transfer Index and its mutual-information counterpart

Date 2026-12-02. Branch `grasp3t`. Code: `src/size_effect.py` (measure, offline analysis, training hook), `src/policy_stats.py --counterfactual` (post-hoc report), `src/plot_fig567.py` (Figs 8 and 9), tests in `src/test_size_effect.py`. Data and per-condition reports: `~/tmp/kss/ln/size_effect/` (server). Time courses: `~/tmp/kss/ln/fig567_grasp3t_min_cti.db` (mind2).

## 1. Question

The model selects, for each object, a motor policy stored in a prototype of a self-organising map. The claim to test is that the movement the agent produces depends on the learned association between object properties (size, orientation) and prototype policies, and not merely on the contact dynamics of the arm and the object. The standard test is a counterfactual: replace the policies of the prototypes (shuffle them, swap them between contexts, replace them by their mean) and compare the intact agent with the manipulated one.

Until now this comparison was made with the episode success rate, touch rate and the hit rate. These measures do not answer the question. Success counts the policy changes within an episode (at least two), not the attainment of a goal; shuffled policies reach success rates as high as or higher than the intact ones (for example 1.0 versus 0.83 in a single run of sweep 17PE), because any set of policies produces contact. They are also close to saturation in most runs, and they carry no information on how the movement depends on the object. This report introduces a scalar measure of the dependence of the movement on object size and rotation, a mutual-information counterpart of it, and describes how both replace success in every intact-versus-manipulated comparison.

## 2. Evaluation protocol

All measures use the same evaluation set. Each trained run is evaluated without motor noise on 180 perturbed episodes: 3 object sizes (small, medium, large; ctx 1-3) times 3 nominal object rotations (0, 22.5, 45 degrees) times 20 episodes, where the rotation of each episode is perturbed by a Gaussian with a standard deviation of 5 degrees and the object stretch by 5%. The draws are fixed (seed 12345), so every run, and every manipulated version of a run, sees the same 180 episodes. This is necessary because the standard evaluation is deterministic and contains only 18 distinct episodes per run. For each episode the five joint degrees of freedom (three of the arm, two of the claw) are recorded for steps 51-70, that is the first 20 steps after the policy onset. An episode is therefore a point of dimension 100 (5 joints x 20 steps), labelled with one of 9 cells (size x rotation).

Four manipulations of the prototype policies are used, applied to the prototypes the agent actually uses (those chosen as winners in at least two segments of the intact run, grouped by their dominant context):

- shuffle over all used prototypes: the policies of used prototypes are randomly permuted;
- shuffle within context: policies are permuted only among prototypes of the same dominant context;
- swap: the policies of the prototypes of each context are replaced by policies of the next context;
- constant mean: all used prototypes receive the mean policy.

An untrained agent (epoch 0) is used as a further reference. The environment random stream is restored before each evaluation, so the manipulated runs differ from the intact run only through the policies.

## 3. The Cell Transfer Index (CTI)

### 3.1 Definition

For each run (one seed) a decoder of the 9 cells is fitted on the trajectories of the intact run: a principal component analysis to 10 components followed by a linear discriminant classifier. The reference accuracy A_intact is obtained by stratified 5-fold cross-validation on the intact run, so that it is not inflated by fitting and testing on the same episodes. The decoder fitted on all intact episodes is then applied to the trajectories of the manipulated run, giving A_cond. The index is

CTI = (A_cond - 1/9) / (A_intact - 1/9).

CTI equals 1 when the manipulated run produces the cell-specific movement of the intact agent and 0 when its movement carries no information that the intact decoder can read. Two companions are computed from the same predictions: size kept and rotation kept, in which predictions and labels are reduced to the size or rotation factor (chance 1/3).

CTI is evaluated per seed, and a condition is summarised by the mean and standard error over seeds. A label-permutation null is computed for A_cond, and the paired difference between intact and manipulated runs can be tested over seeds.

### 3.2 Why it was chosen

Several simpler measures were tried and rejected.

- The share of the variance of the first principal component explained by size (with a permutation null), the measure used in report 18, does not separate intact from shuffled policies: in the MIN sweep it is 20.6% for the intact agent and 25.5% for the shuffled agent. Shuffling changes which prototype is selected for which object but keeps the dependence of the selection on size, so a size effect remains even though its direction is scrambled.
- The within-seed eta-squared of size on the joint trajectories is the same for intact, shuffled and constant-mean runs (0.45, 0.45, 0.40 excess over null), because contact mechanics alone make the trajectories size dependent.
- The consistency of the principal axis across seeds distinguishes intact from shuffled but not from constant-mean policies.

What the intact agent has, and the manipulated agents lack, is a specific mapping from object to movement. A decoder trained on the intact mapping and tested on the manipulated one measures exactly the preservation of this mapping, and it is invariant to any change that does not affect it.

### 3.3 Robustness

CTI conclusions do not depend on the specific choices: the values for the MIN and sweep-16 controls change by at most a few hundredths when the window is 51-60 or 61-70 instead of 51-70, when the PCA keeps 5 or 20 components, or when the classifier is a nearest-centroid after standardisation. Intact decoding is well above chance in every run (accuracy 0.68-0.76 against 0.11).

## 4. A mutual-information counterpart (MI transfer)

### 4.1 Definition

The decoder output defines a communication channel: the confusion matrix between the true cell and the predicted cell gives the plug-in mutual information I(cell; predicted cell) in bits. By the data-processing inequality this is a lower bound of I(cell; trajectory). The plug-in estimate is biased upwards for 180 samples and a 9 x 9 table, so a permutation null (100 permutations of the labels) is subtracted. The MI of the intact run is computed from the cross-validated predictions, the MI of a manipulated run from the predictions of the decoder fitted on the intact run. The MI transfer is

MIT = (I_cond - null) / (I_intact - null).

The same quantity is computed with the size factor only (3 classes, maximum 1.58 bits). With the size factor, MIT is the information that the movement carries about the context (size) of the object.

### 4.2 What it adds to CTI

CTI and MIT are complementary. CTI requires the manipulated movement to be the same function of the object as in the intact agent. MIT only requires the manipulated movement to carry information about the object, in whatever code. A manipulation that deterministically relabels the mapping (for example sending every small-object movement to the large-object movement) gives CTI at or below 0 and MIT at 1, because no information is lost. The gap between MIT and CTI therefore measures how much of the lost dependence is a change of code, and the remainder (1 - MIT) how much is destroyed information.

## 5. Results

### 5.1 Offline analysis of 13 conditions (81 seeds)

Table 1 gives, for each experimental condition, the intact cross-validated decoding accuracy and mutual information, and CTI and MIT for the four manipulations (mean over seeds, 1-10 seeds per condition).

TABLE1

Over all conditions (81 seeds): CTI is 0.05 (s.e.m. 0.015) for the shuffle over all used prototypes, 0.27 (0.023) for the shuffle within context, 0.01 (0.014) for the swap and 0.08 (0.018) for the constant mean; the untrained agent (10 seeds) gives 0.00 (0.011). The intact agent is 1 by construction. Every manipulation removes at least 70% of the cell-specific movement, and the shuffle within context, which preserves the context identity of each prototype, is the only manipulation that keeps a substantial part (27%). The order of the manipulations agrees with the design of the manipulation, which is a validation of the measure.

MIT is 0.51 for the shuffle over all used prototypes, 0.61 within context, 0.53 for the swap, 0.25 for the constant mean and 0.07 for the untrained agent. The shuffle and the swap therefore retain about half of the information about the object although their CTI is close to 0: the agent still selects different prototypes for different objects, so the movement still discriminates the objects, but the movement that is produced is not the intact one. The constant-mean policy and the untrained agent do not retain this information, as expected, because the movement no longer depends on the prototype selected.

### 5.2 Time course during training (MIN sweep)

TIMECOURSE

### 5.3 Relation to the success measures

Success does not covary with CTI. In the MIN sweep the intact decoding accuracy of the seed that failed the task (seed 107, success 0.17, touch share 0.23) is 0.69, within the range of the other seeds (0.67-0.81), and across seeds the rank correlation of accuracy with the touch share is 0.26. CTI is therefore not a proxy for task success; it measures how much the movement depends on the learned policy map, which is the quantity the counterfactual experiments are designed to probe.

## 6. Use in this project

- Post-hoc reports (`src/size_effect.py analyze|report|summary`): per-condition CTI and MIT tables are the first block of every report, preceding the earlier size-share tables. New conditions are exported with `size_effect.py export --policy <kind>` and tagged `<tag>_const|_shuf|_swap|_within|_ep0`; the intact run is found from the tag name.
- Counterfactual statistics (`policy_stats.py --counterfactual`): the CTI table of the four manipulations is printed first and written to `<out>_cti.csv`; success, match, touch and hit rate are kept in a secondary block labelled as legacy.
- Training (`-o cti_measures=True`): at each evaluation epoch the 180 perturbed episodes are evaluated with the intact policy and the four manipulations, and the metrics `eval_cti_<kind>`, `eval_cti_size_<kind>`, `eval_cti_rot_<kind>`, `eval_cti_mit_<kind>`, `eval_cti_mit_size_<kind>`, `eval_cti_acc_ref`, `eval_cti_mi_ref` and `eval_cti_mi_size_ref` are logged. This costs about 2-3 minutes per evaluation.
- Figures: Fig 8 of `plot_fig567.py` shows CTI (four manipulations, size and rotation kept, intact accuracy); Fig 9 shows the MI transfer and the intact mutual information. Both replace the earlier early-posture panels.
- Sweep scoring scripts (`src/sweeps/*_score*.py`) print the CTI block after their original output; their own success columns remain for reference.

## 7. Limitations

- The decoder is fitted on 180 episodes of the same seed and cross-validated; with 20 episodes per cell, A_intact is estimated with a standard error of about 0.03, and CTI of a single seed varies by 0.05-0.10 around the condition mean. Conclusions are drawn on means over seeds.
- CTI is computed on joint trajectories (d1-d5), not on the end-effector kinematics, and on a window of 20 steps after the policy onset; contacts after the window are not considered. A kinematic version would require exporting the finger joints.
- Early in training, and for the untrained agent, the manipulations leave the run unchanged (no prototype groups yet), so CTI exceeds 1 or is unreliable; the first epochs should not be interpreted.
- MIT is a lower bound of the mutual information with a plug-in estimate and a permutation correction; with 100 permutations its resolution is about 0.02 bits. Because MIT is invariant to relabelling, it should be reported together with CTI, never instead of it.
- The manipulations are applied to the used prototypes only; unused prototypes are not modified, so the measures describe the used part of the map.
