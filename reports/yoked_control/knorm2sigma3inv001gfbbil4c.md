# Yoked-control sweep: knorm2sigma3inv001gfb with a compounding learning-rate gain at runs of bilateral-touch events (`knorm2sigma3inv001gfbbil4c`)

grasp3t, three sizes at 16.14,6.2, rotations 0/22.5/45 deg, 24 px binary fovea; internal_sigma 3, sensory and policy maps updated by EMA with eta 1, policy_prune 0, local competence normalized as tanh(2c)/tanh(2) (local_comp_norm=True, local_decay 2). As knorm2sigma3mfix (match-baseline fix) but a match event needs a rise over the onset match of at least 0.01/m, m the match at the event (match_incr_inv=0.01; no event below m=0.1), instead of 0.001; goal_uniform_fallback: when no visual candidate has predicted competence the goal is their uniform average instead of node (0,0) (affects every run from epoch 0; without it seed 109 of knorm2sigma3inv001 locked onto goal (0,0)); success and switch counts are not comparable with earlier sweeps. As knorm2sigma3inv001gfbbil4 (learning rate of the touch map, proprio map and policy multiplied at a match event followed within 20 steps by at least 2 active sensors on each inner finger face; agent and yoked alike) but the multiplier compounds: the n-th bilateral event of an unbroken run within the episode gets min(16, 4 + 3 (n - 1)), and an event without bilateral contact resets the run (bilateral_lr_step=3, bilateral_lr_cap=16). Code grasp3t 8392764. Seeds 100-104 trained on mind2, 105-109 on mind1. Analyses by the rebuilt scripts: switch small/large deviation thresholds 10/30 deg; no toward/away, node-moved or proprio-out-of-range values; no p values against MIN.

## Sweep

| item | value |
|---|---|
| report written | 2026-12-13 23:11 |
| machine | mind2 |
| python | 3.12.3 |
| code at report time | 7679df39cc40d1b96f68e00f018eb09a7a400f6c () |
| uncommitted changes in src/ and tools/ | ?? src/remap_lab.py ?? src/touch_inspect.py |
| root | /home/fmannella/tmp/kss/ln/yoked/knorm2sigma3inv001gfbbil4c |
| analysis outputs | /home/fmannella/tmp/kss/ln/yoked/knorm2sigma3inv001gfbbil4c/analysis |
| seeds | 100-109 |
| analysed epoch | 1499 |

## Condition options

- `local_comp_norm=True`
- `local_decay=2.0`
- `internal_sigma=3.0`
- `policy_prune=0.0`
- `map_update="ema"`
- `map_ema_eta=1.0`
- `policy_update="ema"`
- `policy_ema_eta=1.0`
- `obj_set="grasp3t"`
- `obj_pos_kind={"still":[16.14,6.2],"movable":[16.14,6.2],"controllable":[16.14,6.2]}`
- `obj_stretch_conditions=[1]`
- `obj_rotation_conditions=[0.0,0.392699,0.785398]`
- `policy_base_arm=[0.8,-1.3,-1.3]`
- `policy_base=1.3`
- `visual_pixels=24`
- `visual_binary=True`
- `visual_size=576`
- `fovea_range=8.0`
- `match_incr_inv=0.01`
- `goal_uniform_fallback=True`
- `bilateral_lr_gain=4.0`
- `bilateral_lr_step=3.0`
- `bilateral_lr_cap=16.0`

## Launch commands

```
python launch_fig567.py --root /home/fmannella/tmp/kss/ln/yoked/knorm2sigma3inv001gfbbil4c --seeds <100-104 on mind2, 105-109 on mind1> --epochs 1500 --pretrain-epoch 1499 --stages parasite --max-parallel 5 -o local_comp_norm=True -o local_decay=2.0 -o internal_sigma=3.0 -o policy_prune=0.0 -o map_update="ema" -o map_ema_eta=1.0 -o policy_update="ema" -o policy_ema_eta=1.0 -o obj_set="grasp3t" -o obj_pos_kind={"still":[16.14,6.2],"movable":[16.14,6.2],"controllable":[16.14,6.2]} -o obj_stretch_conditions=[1] -o obj_rotation_conditions=[0.0,0.392699,0.785398] -o policy_base_arm=[0.8,-1.3,-1.3] -o policy_base=1.3 -o visual_pixels=24 -o visual_binary=True -o visual_size=576 -o fovea_range=8.0 -o match_incr_inv=0.01 -o goal_uniform_fallback=True -o bilateral_lr_gain=4.0 -o bilateral_lr_step=3.0 -o bilateral_lr_cap=16.0
python launch_fig567.py --root /home/fmannella/tmp/kss/ln/yoked/knorm2sigma3inv001gfbbil4c --seeds <100-104 on mind2, 105-109 on mind1> --epochs 1500 --pretrain-epoch 1499 --stages former --max-parallel 5 -o local_comp_norm=True -o local_decay=2.0 -o internal_sigma=3.0 -o policy_prune=0.0 -o map_update="ema" -o map_ema_eta=1.0 -o policy_update="ema" -o policy_ema_eta=1.0 -o obj_set="grasp3t" -o obj_pos_kind={"still":[16.14,6.2],"movable":[16.14,6.2],"controllable":[16.14,6.2]} -o obj_stretch_conditions=[1] -o obj_rotation_conditions=[0.0,0.392699,0.785398] -o policy_base_arm=[0.8,-1.3,-1.3] -o policy_base=1.3 -o visual_pixels=24 -o visual_binary=True -o visual_size=576 -o fovea_range=8.0 -o match_incr_inv=0.01 -o goal_uniform_fallback=True -o bilateral_lr_gain=4.0 -o bilateral_lr_step=3.0 -o bilateral_lr_cap=16.0
```

## Runs

| run | stage | status | last checkpoint |
|---|---|---|---|
| parasite_100 | active + yoked | done | 1499 |
| parasite_101 | active + yoked | done | 1499 |
| parasite_102 | active + yoked | done | 1499 |
| parasite_103 | active + yoked | done | 1499 |
| parasite_104 | active + yoked | done | 1499 |
| parasite_105 | active + yoked | done | 1499 |
| parasite_106 | active + yoked | done | 1499 |
| parasite_107 | active + yoked | done | 1499 |
| parasite_108 | active + yoked | done | 1499 |
| parasite_109 | active + yoked | done | 1499 |
| former_100 | former-yoked | done | 1499 |
| former_101 | former-yoked | done | 1499 |
| former_102 | former-yoked | done | 1499 |
| former_103 | former-yoked | done | 1499 |
| former_104 | former-yoked | done | 1499 |
| former_105 | former-yoked | done | 1499 |
| former_106 | former-yoked | done | 1499 |
| former_107 | former-yoked | done | 1499 |
| former_108 | former-yoked | done | 1499 |
| former_109 | former-yoked | done | 1499 |

## Parameters: active + yoked (10 runs)

| parameter | value |
|---|---|
| a_eradial_prop | `0.1` |
| a_lr | `1.0` |
| action_steps | `5` |
| arm_hidden | `100` |
| arm_input | `2` |
| arm_output | `3` |
| base_internal_sigma | `0.1` |
| base_lr | `0.005` |
| base_match_sigma | `1.5` |
| base_policy_noise | `0.01` |
| batch_size | `18` |
| bilateral_lr_cap | `16.0` |
| bilateral_lr_gain | `4.0` |
| bilateral_lr_step | `3.0` |
| bilateral_window | `20` |
| context_block_epochs | `0` |
| credit_hold_steps | `0` |
| cti_measures | `False` |
| cum_match_stop_th | `1.0` |
| decay | `5.0` |
| demo_episodes_max_single_goal | `5` |
| demo_episodes_max_trials | `100` |
| drop_first_n_steps | `25` |
| early_measures | `False` |
| early_steps | `[10, 20]` |
| env_reset_freq | `2` |
| epochs | `1500` |
| epochs_to_test | `50` |
| esn_alpha | `0.2` |
| esn_epsilon | `1e-30` |
| esn_tau | `5.0` |
| evaluation_episodes | `360` |
| fovea_range | `8.0` |
| gentle_bonus | `0.0` |
| gentle_hold | `3` |
| gentle_limit | `1.5` |
| gentle_relative | `False` |
| goal_uniform_fallback | `True` |
| grip_basis_name | `None` |
| grip_block_sides | `None` |
| grip_encoding | `'rbf_block'` |
| grip_hidden | `75` |
| grip_input | `47` |
| grip_input_norm | `'block_rms'` |
| grip_map_name | `'data/StoredGripActuatorMap_v3'` |
| grip_norm_name | `'data/StoredGripActuatorNorm_v3'` |
| grip_out_fn | `'tanh'` |
| grip_output | `5` |
| grip_policy_dim | `None` |
| grip_posture_split | `False` |
| grip_touch_gain | `3.0` |
| internal_sigma | `3.0` |
| internal_size | `100` |
| load_weights | `False` |
| local_comp_norm | `True` |
| local_decay | `2.0` |
| lr_log_a | `0.0` |
| lr_log_b | `0.0` |
| lr_peak_c | `0.0` |
| lr_peak_start | `0.56` |
| lr_peak_tail | `0.2` |
| map_ema_eta | `1.0` |
| map_update | `'ema'` |
| map_winner | `'anchored'` |
| match_abs_bonus | `0.0` |
| match_abs_frac | `0.75` |
| match_incr_inv | `0.01` |
| match_incr_inv_comp | `False` |
| match_incr_th | `0.001` |
| match_mode | `'arithmetic'` |
| match_sigma | `1.5` |
| max_lr | `1.0` |
| max_policy_noise | `20.0` |
| maximum_goal_activation | `575.0` |
| modalities_weights | `(0.0, 1.0, 1.0, 0.0)` |
| motor_noise | `0.0` |
| num_objects | `4` |
| obj_damping | `None` |
| obj_fix_prob | `2.0` |
| obj_friction | `None` |
| obj_pos_kind | `{'still': [16.14, 6.2], 'movable': [16.14, 6.2], 'controllable': [16.14, 6.2]}` |
| obj_rot_noise_deg | `0.0` |
| obj_rotation_conditions | `[0.0, 0.392699, 0.785398]` |
| obj_set | `'grasp3t'` |
| obj_stretch_conditions | `[1]` |
| obj_stretch_noise | `0.0` |
| obj_x | `2` |
| obj_y | `0.5` |
| p_eradial_prop | `0.1` |
| p_lr | `1.0` |
| param_types | `{'task_space': <class 'dict'>, 'stime': <class 'int'>, 'drop_first_n_steps': <class 'int'>, 'policy_selection_steps': <class 'int'>, 'env_reset_freq': <class 'int'>, 'esn_tau': <class 'float'>, 'esn_alpha': <class 'float'>, 'esn_epsilon': <class 'float'>, 'arm_input': <class 'int'>, 'arm_hidden': <class 'int'>, 'arm_output': <class 'int'>, 'grip_input': <class 'int'>, 'grip_hidden': <class 'int'>, 'grip_output': <class 'int'>, 'grip_map_name': <class 'str'>, 'grip_encoding': <class 'str'>, 'grip_input_norm': <class 'str'>, 'grip_out_fn': <class 'str'>, 'grip_norm_name': <class 'str'>, 'grip_touch_gain': <class 'float'>, 'grip_posture_split': <class 'bool'>, 'grip_block_sides': <class 'NoneType'>, 'grip_basis_name': <class 'NoneType'>, 'grip_policy_dim': <class 'NoneType'>, 'policy_winner': <class 'str'>, 'map_winner': <class 'str'>, 'map_update': <class 'str'>, 'map_ema_eta': <class 'float'>, 'policy_update': <class 'str'>, 'policy_ema_eta': <class 'float'>, 'internal_size': <class 'int'>, 'visual_size': <class 'int'>, 'visual_pixels': <class 'int'>, 'visual_binary': <class 'bool'>, 'somatosensory_size': <class 'int'>, 'proprioception_size': <class 'int'>, 'policy_size': <class 'int'>, 'num_objects': <class 'int'>, 'v_eradial_prop': <class 'float'>, 'ss_eradial_prop': <class 'float'>, 'p_eradial_prop': <class 'float'>, 'a_eradial_prop': <class 'float'>, 'policy_params_amplitude': <class 'float'>, 'decay': <class 'float'>, 'local_decay': <class 'float'>, 'local_comp_norm': <class 'bool'>, 'base_match_sigma': <class 'float'>, 'match_sigma': <class 'float'>, 'base_internal_sigma': <class 'float'>, 'internal_sigma': <class 'float'>, 'base_lr': <class 'float'>, 'max_lr': <class 'float'>, 'stm_lr': <class 'float'>, 'v_lr': <class 'float'>, 'ss_lr': <class 'float'>, 'p_lr': <class 'float'>, 'a_lr': <class 'float'>, 'policy_base_arm': <class 'list'>, 'policy_base': <class 'float'>, 'base_policy_noise': <class 'float'>, 'max_policy_noise': <class 'float'>, 'policy_weights_sigma': <class 'float'>, 'motor_noise': <class 'float'>, 'representation_sigma': <class 'float'>, 'modalities_weights': <class 'tuple'>, 'match_mode': <class 'str'>, 'touch_gate': <class 'bool'>, 'touch_normalize': <class 'bool'>, 'touch_grade': <class 'bool'>, 'touch_grade_any': <class 'float'>, 'touch_grade_ref': <class 'float'>, 'touch_grade_events': <class 'bool'>, 'touch_grade_double': <class 'float'>, 'match_abs_bonus': <class 'float'>, 'match_abs_frac': <class 'float'>, 'touch_bilateral_scale': <class 'float'>, 'touch_bilateral_gain': <class 'float'>, 'touch_overload': <class 'float'>, 'touch_overload_alpha': <class 'float'>, 'credit_hold_steps': <class 'int'>, 'gentle_bonus': <class 'float'>, 'bilateral_lr_gain': <class 'float'>, 'bilateral_window': <class 'int'>, 'bilateral_lr_step': <class 'float'>, 'bilateral_lr_cap': <class 'float'>, 'gentle_limit': <class 'float'>, 'gentle_hold': <class 'int'>, 'gentle_relative': <class 'bool'>, 'policy_prune': <class 'float'>, 'policy_primitives_file': <class 'str'>, 'policy_primitives_sigma': <class 'float'>, 'policy_primitives_frac': <class 'float'>, 'early_measures': <class 'bool'>, 'cti_measures': <class 'bool'>, 'early_steps': <class 'list'>, 'touch_incr_th': <class 'float'>, 'policy_update_min_match': <class 'float'>, 'policy_update_min_mod_match': <class 'float'>, 'policy_noise_subspace_k': <class 'int'>, 'policy_noise_floor': <class 'float'>, 'policy_output_space': <class 'bool'>, 'policy_noise_reach_k': <class 'int'>, 'policy_update_baseline': <class 'float'>, 'saliency': <class 'bool'>, 'sal_lambda': <class 'float'>, 'sal_gamma': <class 'float'>, 'sal_kappa': <class 'float'>, 'sal_temp': <class 'float'>, 'match_incr_th': <class 'float'>, 'match_incr_inv': <class 'float'>, 'match_incr_inv_comp': <class 'bool'>, 'goal_uniform_fallback': <class 'bool'>, 'cum_match_stop_th': <class 'float'>, 'predict_lr': <class 'float'>, 'epochs': <class 'int'>, 'batch_size': <class 'int'>, 'context_block_epochs': <class 'int'>, 'lr_peak_c': <class 'float'>, 'lr_peak_start': <class 'float'>, 'lr_peak_tail': <class 'float'>, 'lr_log_a': <class 'float'>, 'lr_log_b': <class 'float'>, 'obj_rot_noise_deg': <class 'float'>, 'obj_stretch_noise': <class 'float'>, 'policy_readout_sigma': <class 'float'>, 'tests': <class 'int'>, 'epochs_to_test': <class 'int'>, 'load_weights': <class 'bool'>, 'shuffle_weights': <class 'bool'>, 'action_steps': <class 'int'>, 'obj_fix_prob': <class 'float'>, 'obj_stretch_conditions': <class 'list'>, 'obj_rotation_conditions': <class 'list'>, 'obj_x': <class 'int'>, 'obj_y': <class 'float'>, 'obj_damping': <class 'NoneType'>, 'obj_friction': <class 'NoneType'>, 'obj_set': <class 'str'>, 'obj_pos_kind': <class 'NoneType'>, 'fovea_range': <class 'float'>, 'maximum_goal_activation': <class 'float'>, 'evaluation_episodes': <class 'int'>, 'demo_episodes_max_single_goal': <class 'int'>, 'demo_episodes_max_trials': <class 'int'>}` |
| policy_base | `1.3` |
| policy_base_arm | `[0.8, -1.3, -1.3]` |
| policy_ema_eta | `1.0` |
| policy_noise_floor | `0.1` |
| policy_noise_reach_k | `0` |
| policy_noise_subspace_k | `0` |
| policy_output_space | `False` |
| policy_params_amplitude | `0.07` |
| policy_primitives_file | `''` |
| policy_primitives_frac | `0.5` |
| policy_primitives_sigma | `0.3` |
| policy_prune | `0.0` |
| policy_readout_sigma | `0.0` |
| policy_selection_steps | `25` |
| policy_size | `375` |
| policy_update | `'ema'` |
| policy_update_baseline | `0.0` |
| policy_update_min_match | `0.0` |
| policy_update_min_mod_match | `0.0` |
| policy_weights_sigma | `2.0` |
| policy_winner | `'anchored'` |
| predict_lr | `0.05` |
| proprioception_size | `5` |
| representation_sigma | `2.0` |
| sal_gamma | `0.2` |
| sal_kappa | `0.5` |
| sal_lambda | `0.4` |
| sal_temp | `0.05` |
| saliency | `False` |
| shuffle_weights | `False` |
| somatosensory_size | `40` |
| ss_eradial_prop | `0.1` |
| ss_lr | `1.0` |
| stime | `200` |
| stm_lr | `0.1` |
| task_space | `{'xlim': [-10, 50], 'ylim': [-10, 50]}` |
| tests | `18` |
| touch_bilateral_gain | `0.0` |
| touch_bilateral_scale | `0.0` |
| touch_gate | `True` |
| touch_grade | `False` |
| touch_grade_any | `0.25` |
| touch_grade_double | `0.0` |
| touch_grade_events | `True` |
| touch_grade_ref | `2.0` |
| touch_incr_th | `0.0` |
| touch_normalize | `False` |
| touch_overload | `0.0` |
| touch_overload_alpha | `1.0` |
| use_wandb | `True` |
| v_eradial_prop | `0.1` |
| v_lr | `1.0` |
| visual_binary | `True` |
| visual_pixels | `24` |
| visual_size | `576` |

## Parameters: former-yoked (10 runs)

| parameter | value |
|---|---|
| a_eradial_prop | `0.1` |
| a_lr | `1.0` |
| action_steps | `5` |
| arm_hidden | `100` |
| arm_input | `2` |
| arm_output | `3` |
| base_internal_sigma | `0.1` |
| base_lr | `0.005` |
| base_match_sigma | `1.5` |
| base_policy_noise | `0.01` |
| batch_size | `18` |
| bilateral_lr_cap | `16.0` |
| bilateral_lr_gain | `4.0` |
| bilateral_lr_step | `3.0` |
| bilateral_window | `20` |
| context_block_epochs | `0` |
| credit_hold_steps | `0` |
| cti_measures | `False` |
| cum_match_stop_th | `1.0` |
| decay | `5.0` |
| demo_episodes_max_single_goal | `5` |
| demo_episodes_max_trials | `100` |
| drop_first_n_steps | `25` |
| early_measures | `False` |
| early_steps | `[10, 20]` |
| env_reset_freq | `2` |
| epochs | `1500` |
| epochs_to_test | `50` |
| esn_alpha | `0.2` |
| esn_epsilon | `1e-30` |
| esn_tau | `5.0` |
| evaluation_episodes | `360` |
| fovea_range | `8.0` |
| gentle_bonus | `0.0` |
| gentle_hold | `3` |
| gentle_limit | `1.5` |
| gentle_relative | `False` |
| goal_uniform_fallback | `True` |
| grip_basis_name | `None` |
| grip_block_sides | `None` |
| grip_encoding | `'rbf_block'` |
| grip_hidden | `75` |
| grip_input | `47` |
| grip_input_norm | `'block_rms'` |
| grip_map_name | `'data/StoredGripActuatorMap_v3'` |
| grip_norm_name | `'data/StoredGripActuatorNorm_v3'` |
| grip_out_fn | `'tanh'` |
| grip_output | `5` |
| grip_policy_dim | `None` |
| grip_posture_split | `False` |
| grip_touch_gain | `3.0` |
| internal_sigma | `3.0` |
| internal_size | `100` |
| load_weights | `False` |
| local_comp_norm | `True` |
| local_decay | `2.0` |
| lr_log_a | `0.0` |
| lr_log_b | `0.0` |
| lr_peak_c | `0.0` |
| lr_peak_start | `0.56` |
| lr_peak_tail | `0.2` |
| map_ema_eta | `1.0` |
| map_update | `'ema'` |
| map_winner | `'anchored'` |
| match_abs_bonus | `0.0` |
| match_abs_frac | `0.75` |
| match_incr_inv | `0.01` |
| match_incr_inv_comp | `False` |
| match_incr_th | `0.001` |
| match_mode | `'arithmetic'` |
| match_sigma | `1.5` |
| max_lr | `1.0` |
| max_policy_noise | `20.0` |
| maximum_goal_activation | `575.0` |
| modalities_weights | `(0.0, 1.0, 1.0, 0.0)` |
| motor_noise | `0.0` |
| num_objects | `4` |
| obj_damping | `None` |
| obj_fix_prob | `2.0` |
| obj_friction | `None` |
| obj_pos_kind | `{'still': [16.14, 6.2], 'movable': [16.14, 6.2], 'controllable': [16.14, 6.2]}` |
| obj_rot_noise_deg | `0.0` |
| obj_rotation_conditions | `[0.0, 0.392699, 0.785398]` |
| obj_set | `'grasp3t'` |
| obj_stretch_conditions | `[1]` |
| obj_stretch_noise | `0.0` |
| obj_x | `2` |
| obj_y | `0.5` |
| p_eradial_prop | `0.1` |
| p_lr | `1.0` |
| param_types | `{'task_space': <class 'dict'>, 'stime': <class 'int'>, 'drop_first_n_steps': <class 'int'>, 'policy_selection_steps': <class 'int'>, 'env_reset_freq': <class 'int'>, 'esn_tau': <class 'float'>, 'esn_alpha': <class 'float'>, 'esn_epsilon': <class 'float'>, 'arm_input': <class 'int'>, 'arm_hidden': <class 'int'>, 'arm_output': <class 'int'>, 'grip_input': <class 'int'>, 'grip_hidden': <class 'int'>, 'grip_output': <class 'int'>, 'grip_map_name': <class 'str'>, 'grip_encoding': <class 'str'>, 'grip_input_norm': <class 'str'>, 'grip_out_fn': <class 'str'>, 'grip_norm_name': <class 'str'>, 'grip_touch_gain': <class 'float'>, 'grip_posture_split': <class 'bool'>, 'grip_block_sides': <class 'NoneType'>, 'grip_basis_name': <class 'NoneType'>, 'grip_policy_dim': <class 'NoneType'>, 'policy_winner': <class 'str'>, 'map_winner': <class 'str'>, 'map_update': <class 'str'>, 'map_ema_eta': <class 'float'>, 'policy_update': <class 'str'>, 'policy_ema_eta': <class 'float'>, 'internal_size': <class 'int'>, 'visual_size': <class 'int'>, 'visual_pixels': <class 'int'>, 'visual_binary': <class 'bool'>, 'somatosensory_size': <class 'int'>, 'proprioception_size': <class 'int'>, 'policy_size': <class 'int'>, 'num_objects': <class 'int'>, 'v_eradial_prop': <class 'float'>, 'ss_eradial_prop': <class 'float'>, 'p_eradial_prop': <class 'float'>, 'a_eradial_prop': <class 'float'>, 'policy_params_amplitude': <class 'float'>, 'decay': <class 'float'>, 'local_decay': <class 'float'>, 'local_comp_norm': <class 'bool'>, 'base_match_sigma': <class 'float'>, 'match_sigma': <class 'float'>, 'base_internal_sigma': <class 'float'>, 'internal_sigma': <class 'float'>, 'base_lr': <class 'float'>, 'max_lr': <class 'float'>, 'stm_lr': <class 'float'>, 'v_lr': <class 'float'>, 'ss_lr': <class 'float'>, 'p_lr': <class 'float'>, 'a_lr': <class 'float'>, 'policy_base_arm': <class 'list'>, 'policy_base': <class 'float'>, 'base_policy_noise': <class 'float'>, 'max_policy_noise': <class 'float'>, 'policy_weights_sigma': <class 'float'>, 'motor_noise': <class 'float'>, 'representation_sigma': <class 'float'>, 'modalities_weights': <class 'tuple'>, 'match_mode': <class 'str'>, 'touch_gate': <class 'bool'>, 'touch_normalize': <class 'bool'>, 'touch_grade': <class 'bool'>, 'touch_grade_any': <class 'float'>, 'touch_grade_ref': <class 'float'>, 'touch_grade_events': <class 'bool'>, 'touch_grade_double': <class 'float'>, 'match_abs_bonus': <class 'float'>, 'match_abs_frac': <class 'float'>, 'touch_bilateral_scale': <class 'float'>, 'touch_bilateral_gain': <class 'float'>, 'touch_overload': <class 'float'>, 'touch_overload_alpha': <class 'float'>, 'credit_hold_steps': <class 'int'>, 'gentle_bonus': <class 'float'>, 'bilateral_lr_gain': <class 'float'>, 'bilateral_window': <class 'int'>, 'bilateral_lr_step': <class 'float'>, 'bilateral_lr_cap': <class 'float'>, 'gentle_limit': <class 'float'>, 'gentle_hold': <class 'int'>, 'gentle_relative': <class 'bool'>, 'policy_prune': <class 'float'>, 'policy_primitives_file': <class 'str'>, 'policy_primitives_sigma': <class 'float'>, 'policy_primitives_frac': <class 'float'>, 'early_measures': <class 'bool'>, 'cti_measures': <class 'bool'>, 'early_steps': <class 'list'>, 'touch_incr_th': <class 'float'>, 'policy_update_min_match': <class 'float'>, 'policy_update_min_mod_match': <class 'float'>, 'policy_noise_subspace_k': <class 'int'>, 'policy_noise_floor': <class 'float'>, 'policy_output_space': <class 'bool'>, 'policy_noise_reach_k': <class 'int'>, 'policy_update_baseline': <class 'float'>, 'saliency': <class 'bool'>, 'sal_lambda': <class 'float'>, 'sal_gamma': <class 'float'>, 'sal_kappa': <class 'float'>, 'sal_temp': <class 'float'>, 'match_incr_th': <class 'float'>, 'match_incr_inv': <class 'float'>, 'match_incr_inv_comp': <class 'bool'>, 'goal_uniform_fallback': <class 'bool'>, 'cum_match_stop_th': <class 'float'>, 'predict_lr': <class 'float'>, 'epochs': <class 'int'>, 'batch_size': <class 'int'>, 'context_block_epochs': <class 'int'>, 'lr_peak_c': <class 'float'>, 'lr_peak_start': <class 'float'>, 'lr_peak_tail': <class 'float'>, 'lr_log_a': <class 'float'>, 'lr_log_b': <class 'float'>, 'obj_rot_noise_deg': <class 'float'>, 'obj_stretch_noise': <class 'float'>, 'policy_readout_sigma': <class 'float'>, 'tests': <class 'int'>, 'epochs_to_test': <class 'int'>, 'load_weights': <class 'bool'>, 'shuffle_weights': <class 'bool'>, 'action_steps': <class 'int'>, 'obj_fix_prob': <class 'float'>, 'obj_stretch_conditions': <class 'list'>, 'obj_rotation_conditions': <class 'list'>, 'obj_x': <class 'int'>, 'obj_y': <class 'float'>, 'obj_damping': <class 'NoneType'>, 'obj_friction': <class 'NoneType'>, 'obj_set': <class 'str'>, 'obj_pos_kind': <class 'NoneType'>, 'fovea_range': <class 'float'>, 'maximum_goal_activation': <class 'float'>, 'evaluation_episodes': <class 'int'>, 'demo_episodes_max_single_goal': <class 'int'>, 'demo_episodes_max_trials': <class 'int'>}` |
| policy_base | `1.3` |
| policy_base_arm | `[0.8, -1.3, -1.3]` |
| policy_ema_eta | `1.0` |
| policy_noise_floor | `0.1` |
| policy_noise_reach_k | `0` |
| policy_noise_subspace_k | `0` |
| policy_output_space | `False` |
| policy_params_amplitude | `0.07` |
| policy_primitives_file | `''` |
| policy_primitives_frac | `0.5` |
| policy_primitives_sigma | `0.3` |
| policy_prune | `0.0` |
| policy_readout_sigma | `0.0` |
| policy_selection_steps | `25` |
| policy_size | `375` |
| policy_update | `'ema'` |
| policy_update_baseline | `0.0` |
| policy_update_min_match | `0.0` |
| policy_update_min_mod_match | `0.0` |
| policy_weights_sigma | `2.0` |
| policy_winner | `'anchored'` |
| predict_lr | `0.05` |
| proprioception_size | `5` |
| representation_sigma | `2.0` |
| sal_gamma | `0.2` |
| sal_kappa | `0.5` |
| sal_lambda | `0.4` |
| sal_temp | `0.05` |
| saliency | `False` |
| shuffle_weights | `False` |
| somatosensory_size | `40` |
| ss_eradial_prop | `0.1` |
| ss_lr | `1.0` |
| stime | `200` |
| stm_lr | `0.1` |
| task_space | `{'xlim': [-10, 50], 'ylim': [-10, 50]}` |
| tests | `18` |
| touch_bilateral_gain | `0.0` |
| touch_bilateral_scale | `0.0` |
| touch_gate | `True` |
| touch_grade | `False` |
| touch_grade_any | `0.25` |
| touch_grade_double | `0.0` |
| touch_grade_events | `True` |
| touch_grade_ref | `2.0` |
| touch_incr_th | `0.0` |
| touch_normalize | `False` |
| touch_overload | `0.0` |
| touch_overload_alpha | `1.0` |
| use_wandb | `True` |
| v_eradial_prop | `0.1` |
| v_lr | `1.0` |
| visual_binary | `True` |
| visual_pixels | `24` |
| visual_size | `576` |

## Notes

- seeds 100-104 trained on mind2, 105-109 on mind1; mind1 runs (with their gain values) copied to mind2 and its runs.db merged with merge_roots.py before Figs 5-7 and 9
- code: grasp3t 8392764 (bilateral_lr_step, bilateral_lr_cap); otherwise as knorm2sigma3inv001gfbbil4
- active-stage match gain computed during the former stage, then gain and early values with 12 workers and --skip-done
