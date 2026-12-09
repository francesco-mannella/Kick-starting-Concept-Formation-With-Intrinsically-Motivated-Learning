# Yoked-control sweep: Full sweep, fixed stepping, EMA maps eta 1 (`fix_ema1_sweep`)

MIN configuration with fixed stepping and the sensory maps updated by EMA with eta 1.0; full Figs 5-7 pipeline, agent and former stages, new seeds 200-209.

## Sweep

| item | value |
|---|---|
| report written | 2026-12-09 09:32 |
| machine | istc-alienwareaurorar6 |
| python | 3.12.3 |
| code at report time | 96f74a2fccd59ba1d65302853b3eea4fdb433b09 (grasp3t) |
| uncommitted changes in src/ and tools/ | none |
| root | /home/fmannella/tmp/kss/report_mirror/combined/fix_ema1_sweep |
| analysis outputs | /home/fmannella/tmp/kss/report_mirror/combined/fix_ema1_sweep/analysis |
| seeds | 200-209 |
| analysed epoch | 1499 |

## Condition options

- `internal_sigma=1.0`
- `map_update='ema'`
- `map_ema_eta=1.0`
- `grip_map_name='data/StoredGripActuatorMap_v3'`
- `grip_norm_name='data/StoredGripActuatorNorm_v3'`
- `grip_input_norm='block_rms'`
- `grip_encoding='rbf_block'`
- `grip_out_fn='tanh'`
- `grip_touch_gain=3.0`
- `policy_winner='anchored'`
- `policy_update='ema'`
- `map_winner='anchored'`
- `touch_gate=True`
- `policy_params_amplitude=0.07`
- `obj_set='grasp3t'`
- `policy_base_arm=[0.8,-1.3,-1.3]`
- `policy_base=1.3`
- `obj_pos_kind={'still':[16.14,6.2],'movable':[16.14,6.2],'controllable':[16.14,6.2]}`
- `obj_stretch_conditions=[1]`
- `obj_rotation_conditions=[0.0,0.392699,0.785398]`
- `policy_prune=0.0`
- `touch_bilateral_scale=0.0`
- `visual_pixels=24`
- `visual_binary=True`
- `visual_size=576`
- `fovea_range=8.0`
- `motor_noise=0.0`
- `early_measures=True`
- `tests=36`

## Launch commands

```
python launch_fig567.py --root ~/tmp/kss/ln/fig567_grasp3t_fix_ema1 --seeds <SEEDS> --max-parallel 8 --epochs 1500 --pretrain-epoch 1499 --epochs-to-test 50 -o "internal_sigma=1.0" -o "map_update='ema'" -o "map_ema_eta=1.0" -o "grip_map_name='data/StoredGripActuatorMap_v3'" -o "grip_norm_name='data/StoredGripActuatorNorm_v3'" -o "grip_input_norm='block_rms'" -o "grip_encoding='rbf_block'" -o "grip_out_fn='tanh'" -o "grip_touch_gain=3.0" -o "policy_winner='anchored'" -o "policy_update='ema'" -o "map_winner='anchored'" -o "touch_gate=True" -o "policy_params_amplitude=0.07" -o "obj_set='grasp3t'" -o "policy_base_arm=[0.8,-1.3,-1.3]" -o "policy_base=1.3" -o "obj_pos_kind={'still':[16.14,6.2],'movable':[16.14,6.2],'controllable':[16.14,6.2]}" -o "obj_stretch_conditions=[1]" -o "obj_rotation_conditions=[0.0,0.392699,0.785398]" -o "policy_prune=0.0" -o "touch_bilateral_scale=0.0" -o "visual_pixels=24" -o "visual_binary=True" -o "visual_size=576" -o "fovea_range=8.0" -o "motor_noise=0.0" -o "early_measures=True" -o "tests=36"
```

## Runs

| run | stage | status | last checkpoint |
|---|---|---|---|
| parasite_200 | active + yoked | done | 1499 |
| parasite_201 | active + yoked | done | 1499 |
| parasite_202 | active + yoked | done | 1499 |
| parasite_203 | active + yoked | done | 1499 |
| parasite_204 | active + yoked | done | 1499 |
| parasite_205 | active + yoked | done | 1499 |
| parasite_206 | active + yoked | done | 1499 |
| parasite_207 | active + yoked | done | 1499 |
| parasite_208 | active + yoked | done | 1499 |
| parasite_209 | active + yoked | done | 1499 |
| former_200 | former-yoked | done | 1499 |
| former_201 | former-yoked | done | 1499 |
| former_202 | former-yoked | done | 1499 |
| former_203 | former-yoked | done | 1499 |
| former_204 | former-yoked | done | 1499 |
| former_205 | former-yoked | done | 1499 |
| former_206 | former-yoked | done | 1499 |
| former_207 | former-yoked | done | 1499 |
| former_208 | former-yoked | done | 1499 |
| former_209 | former-yoked | done | 1499 |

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
| context_block_epochs | `0` |
| credit_hold_steps | `0` |
| cti_measures | `False` |
| cum_match_stop_th | `1.0` |
| decay | `5.0` |
| demo_episodes_max_single_goal | `5` |
| demo_episodes_max_trials | `100` |
| drop_first_n_steps | `25` |
| early_measures | `True` |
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
| internal_sigma | `1.0` |
| internal_size | `100` |
| load_weights | `False` |
| local_decay | `5.0` |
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
| param_types | `{'task_space': <class 'dict'>, 'stime': <class 'int'>, 'drop_first_n_steps': <class 'int'>, 'policy_selection_steps': <class 'int'>, 'env_reset_freq': <class 'int'>, 'esn_tau': <class 'float'>, 'esn_alpha': <class 'float'>, 'esn_epsilon': <class 'float'>, 'arm_input': <class 'int'>, 'arm_hidden': <class 'int'>, 'arm_output': <class 'int'>, 'grip_input': <class 'int'>, 'grip_hidden': <class 'int'>, 'grip_output': <class 'int'>, 'grip_map_name': <class 'str'>, 'grip_encoding': <class 'str'>, 'grip_input_norm': <class 'str'>, 'grip_out_fn': <class 'str'>, 'grip_norm_name': <class 'str'>, 'grip_touch_gain': <class 'float'>, 'grip_posture_split': <class 'bool'>, 'grip_block_sides': <class 'NoneType'>, 'grip_basis_name': <class 'NoneType'>, 'grip_policy_dim': <class 'NoneType'>, 'policy_winner': <class 'str'>, 'map_winner': <class 'str'>, 'map_update': <class 'str'>, 'map_ema_eta': <class 'float'>, 'policy_update': <class 'str'>, 'policy_ema_eta': <class 'float'>, 'internal_size': <class 'int'>, 'visual_size': <class 'int'>, 'visual_pixels': <class 'int'>, 'visual_binary': <class 'bool'>, 'somatosensory_size': <class 'int'>, 'proprioception_size': <class 'int'>, 'policy_size': <class 'int'>, 'num_objects': <class 'int'>, 'v_eradial_prop': <class 'float'>, 'ss_eradial_prop': <class 'float'>, 'p_eradial_prop': <class 'float'>, 'a_eradial_prop': <class 'float'>, 'policy_params_amplitude': <class 'float'>, 'decay': <class 'float'>, 'local_decay': <class 'float'>, 'base_match_sigma': <class 'float'>, 'match_sigma': <class 'float'>, 'base_internal_sigma': <class 'float'>, 'internal_sigma': <class 'float'>, 'base_lr': <class 'float'>, 'max_lr': <class 'float'>, 'stm_lr': <class 'float'>, 'v_lr': <class 'float'>, 'ss_lr': <class 'float'>, 'p_lr': <class 'float'>, 'a_lr': <class 'float'>, 'policy_base_arm': <class 'list'>, 'policy_base': <class 'float'>, 'base_policy_noise': <class 'float'>, 'max_policy_noise': <class 'float'>, 'policy_weights_sigma': <class 'float'>, 'motor_noise': <class 'float'>, 'representation_sigma': <class 'float'>, 'modalities_weights': <class 'tuple'>, 'match_mode': <class 'str'>, 'touch_gate': <class 'bool'>, 'touch_normalize': <class 'bool'>, 'touch_grade': <class 'bool'>, 'touch_grade_any': <class 'float'>, 'touch_grade_ref': <class 'float'>, 'touch_grade_events': <class 'bool'>, 'touch_grade_double': <class 'float'>, 'match_abs_bonus': <class 'float'>, 'match_abs_frac': <class 'float'>, 'touch_bilateral_scale': <class 'float'>, 'touch_bilateral_gain': <class 'float'>, 'touch_overload': <class 'float'>, 'touch_overload_alpha': <class 'float'>, 'credit_hold_steps': <class 'int'>, 'gentle_bonus': <class 'float'>, 'gentle_limit': <class 'float'>, 'gentle_hold': <class 'int'>, 'gentle_relative': <class 'bool'>, 'policy_prune': <class 'float'>, 'policy_primitives_file': <class 'str'>, 'policy_primitives_sigma': <class 'float'>, 'policy_primitives_frac': <class 'float'>, 'early_measures': <class 'bool'>, 'cti_measures': <class 'bool'>, 'early_steps': <class 'list'>, 'touch_incr_th': <class 'float'>, 'policy_update_min_match': <class 'float'>, 'policy_update_min_mod_match': <class 'float'>, 'policy_noise_subspace_k': <class 'int'>, 'policy_noise_floor': <class 'float'>, 'policy_output_space': <class 'bool'>, 'policy_noise_reach_k': <class 'int'>, 'policy_update_baseline': <class 'float'>, 'saliency': <class 'bool'>, 'sal_lambda': <class 'float'>, 'sal_gamma': <class 'float'>, 'sal_kappa': <class 'float'>, 'sal_temp': <class 'float'>, 'match_incr_th': <class 'float'>, 'cum_match_stop_th': <class 'float'>, 'predict_lr': <class 'float'>, 'epochs': <class 'int'>, 'batch_size': <class 'int'>, 'context_block_epochs': <class 'int'>, 'lr_peak_c': <class 'float'>, 'lr_peak_start': <class 'float'>, 'lr_peak_tail': <class 'float'>, 'lr_log_a': <class 'float'>, 'lr_log_b': <class 'float'>, 'obj_rot_noise_deg': <class 'float'>, 'obj_stretch_noise': <class 'float'>, 'policy_readout_sigma': <class 'float'>, 'tests': <class 'int'>, 'epochs_to_test': <class 'int'>, 'load_weights': <class 'bool'>, 'shuffle_weights': <class 'bool'>, 'action_steps': <class 'int'>, 'obj_fix_prob': <class 'float'>, 'obj_stretch_conditions': <class 'list'>, 'obj_rotation_conditions': <class 'list'>, 'obj_x': <class 'int'>, 'obj_y': <class 'float'>, 'obj_damping': <class 'NoneType'>, 'obj_friction': <class 'NoneType'>, 'obj_set': <class 'str'>, 'obj_pos_kind': <class 'NoneType'>, 'fovea_range': <class 'float'>, 'maximum_goal_activation': <class 'float'>, 'evaluation_episodes': <class 'int'>, 'demo_episodes_max_single_goal': <class 'int'>, 'demo_episodes_max_trials': <class 'int'>}` |
| policy_base | `1.3` |
| policy_base_arm | `[0.8, -1.3, -1.3]` |
| policy_ema_eta | `0.05` |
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
| tests | `36` |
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
| context_block_epochs | `0` |
| credit_hold_steps | `0` |
| cti_measures | `False` |
| cum_match_stop_th | `1.0` |
| decay | `5.0` |
| demo_episodes_max_single_goal | `5` |
| demo_episodes_max_trials | `100` |
| drop_first_n_steps | `25` |
| early_measures | `True` |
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
| internal_sigma | `1.0` |
| internal_size | `100` |
| load_weights | `False` |
| local_decay | `5.0` |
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
| param_types | `{'task_space': <class 'dict'>, 'stime': <class 'int'>, 'drop_first_n_steps': <class 'int'>, 'policy_selection_steps': <class 'int'>, 'env_reset_freq': <class 'int'>, 'esn_tau': <class 'float'>, 'esn_alpha': <class 'float'>, 'esn_epsilon': <class 'float'>, 'arm_input': <class 'int'>, 'arm_hidden': <class 'int'>, 'arm_output': <class 'int'>, 'grip_input': <class 'int'>, 'grip_hidden': <class 'int'>, 'grip_output': <class 'int'>, 'grip_map_name': <class 'str'>, 'grip_encoding': <class 'str'>, 'grip_input_norm': <class 'str'>, 'grip_out_fn': <class 'str'>, 'grip_norm_name': <class 'str'>, 'grip_touch_gain': <class 'float'>, 'grip_posture_split': <class 'bool'>, 'grip_block_sides': <class 'NoneType'>, 'grip_basis_name': <class 'NoneType'>, 'grip_policy_dim': <class 'NoneType'>, 'policy_winner': <class 'str'>, 'map_winner': <class 'str'>, 'map_update': <class 'str'>, 'map_ema_eta': <class 'float'>, 'policy_update': <class 'str'>, 'policy_ema_eta': <class 'float'>, 'internal_size': <class 'int'>, 'visual_size': <class 'int'>, 'visual_pixels': <class 'int'>, 'visual_binary': <class 'bool'>, 'somatosensory_size': <class 'int'>, 'proprioception_size': <class 'int'>, 'policy_size': <class 'int'>, 'num_objects': <class 'int'>, 'v_eradial_prop': <class 'float'>, 'ss_eradial_prop': <class 'float'>, 'p_eradial_prop': <class 'float'>, 'a_eradial_prop': <class 'float'>, 'policy_params_amplitude': <class 'float'>, 'decay': <class 'float'>, 'local_decay': <class 'float'>, 'base_match_sigma': <class 'float'>, 'match_sigma': <class 'float'>, 'base_internal_sigma': <class 'float'>, 'internal_sigma': <class 'float'>, 'base_lr': <class 'float'>, 'max_lr': <class 'float'>, 'stm_lr': <class 'float'>, 'v_lr': <class 'float'>, 'ss_lr': <class 'float'>, 'p_lr': <class 'float'>, 'a_lr': <class 'float'>, 'policy_base_arm': <class 'list'>, 'policy_base': <class 'float'>, 'base_policy_noise': <class 'float'>, 'max_policy_noise': <class 'float'>, 'policy_weights_sigma': <class 'float'>, 'motor_noise': <class 'float'>, 'representation_sigma': <class 'float'>, 'modalities_weights': <class 'tuple'>, 'match_mode': <class 'str'>, 'touch_gate': <class 'bool'>, 'touch_normalize': <class 'bool'>, 'touch_grade': <class 'bool'>, 'touch_grade_any': <class 'float'>, 'touch_grade_ref': <class 'float'>, 'touch_grade_events': <class 'bool'>, 'touch_grade_double': <class 'float'>, 'match_abs_bonus': <class 'float'>, 'match_abs_frac': <class 'float'>, 'touch_bilateral_scale': <class 'float'>, 'touch_bilateral_gain': <class 'float'>, 'touch_overload': <class 'float'>, 'touch_overload_alpha': <class 'float'>, 'credit_hold_steps': <class 'int'>, 'gentle_bonus': <class 'float'>, 'gentle_limit': <class 'float'>, 'gentle_hold': <class 'int'>, 'gentle_relative': <class 'bool'>, 'policy_prune': <class 'float'>, 'policy_primitives_file': <class 'str'>, 'policy_primitives_sigma': <class 'float'>, 'policy_primitives_frac': <class 'float'>, 'early_measures': <class 'bool'>, 'cti_measures': <class 'bool'>, 'early_steps': <class 'list'>, 'touch_incr_th': <class 'float'>, 'policy_update_min_match': <class 'float'>, 'policy_update_min_mod_match': <class 'float'>, 'policy_noise_subspace_k': <class 'int'>, 'policy_noise_floor': <class 'float'>, 'policy_output_space': <class 'bool'>, 'policy_noise_reach_k': <class 'int'>, 'policy_update_baseline': <class 'float'>, 'saliency': <class 'bool'>, 'sal_lambda': <class 'float'>, 'sal_gamma': <class 'float'>, 'sal_kappa': <class 'float'>, 'sal_temp': <class 'float'>, 'match_incr_th': <class 'float'>, 'cum_match_stop_th': <class 'float'>, 'predict_lr': <class 'float'>, 'epochs': <class 'int'>, 'batch_size': <class 'int'>, 'context_block_epochs': <class 'int'>, 'lr_peak_c': <class 'float'>, 'lr_peak_start': <class 'float'>, 'lr_peak_tail': <class 'float'>, 'lr_log_a': <class 'float'>, 'lr_log_b': <class 'float'>, 'obj_rot_noise_deg': <class 'float'>, 'obj_stretch_noise': <class 'float'>, 'policy_readout_sigma': <class 'float'>, 'tests': <class 'int'>, 'epochs_to_test': <class 'int'>, 'load_weights': <class 'bool'>, 'shuffle_weights': <class 'bool'>, 'action_steps': <class 'int'>, 'obj_fix_prob': <class 'float'>, 'obj_stretch_conditions': <class 'list'>, 'obj_rotation_conditions': <class 'list'>, 'obj_x': <class 'int'>, 'obj_y': <class 'float'>, 'obj_damping': <class 'NoneType'>, 'obj_friction': <class 'NoneType'>, 'obj_set': <class 'str'>, 'obj_pos_kind': <class 'NoneType'>, 'fovea_range': <class 'float'>, 'maximum_goal_activation': <class 'float'>, 'evaluation_episodes': <class 'int'>, 'demo_episodes_max_single_goal': <class 'int'>, 'demo_episodes_max_trials': <class 'int'>}` |
| policy_base | `1.3` |
| policy_base_arm | `[0.8, -1.3, -1.3]` |
| policy_ema_eta | `0.05` |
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
| tests | `36` |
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

- Stepping-bug status: FIXED, one SensoryMotorCircle per episode (code snapshot ~/tmp/kss/ln/code_fix = grasp3t 09486d4 + the default-off options committed in cb7a095).
- Script ~/tmp/kss/ln/sweepema1.sh (= sweepmin.sh with code_fix, the new root and the two EMA options), launched 2026-12-06 10:25, seeds 200-204 on mind2 and 205-209 on mind1, PAR 8.
- Report written on server from a mirror (~/tmp/kss/report_mirror/mind2/mind1: last main.dump.npy and status of every run) of ~/tmp/kss/ln/fig567_grasp3t_fix_ema1 on mind2/mind1; the 'code at report time' row is the server grasp3t worktree, not the code snapshot that trained the runs.
