OPTS=(-o 'local_comp_norm=True' -o 'local_decay=2.0' -o 'internal_sigma=3.0' -o 'policy_prune=0.0' -o 'map_update="ema"' -o 'map_ema_eta=1.0' -o 'policy_update="ema"' -o 'policy_ema_eta=1.0'
  -o 'obj_set="grasp3t"' -o 'obj_pos_kind={"still":[16.14,6.2],"movable":[16.14,6.2],"controllable":[16.14,6.2]}'
  -o 'obj_stretch_conditions=[1]' -o 'obj_rotation_conditions=[0.0,0.392699,0.785398]' -o 'policy_base_arm=[0.8,-1.3,-1.3]'
  -o 'policy_base=1.3' -o 'visual_pixels=24' -o 'visual_binary=False' -o 'visual_gray=True' -o 'visual_size=576' -o 'fovea_range=8.0' -o 'match_incr_inv=0.01' -o 'goal_uniform_fallback=True')
