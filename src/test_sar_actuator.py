import numpy as np

from SARActuator import SARActuator, SARBypassActuator, SARReadoutActuator

KW = dict(num_inputs=47, num_hidden=75, num_outputs=5, output="tanh")


def make(seed=0, theta=None):
    amap = np.random.RandomState(1).randn(47, 75)
    act = SARActuator(None, amap, None, sar_seed=seed, **KW)
    if theta is not None:
        act.params = theta.reshape(act.num_policy, act.num_outputs)
    return act


def rollout(act, seq):
    act.reset()
    return np.array([act.step(s) for s in seq])


def make_states():
    return np.random.RandomState(2).rand(30, 47)


def test_param_count():
    act = make()
    assert act.num_sar_params == 901
    assert act.params.size == 905 == act.num_policy * act.num_outputs


def test_readout_actuator():
    amap = np.random.RandomState(1).randn(47, 75)
    act = SARReadoutActuator(None, amap, None, num_inputs=47, num_hidden=75, num_outputs=5, output="tanh")
    st = make_states()
    assert act.params.size == 100 == act.num_policy * act.num_outputs
    assert np.abs(rollout(act, st)).max() == 0
    act.params = np.random.RandomState(3).randn(20, 5)
    out = rollout(act, st)
    assert np.abs(out).max() <= 1 and out.std(0).min() > 0


def test_bypass_actuator():
    act = SARBypassActuator(None, None, None, num_inputs=47, num_hidden=75, num_outputs=5, output="tanh")
    st = make_states()
    assert act.params.size == 100
    assert np.abs(rollout(act, st)).max() == 0
    act.params = np.random.RandomState(3).randn(20, 5)
    out = rollout(act, st)
    assert np.abs(out).max() <= 1 and out.std(0).min() > 0


def test_zero_theta_gives_zero_output():
    out = rollout(make(theta=np.zeros(905)), make_states())
    assert np.abs(out).max() == 0


def test_output_range_and_signal():
    st = make_states()
    theta = 0.07 * np.random.RandomState(3).randn(905)
    out = rollout(make(theta=theta), st)
    assert out.shape == (30, 5) and np.abs(out).max() <= 1
    assert out.std(0).min() > 0


def test_reset_gives_same_trajectory():
    st = make_states()
    act = make(theta=np.random.RandomState(3).randn(905) * 0.07)
    assert np.array_equal(rollout(act, st), rollout(act, st))


def test_policy_changes_trajectory():
    st = make_states()
    r = np.random.RandomState(4)
    a = rollout(make(theta=0.07 * r.randn(905)), st)
    b = rollout(make(theta=0.07 * r.randn(905)), st)
    assert np.abs(a - b).mean() > 1e-4


def test_history_matters():
    st = make_states()
    theta = 0.5 * np.random.RandomState(5).randn(905)
    act = make(theta=theta)
    full = rollout(act, st)[-1]
    last = rollout(act, st[-1:])[-1]
    assert not np.allclose(full, last)


def test_small_input_change_small_output_change():
    st = make_states()
    th = 16 * 0.07 * np.random.RandomState(8).randn(905)
    a = rollout(make(theta=th), st)
    b = rollout(make(theta=th), st + 0.01 * np.random.RandomState(9).randn(*st.shape))
    assert np.abs(a - b)[10:].mean() < 0.02


def test_no_nan_at_large_weights():
    st = make_states()
    out = rollout(make(theta=3 * np.random.RandomState(6).randn(905)), st)
    assert np.isfinite(out).all()


def test_simulator_rollout():
    import box2dsim  # noqa: F401
    from params import Parameters
    from SMAgent import SMAgent
    from SMEnv import SMEnv

    params = Parameters()
    env = SMEnv(42, params)
    state = env.reset(3)
    agent = SMAgent(env)
    agent.grip_agent.grip = SARActuator(
        env, agent.grip_agent.grip.map, None, sar_seed=0,
        num_inputs=params.grip_input, num_hidden=params.grip_hidden,
        num_outputs=params.grip_output, output=params.grip_out_fn,
        input_norm=params.grip_input_norm, norm_name=params.grip_norm_name,
        encoding=params.grip_encoding, touch_gain=params.grip_touch_gain,
        input_blocks=(params.somatosensory_size, params.proprioception_size, 2),
    )
    agent.grip_agent.num_params = 905
    agent.updatePolicy(np.random.RandomState(7).randn(905))
    agent.reset()
    actions = []
    for _ in range(40):
        a = agent.step(state)
        actions.append(a.copy())
        state = env.step(a)
    actions = np.array(actions)
    assert np.isfinite(actions).all() and actions.std(0).max() > 0


if __name__ == "__main__":
    test_param_count()
    test_zero_theta_gives_zero_output()
    test_readout_actuator()
    test_bypass_actuator()
    test_output_range_and_signal()
    test_reset_gives_same_trajectory()
    test_policy_changes_trajectory()
    test_history_matters()
    test_small_input_change_small_output_change()
    test_no_nan_at_large_weights()
    test_simulator_rollout()
    print("ok")
