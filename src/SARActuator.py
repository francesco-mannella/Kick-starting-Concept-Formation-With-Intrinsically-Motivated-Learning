import numpy as np

from Actuator import Actuator


class SARActuator(Actuator):
    def __init__(self, env, actuator_map, actuator_weights, **kargs):
        super().__init__(env, actuator_map, actuator_weights, **kargs)
        self.units = kargs.get("sar_units", 20)
        self.d_attn = kargs.get("sar_dattn", 5)
        n, d, o = self.units, self.d_attn, self.num_outputs
        self.shapes = {"theta0": (1,), "W_h": (n, n), "W_k": (d, n), "W_v": (n, n)}
        self.num_sar_params = sum(int(np.prod(s)) for s in self.shapes.values())
        # the policy vector reaches the actuator as (num_policy, num_outputs), so it is
        # padded to a multiple of num_outputs; the pad weights are unused
        self.num_policy = -(-self.num_sar_params // o)
        self.params = np.zeros((self.num_policy, o))
        fixed = np.random.RandomState(kargs.get("sar_seed", 0))
        self.W_in = fixed.randn(n, self.num_hidden) / np.sqrt(self.num_hidden)
        self.W_q = fixed.randn(d, n) / np.sqrt(n)
        self.W_out = fixed.randn(o, n) / np.sqrt(n)
        self._w_for = None
        self.readout_gain = kargs.get("sar_readout_gain", 1.0)
        self.reset()

    def weights(self):
        if self._w_for is not self.params:
            flat, w, start = self.params.ravel(), {}, 0
            for name, shape in self.shapes.items():
                size = int(np.prod(shape))
                w[name] = flat[start : start + size].reshape(shape)
                if name != "theta0":
                    w[name] = w[name] / np.sqrt(self.units)
                start += size
            self._w, self._w_for = w, self.params
        return self._w

    def step(self, state):
        w = self.weights()
        x = w["theta0"][0] * self.drive(state)
        n = self.t
        if n:
            q = self.W_q @ self.h
            scores = self.keys[:n] @ q / np.sqrt(self.d_attn)
            attn = np.exp(scores - scores.max())
            context = (attn / attn.sum()) @ self.values[:n]
        else:
            context = 0.0
        if n == len(self.keys):
            self.keys = np.concatenate([self.keys, np.zeros_like(self.keys)])
            self.values = np.concatenate([self.values, np.zeros_like(self.values)])
        self.keys[n] = w["W_k"] @ self.h
        self.values[n] = w["W_v"] @ self.h
        self.t = n + 1
        self.h = np.tanh(x + w["W_h"] @ self.h + context)
        out = self.readout(self.h)
        return np.tanh(out) if self.output == "tanh" else np.clip(out, -1, 1)

    def drive(self, state):
        return self.W_in @ self.hidden(state)

    def readout(self, h):
        return self.W_out @ h

    def reset(self):
        self.h = np.zeros(self.units)
        self.t = 0
        self.keys = np.zeros((64, self.d_attn))
        self.values = np.zeros((64, self.units))


class SARReadoutActuator(SARActuator):
    def __init__(self, env, actuator_map, actuator_weights, **kargs):
        super().__init__(env, actuator_map, actuator_weights, **kargs)
        n, d, o = self.units, self.d_attn, self.num_outputs
        self.num_policy = n
        self.params = np.zeros((n, o))
        fixed = np.random.RandomState(kargs.get("sar_seed", 0) + 1)
        scale = kargs.get("sar_fixed_scale", 1.1) / np.sqrt(n)
        self._w = {
            "theta0": np.array([1.0]),
            "W_h": scale * fixed.randn(n, n),
            "W_k": scale * fixed.randn(d, n),
            "W_v": scale * fixed.randn(n, n),
        }
        self._w_for = self.params
        self.readout_gain = kargs.get("sar_readout_gain", 0.5)

    def weights(self):
        return self._w

    def readout(self, h):
        return self.readout_gain * (h @ self.params)


class SARBypassActuator(SARReadoutActuator):
    def __init__(self, env, actuator_map, actuator_weights, **kargs):
        super().__init__(env, actuator_map, actuator_weights, **kargs)
        fixed = np.random.RandomState(kargs.get("sar_seed", 0) + 2)
        self.W_raw = fixed.randn(self.units, self.num_inputs) / np.sqrt(self.num_inputs)
        self.readout_gain = kargs.get("sar_readout_gain", 0.8)
        self.touch_scale = np.ones(self.num_inputs)
        self.touch_scale[: self.input_blocks[0]] = kargs.get("touch_gain", 1.0)

    def drive(self, state):
        if self.input_norm == "block_rms":
            state = (state - self.input_mean) / self.input_scale
        return self.W_raw @ (self.touch_scale * state)
