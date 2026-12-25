import argparse
import glob
import os
import shutil
import sys
import time
import traceback
import types
from collections import defaultdict
from itertools import chain, cycle, repeat
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import mutual_info_score

from params import Parameters
from SMAgent import SMAgent
from SMController import SMController
from SMEnv import SMEnv, SMEnvParasite
from early_measures import early_measures
from size_effect import CTI_KINDS, cti_metrics, perturbed_cti
from SMGraphs import GraphManager
from storage import StorageManager
from touch_layout import inner_slices
from tplot import TPlotManager

try:
    import wandb
except ImportError:
    wandb = None


matplotlib.use("Agg")
np.set_printoptions(formatter={"float": "{:6.4f}".format})


class RepeatedGoalPrototypeException(Exception):
    pass


class TimeLimitsException(Exception):
    pass


class SensoryMotorCircle:
    def __init__(self, main, action_steps=5, rng=None):
        self.t = 0
        self.action_steps = action_steps
        self.main = main
        self.rng = rng if rng is not None else main.rng
        self.used = None

    def record_used(self, agent):
        if self.main.params.policy_prune > 0:
            activity = agent.grip_agent.grip.last_activity
            self.used = activity.copy() if self.used is None else np.maximum(self.used, activity)

    def used_mask(self, threshold):
        return np.zeros(self.main.params.grip_hidden) if self.used is None else (self.used >= threshold).astype(float)

    def reset_used(self):
        self.used = None

    def step(self, env, agent, state):
        if self.t % self.action_steps == 0:
            self.action = agent.step(state)
            self.record_used(agent)
        state = env.step(self.action)

        self.t += 1
        return state

    def noisy_step(self, env, agent, state):
        if self.t % self.action_steps == 0:
            self.action = agent.step(state)
            self.record_used(agent)
        state = env.step(
            self.action
            + self.rng.normal(scale=self.main.params.motor_noise, size=self.action.shape)
        )

        self.t += 1
        return state


def lr_bump(inc, p):
    """Learning rate as a skewed bump over competence c = 1 - sqrt(inc): Gaussian rise from lr_peak_start to 1 at lr_peak_c, Cauchy-like tail down to 0 at c = 1."""
    if getattr(p, "lr_log_a", 0):
        x = np.log(p.base_internal_sigma + (p.internal_sigma - p.base_internal_sigma) * np.clip(inc, 0, 1))
        return p.base_lr + (p.max_lr - p.base_lr) * np.exp(-p.lr_log_a * x**2 - p.lr_log_b * x**3)
    c = 1 - np.sqrt(np.clip(inc, 0, 1))
    cp, k = p.lr_peak_c, p.lr_peak_tail
    wl = cp / np.sqrt(-2 * np.log(p.lr_peak_start))
    r = lambda x: 1 / (1 + ((x - cp) / k) ** 2)
    f = np.where(c <= cp, np.exp(-((c - cp) ** 2) / (2 * wl**2)), (r(c) - r(1)) / (1 - r(1)))
    return p.base_lr + (p.max_lr - p.base_lr) * f


def softmax(x, t=0.01):
    e = np.exp(x / t)
    return e / (e.sum() + 1e-100)


def touch_map_size(params):
    return params.somatosensory_size + int(getattr(params, "touch_bilateral_scale", 0.0) > 0)


def held_onsets(onset, batch_ss, policy_changed, i, k):
    """Touch onsets of k steps ago whose contact held in every step since and whose policy did not change."""
    if i - k < 0:
        return np.zeros(onset.shape[0], dtype=bool)
    contact = (batch_ss[:, i - k : i + 1, :].sum(-1) > 0).all(axis=1)
    unchanged = ~policy_changed[:, i - k + 1 : i + 1].any(axis=1)
    return onset[:, i - k] & contact & unchanged


def gentle_bonus_value(params, window_effort, bilateral):
    """Mean smoothed effort over the hold window and the bonus b * bilateral * max(0, 1 - mean / limit)."""
    valid = np.asarray(window_effort, dtype=float)
    valid = valid[~np.isnan(valid)]
    if valid.size == 0:
        return np.nan, 0.0
    mean = float(valid.mean())
    if not bilateral:
        return mean, 0.0
    return mean, params.gentle_bonus * max(0.0, 1.0 - mean / params.gentle_limit)


def relative_effort(params, effort, joints):
    """With gentle_relative the effort is divided by the summed absolute claw angles actually reached, so it measures overshoot of the command independently of object size."""
    if not getattr(params, "gentle_relative", False) or effort is None:
        return effort
    return effort / max(float(np.abs(np.asarray(joints)[3:7]).sum()), 1e-6)


def smooth_effort(alpha, effort, previous):
    """Exponential average of the claw effort within a contact bout; the first step of a bout (previous is NaN) is raw."""
    if alpha >= 1.0 or previous is None or np.isnan(previous):
        return effort
    return alpha * effort + (1.0 - alpha) * previous


def touch_overloaded(params, touch, effort):
    """True when the claw is held open past its command by more than touch_overload while something touches."""
    limit = getattr(params, "touch_overload", 0.0)
    return bool(limit > 0 and effort is not None and effort > limit and np.any(np.asarray(touch) > 0))


def touch_input(params, touch, effort=None):
    """Touch fed to the maps: with touch_overload the input is all zeros while the motor effort of the claw is over the limit; with touch_normalize the pattern s / sum(s) times the peak amplitude (support unchanged); with touch_bilateral_scale an extra input equal to scale times the AND of the two inner faces; with touch_bilateral_gain the inner-face sensors are multiplied by the gain while both faces are active."""
    overloaded = touch_overloaded(params, touch, effort)
    touch = np.asarray(touch, dtype=float)
    if getattr(params, "touch_normalize", False):
        total = touch.sum(-1, keepdims=True)
        touch = np.where(total > 0, touch / np.where(total > 0, total, 1.0) * touch.max(-1, keepdims=True), 0.0)
    scale = getattr(params, "touch_bilateral_scale", 0.0)
    gain = getattr(params, "touch_bilateral_gain", 0.0)
    if scale > 0 or gain > 0:
        left, right = inner_faces(params)
        both = (touch[..., left] > 0).any(-1) & (touch[..., right] > 0).any(-1)
        if gain > 0:
            inner = np.zeros(touch.shape[-1], dtype=bool)
            inner[left] = True
            inner[right] = True
            touch = np.where(both[..., None] & inner, gain * touch, touch)
        if scale > 0:
            touch = np.concatenate([touch, scale * both[..., None]], axis=-1)
    return np.zeros_like(touch) if overloaded else touch


def inner_faces(params):
    return inner_slices(getattr(params, "obj_set", "orig"))


def touch_grade(params, touch):
    """Graded touch gain: partial credit for any contact plus credit growing with the smaller inner-face receptor count."""
    touch = np.asarray(touch)
    left, right = inner_faces(params)
    both = np.minimum((touch[..., left] > 0).sum(-1), (touch[..., right] > 0).sum(-1))
    if params.touch_grade_double > 0:
        credit = np.where(both >= params.touch_grade_ref, params.touch_grade_double, 1.0)
    else:
        credit = params.touch_grade_any + (1 - params.touch_grade_any) * np.minimum(1.0, both / params.touch_grade_ref)
    return np.where((touch > 0).any(-1), credit, 0.0)


def near_record_match(params, match, record):
    """Match kept only when it reaches match_abs_frac of the highest match seen so far in the run."""
    return np.where(match >= params.match_abs_frac * record, match, 0.0)


def build_episode_dataset(params):
    """
    Build a dataset mapping unique indices to (obj_param_space_index, context) pairs.

    This provides a common dataset of episode types with defining parameters that can
    be used across run_episodes, evaluation_episodes, and single_demo.py.

    Args:
        params: Parameters object containing obj_stretch_conditions, obj_rotation_conditions,
                obj_y, and obj_x.

    Returns:
        tuple: (pd.DataFrame, list)
            - DataFrame with columns ['index', 'obj_param_index', 'context', 'stretch', 'rotation']
            - List of obj_params_space dictionaries
    """
    obj_params_space = [
        {
            "stretch_conditions": [stretch],
            "rotation_conditions": [rotation],
            "pos": [params.obj_y, params.obj_x],
        }
        for stretch in params.obj_stretch_conditions
        for rotation in params.obj_rotation_conditions
    ]

    contexts = [1, 2, 3]

    dataset = []
    idx = 0
    for obj_idx, obj_params in enumerate(obj_params_space):
        for context in contexts:
            dataset.append(
                {
                    "index": idx,
                    "obj_param_index": obj_idx,
                    "context": context,
                    "stretch": obj_params["stretch_conditions"][0],
                    "rotation": obj_params["rotation_conditions"][0],
                }
            )
            idx += 1

    df = pd.DataFrame(dataset)
    df = df.astype(
        {
            "index": "int",
            "obj_param_index": "int",
            "context": "int",
            "stretch": "float",
            "rotation": "float",
        }
    )

    return (df, obj_params_space)


class EpisodeRunner:
    """
    Encapsulates the execution and rendering of episodes.

    This class provides a unified interface for running episodes that can be used
    in run_episodes, evaluation_episodes, and wherever episodes are executed and/or rendered.
    """

    def __init__(self, main_instance):
        """
        Initialize the EpisodeRunner.

        Args:
            main_instance: Reference to the Main instance containing params, controller, etc.
        """
        self.main = main_instance
        self.params = main_instance.params

    def prepare_environment(
        self,
        episode_index,
        seed,
        obj_params,
        context,
        render=None,
        plot_path=None,
        render_params=None,
    ):
        """
        Prepare a single environment for episode execution.

        Args:
            episode_index: Index of the episode in the batch.
            seed: Random seed for the environment.
            obj_params: Object parameters dictionary.
            context: Context value (1, 2, or 3).
            render: Render mode ('offline' or None).
            plot_path: Path for saving rendered output.

        Returns:
            tuple: (env, state) - The initialized environment and initial state.
        """
        env = SMEnv(
            seed,
            self.params,
            self.params.action_steps,
            rand_obj_params=obj_params,
            render_params=render_params,
        )

        state = env.reset(
            context,
            plot=plot_path,
            render=render,
        )

        return env, state

    def initialize_episode_state(self, controller, episode_index, state):
        """
        Initialize the controller's model data for a single episode's initial state.

        Args:
            controller: SMController instance.
            episode_index: Index of the episode in the batch.
            state: Initial state from the environment.
        """
        controller.model_data["batch_v"][episode_index, 0, :] = state[
            "VISUAL_SENSORS"
        ].ravel()
        controller.model_data["batch_ss"][episode_index, 0, :] = touch_input(self.params, state["TOUCH_SENSORS"], state.get("TOUCH_EFFORT"))
        controller.model_data["batch_p"][episode_index, 0, :] = state["JOINT_POSITIONS"][
            :5
        ]

    def render_episode_results(
        self,
        env,
        controller,
        episode_index,
        episode_len,
        max_match,
        cum_match,
        maps_path=None,
    ):
        """
        Render the results of a completed episode.

        Args:
            env: The environment instance.
            controller: SMController instance.
            episode_index: Index of the episode.
            episode_len: Length of the episode.
            max_match: Maximum match values array.
            cum_match: Cumulative match values array.
        """
        ep_len = episode_len
        full_match_value = controller.model_data["match_value"][episode_index, :ep_len]
        full_cum_match = cum_match[episode_index, :ep_len] / self.params.cum_match_stop_th
        full_max_match = max_match[episode_index, :ep_len]
        f_vp = controller.model_data["v_p"][episode_index, :ep_len]
        f_ssp = controller.model_data["ss_p"][episode_index, :ep_len]
        f_pp = controller.model_data["p_p"][episode_index, :ep_len]
        f_ap = controller.model_data["a_p"][episode_index, :ep_len]
        f_gp = controller.model_data["g_p"][episode_index, :ep_len]

        env.render_info(
            full_match_value,
            full_max_match,
            full_cum_match,
            f_vp,
            f_ssp,
            f_pp,
            f_ap,
            f_gp,
            maps_path,
        )
        env.close()

    def run_batch_episodes(
        self,
        agent,
        controller,
        contexts,
        envs,
        states,
    ):
        """
        Run a batch of episodes and return results.

        This is the main entry point for executing episodes, encapsulating
        the core logic from run_episodes.

        Args:
            agent: SMAgent instance.
            controller: SMController instance with initialized model_data.
            contexts: Array of context values for each episode.
            envs: List of environment instances.
            states: List of initial states.

        Returns:
            tuple: (matches, max_match, cum_match, episode_len, policy_changed, goal_activation)
        """
        return self.main.run_episodes(agent, controller, contexts, envs, states)


class Main:
    def __init__(self, params, seed=None, plots=False, sm=None):

        self.params = params
        self.sm = sm if sm is not None else StorageManager()
        self.gm = GraphManager(sm, params)

        print("Main", flush=True)

        if seed is None:
            seed = np.frombuffer(os.urandom(4), dtype=np.uint32)[0]
        self.rng = np.random.RandomState(seed)
        torch.manual_seed(seed)
        self.seed = seed

        self.plots = plots
        self.start = time.perf_counter()
        # if self.plots is True:
        #     remove_figs()

        self.random_obj_params = {
            "stretch_conditions": self.params.obj_stretch_conditions,
            "rotation_conditions": self.params.obj_rotation_conditions,
            "pos": [self.params.obj_y, self.params.obj_x],
        }

        # Build episode dataset using the common function
        self.episode_dataset, self.obj_params_space = build_episode_dataset(self.params)

        self.env = SMEnv(
            seed,
            self.params,
            self.params.action_steps,
            rand_obj_params=self.random_obj_params,
        )
        self.agent = SMAgent(self.env)

        self.controller = SMController(
            params=self.params,
            sm=sm,
            rng=self.rng,
            load=self.params.load_weights,
            shuffle=self.params.shuffle_weights,
        )
        self.logs = np.zeros([self.params.epochs, 3])
        self.epoch = 0

        # Initialize the episode runner
        self.episode_runner = EpisodeRunner(self)

    def __getstate__(self):
        return {
            "params": self.params.__getstate__(),
            "controller": self.controller.__getstate__(),
            "env": self.env.__getstate__(),
            "rng": self.rng.__getstate__(),
            "seed": self.seed,
            "plots": self.plots,
            "logs": self.logs,
            "epoch": self.epoch,
            "sm": self.sm.__getstate__(),
            "controller_par": (
                self.controller_par.__getstate__()
                if hasattr(self, "controller_par")
                else None
            ),
            "logs_par": getattr(self, "logs_par", None),
        }

    def __setstate__(self, state):

        self.params = Parameters()
        self.sm = StorageManager.from_state(state["sm"])
        self.params.__setstate__(state["params"])
        self.plots = state["plots"]
        self.logs = state["logs"]
        self.epoch = state["epoch"]
        self.seed = state["seed"]
        torch.manual_seed(self.seed)
        self.rng = np.random.RandomState()
        self.rng.__setstate__(state["rng"])

        self.random_obj_params = {
            "stretch_conditions": self.params.obj_stretch_conditions,
            "rotation_conditions": self.params.obj_rotation_conditions,
            "pos": [self.params.obj_y, self.params.obj_x],
        }

        # Build episode dataset using the common function
        self.episode_dataset, self.obj_params_space = build_episode_dataset(self.params)

        nlogs = len(self.logs)
        if self.params.epochs > nlogs:
            tmp = np.zeros([self.params.epochs, 3])
            tmp[:nlogs, :] = self.logs.copy()
            self.logs = tmp
            tmp = np.zeros([self.params.epochs, 2])

        self.env = SMEnv(
            self.seed,
            self.params,
            self.params.action_steps,
            rand_obj_params=self.random_obj_params,
        )
        self.controller = SMController(
            self.params,
            self.sm,
            self.rng,
            load=self.params.load_weights,
            shuffle=self.params.shuffle_weights,
        )

        self.controller.__setstate__(state["controller"])
        self.env.__setstate__(state["env"])
        self.env.params = self.params

        if state.get("controller_par") is not None:
            self.controller_par = self._build_parasite_controller()
            self.controller_par.__setstate__(state["controller_par"])
            self.logs_par = np.zeros([max(self.params.epochs, len(state["logs_par"])), 3])
            self.logs_par[: len(state["logs_par"])] = state["logs_par"]

        self.agent = SMAgent(self.env)
        self.start = time.perf_counter()

        # Initialize the episode runner
        self.episode_runner = EpisodeRunner(self)
        # if self.plots is True:
        #     remove_figs(self.epoch)

    def _build_parasite_controller(self):
        return SMController(
            self.params,
            self.sm,
            np.random.RandomState([int(self.seed), 1]),
            load=self.params.load_weights,
            shuffle=self.params.shuffle_weights,
        )

    def train_obj_params(self, params_ind, epoch, episode):
        base = self.obj_params_space[params_ind[episode]]
        sr, ss = getattr(self.params, "obj_rot_noise_deg", 0), getattr(self.params, "obj_stretch_noise", 0)
        if not (sr or ss):
            return base
        rs = np.random.RandomState([int(self.seed), int(epoch), int(episode), 13])
        return {
            **base,
            "rotation_conditions": [base["rotation_conditions"][0] + rs.randn() * np.radians(sr)],
            "stretch_conditions": [base["stretch_conditions"][0] * (1 + rs.randn() * ss)],
        }

    def batch_conditions(self, epoch):
        """Contexts and object-parameter indices of the training batch of an epoch: all cells mixed, or one cell per block of context_block_epochs epochs."""
        n, block = self.params.batch_size, getattr(self.params, "context_block_epochs", 0)
        if not block:
            gen = cycle(chain.from_iterable(repeat(x, 3) for x in range(len(self.obj_params_space))))
            return (np.arange(n) % 3) + 1, np.array([next(gen) for _ in range(n)])
        rs = np.random.RandomState([int(self.seed), 7])
        cells = [rs.randint(9)]
        for _ in range(epoch // block):
            cells.append((cells[-1] + 1 + rs.randint(8)) % 9)
        return np.full(n, cells[-1] // 3 + 1), np.full(n, cells[-1] % 3)

    def get_episode_config(self, episode_index):
        """
        Get the configuration for a specific episode type by index.

        Args:
            episode_index: Index into the episode dataset (0 to len(episode_dataset)-1).

        Returns:
            dict: Episode configuration with keys 'obj_param_index', 'context', 'stretch', 'rotation'.

        Raises:
            ValueError: If episode_index is out of range.
        """
        if episode_index < 0 or episode_index >= len(self.episode_dataset):
            raise ValueError(
                f"Episode index must be between 0 and "
                f"{len(self.episode_dataset) - 1}, got {episode_index}"
            )
        row = self.episode_dataset.iloc[[episode_index]]
        return {col: row[col].iloc[0] for col in row.columns}

    def get_obj_params_for_episode(self, episode_index):
        """
        Get the object parameters for a specific episode type.

        Args:
            episode_index: Index into the episode dataset.

        Returns:
            dict: Object parameters dictionary.
        """
        config = self.get_episode_config(episode_index)
        return self.obj_params_space[config["obj_param_index"]]

    def reset_model_data(self, controller):

        for key in controller.model_data:
            controller.model_data[key][::] = np.nan if key in ("batch_effort_s", "batch_gentle") else 1 if key == "event_gain" else 0

    def initialize_model_data(self, controller, n_episodes=None):

        if n_episodes is None:
            n_episodes = self.params.batch_size

        controller.model_data = {
            "batch_v": np.zeros(
                [
                    n_episodes,
                    self.params.stime,
                    self.params.visual_size,
                ]
            ),
            "batch_ss": np.zeros(
                [
                    n_episodes,
                    self.params.stime,
                    touch_map_size(self.params),
                ]
            ),
            "batch_effort": np.zeros([n_episodes, self.params.stime]),
            "batch_effort_s": np.full([n_episodes, self.params.stime], np.nan),
            "batch_gentle": np.full([n_episodes, self.params.stime, 3], np.nan),
            "policy_extra": np.zeros([n_episodes, self.params.stime]),
            "event_gain": np.ones([n_episodes, self.params.stime]),
            "batch_prim": np.zeros([n_episodes, self.params.stime]),
            "policy_used": np.zeros([n_episodes, self.params.stime, self.params.grip_hidden]),
            "batch_p": np.zeros(
                [
                    n_episodes,
                    self.params.stime,
                    self.params.proprioception_size,
                ]
            ),
            "batch_a": np.zeros(
                [
                    n_episodes,
                    self.params.stime,
                    self.params.policy_size,
                ]
            ),
            "batch_c": np.zeros([n_episodes, self.params.stime, 1]),
            "batch_log": np.zeros([n_episodes, self.params.stime, 1]),
            "batch_g": np.zeros(
                [
                    n_episodes,
                    self.params.stime,
                    self.params.internal_size,
                ]
            ),
            "v_r": np.zeros(
                [
                    n_episodes,
                    self.params.stime,
                    self.params.internal_size,
                ]
            ),
            "ss_r": np.zeros(
                [
                    n_episodes,
                    self.params.stime,
                    self.params.internal_size,
                ]
            ),
            "p_r": np.zeros(
                [
                    n_episodes,
                    self.params.stime,
                    self.params.internal_size,
                ]
            ),
            "a_r": np.zeros(
                [
                    n_episodes,
                    self.params.stime,
                    self.params.internal_size,
                ]
            ),
            "v_p": np.zeros([n_episodes, self.params.stime, 2]),
            "ss_p": np.zeros([n_episodes, self.params.stime, 2]),
            "p_p": np.zeros([n_episodes, self.params.stime, 2]),
            "a_p": np.zeros([n_episodes, self.params.stime, 2]),
            "g_p": np.zeros([n_episodes, self.params.stime, 2]),
            "match_value": np.zeros([n_episodes, self.params.stime]),
            "match_value_per_mod": np.zeros([n_episodes, self.params.stime, 4]),
        }
        if self.params.saliency:
            K = self.params.internal_size
            controller.model_data["sal_bu"] = np.zeros([n_episodes, self.params.stime, 4], dtype=int)
            controller.model_data["sal_cw"] = np.zeros([n_episodes, self.params.stime, 4], dtype=int)
            controller.model_data["sal_store"] = np.zeros(
                [n_episodes, self.params.stime, 4, K], dtype=np.float32
            )

    def saliency_update_kwargs(self, controller):
        if not self.params.saliency:
            return {}
        md = controller.model_data
        n = md["sal_cw"].shape[0] * md["sal_cw"].shape[1]
        return {
            "sal_store": md["sal_store"].reshape(n, 4, -1),
            "sal_cw": md["sal_cw"].reshape(n, 4),
            "sal_bu": md["sal_bu"].reshape(n, 4),
        }

    def is_object_out_of_taskspace(self, state):
        obj_xy = state["OBJ_POSITION"][0, 0]
        xlim, ylim = (
            self.params.task_space["xlim"],
            self.params.task_space["ylim"],
        )
        return (
            obj_xy[0] < xlim[0]
            or obj_xy[0] > xlim[1]
            or obj_xy[1] < ylim[0]
            or obj_xy[1] > ylim[1]
        )

    def calc_match_inc_within_goal(self, policy_ended, controller):
        def corr(x):
            return np.corrcoef(np.arange(len(x)), x)[0, 1]

        corrs_coeffs_p = []
        corrs_coeffs_ss = []

        for i in range(policy_ended.shape[0]):
            prev_ind = -1
            for curr_ind in np.argwhere(policy_ended[i])[:, 0]:
                corr_ss = corr(
                    controller.model_data["match_value_per_mod"][
                        i, prev_ind + 1 : curr_ind + 1, 1
                    ]
                )
                if not np.isnan(corr_ss):
                    corrs_coeffs_ss.append(corr_ss)
                corr_p = corr(
                    controller.model_data["match_value_per_mod"][
                        i, prev_ind + 1 : curr_ind + 1, 2
                    ]
                )
                if not np.isnan(corr_p):
                    corrs_coeffs_p.append(corr_p)

        episode_match_inc_p = np.mean(corrs_coeffs_p)
        episode_match_inc_ss = np.mean(corrs_coeffs_ss)
        return episode_match_inc_p, episode_match_inc_ss

    def calc_grasp_metrics(self, contexts, controller, min_steps=5):
        """
        Readout only: an episode has a grasp when the inner faces of both fingers touch at the same
        time for min_steps consecutive steps (sensors 10-19 left, 20-29 right).
        """
        touch = controller.model_data["batch_ss"]
        left, right = inner_faces(self.params)
        both = (touch[..., left].sum(-1) > 0) & (touch[..., right].sum(-1) > 0)
        current = np.zeros(both.shape[0], dtype=int)
        longest = np.zeros(both.shape[0], dtype=int)
        for t in range(both.shape[1]):
            current = np.where(both[:, t], current + 1, 0)
            longest = np.maximum(longest, current)
        grasped = longest >= min_steps
        claw = np.abs(controller.model_data["batch_p"][..., 3])
        metrics = {"grasp_rate": grasped.mean(), "grasp_step_freq": both.mean()}
        if self.params.policy_prune > 0:
            used = controller.model_data["policy_used"].reshape(-1, self.params.grip_hidden)
            marked = used.sum(1) > 0
            if marked.any():
                metrics["policy_used_frac"] = float(used[marked].mean())
        if self.params.gentle_bonus > 0:
            gentle = controller.model_data["batch_gentle"].reshape(-1, 3)
            evaluated = ~np.isnan(gentle[:, 0])
            if evaluated.any():
                metrics["gentle_effort"] = float(gentle[evaluated, 0].mean())
                metrics["gentle_bilateral"] = float(gentle[evaluated, 1].mean())
                metrics["gentle_bonus"] = float(gentle[evaluated, 2].mean())
                metrics["gentle_bonus_rate"] = float((gentle[evaluated, 2] > 0).mean())
            for context in np.unique(contexts):
                g_ctx = controller.model_data["batch_gentle"][contexts == context].reshape(-1, 3)
                g_ctx = g_ctx[~np.isnan(g_ctx[:, 0])]
                if g_ctx.size:
                    metrics[f"gentle_effort_ctx{int(context)}"] = float(g_ctx[:, 0].mean())
                    metrics[f"gentle_bonus_ctx{int(context)}"] = float(g_ctx[:, 2].mean())
                    bil = g_ctx[g_ctx[:, 1] > 0]
                    if bil.size:
                        metrics[f"gentle_effort_bilateral_ctx{int(context)}"] = float(bil[:, 0].mean())
        if self.params.touch_overload > 0:
            effort = np.nan_to_num(controller.model_data["batch_effort_s"], nan=0.0)
            over = effort > self.params.touch_overload
            contact = (touch.sum(-1) > 0) | over
            metrics["overload_rate"] = over.sum() / max(contact.sum(), 1)
            for context in np.unique(contexts):
                in_context = contexts == context
                seen = effort[in_context][contact[in_context]]
                if seen.size:
                    metrics[f"effort_mean_ctx{int(context)}"] = seen.mean()
        for context in np.unique(contexts):
            in_context = contexts == context
            metrics[f"grasp_rate_ctx{int(context)}"] = grasped[in_context].mean()
            steps = both[in_context]
            if steps.any():
                metrics[f"grasp_claw_ctx{int(context)}"] = claw[in_context][steps].mean()
        return metrics

    def calc_mi_metrics(self, contexts, params_ind, controller, policy_ended):
        """
        Calculate mutual information between object configuration and touch sensors.
        """
        mask = np.ones(policy_ended.shape, dtype=bool)
        mask[
            :,
            : self.params.drop_first_n_steps + self.params.policy_selection_steps,
        ] = 0

        policies = controller.model_data["batch_a"][mask]
        unique_policies = controller.model_data["batch_a"][policy_ended].reshape(
            -1, policies.shape[-1]
        )
        policies = policies.reshape(-1, policies.shape[-1])
        km = KMeans(n_clusters=10, random_state=0)
        unique_policies_ind = km.fit_predict(unique_policies)
        policies_ind = km.predict(policies)
        # policies_sscore = silhouette_score(unique_policies, unique_policies_ind)
        policies_dispersion = (
            ((unique_policies - unique_policies.mean(axis=0)) ** 2).sum(axis=1)
        ).mean()

        divisor = unique_policies.shape[0] * policies_dispersion
        policies_inertia_norm = km.inertia_ / divisor if divisor else 0

        gripper = controller.model_data["batch_p"][mask]
        gripper = gripper.reshape(-1, gripper.shape[-1])
        km = KMeans(n_clusters=10, random_state=0)
        gripper_ind = km.fit_predict(gripper)
        # gripper_sscore = silhouette_score(gripper, gripper_ind)
        gripper_dispersion = (((gripper - gripper.mean(axis=0)) ** 2).sum(axis=1)).mean()
        gripper_inertia_norm = km.inertia_ / gripper.shape[0] / gripper_dispersion

        touch = controller.model_data["batch_ss"][mask][..., : self.params.somatosensory_size]
        # Discretize touch into 4 regions corresponding to gripper edges
        bins = np.arange(touch.shape[-1], step=10)
        discrete_touch = np.digitize(touch.argmax(axis=-1), bins)
        # No touch is a 5-th category
        discrete_touch[touch.sum(axis=-1) == 0] = 0
        discrete_touch = discrete_touch.reshape(-1)

        contexts = np.repeat(contexts[:, None], self.params.stime, axis=1)[mask].reshape(
            -1
        )

        # mi_score_context_touch = adjusted_mutual_info_score(contexts, discrete_touch)
        # mi_score_context_policy = adjusted_mutual_info_score(contexts, policies_ind)
        # mi_score_policy_touch = adjusted_mutual_info_score(policies_ind, discrete_touch)
        # mi_score_context_gripper = adjusted_mutual_info_score(contexts, gripper_ind)
        # mi_score_policy_gripper = adjusted_mutual_info_score(policies_ind, gripper_ind)

        res = {
            "mi_score_context_touch": mutual_info_score(contexts, discrete_touch),
            "mi_score_context_policy": mutual_info_score(contexts, policies_ind),
            "mi_score_policy_touch": mutual_info_score(policies_ind, discrete_touch),
            "mi_score_context_gripper": mutual_info_score(contexts, gripper_ind),
            "mi_score_policy_gripper": mutual_info_score(policies_ind, gripper_ind),
            "policies_inertia_norm": policies_inertia_norm,
            "gripper_inertia_norm": gripper_inertia_norm,
        }

        return res

    def action_outcome_step(
        self,
        episode,
        t,
        smcycles,
        agent,
        envs,
        states,
    ):
        # action-outcome step
        if (
            t >= self.params.drop_first_n_steps
            and t < self.params.drop_first_n_steps + self.params.action_steps
        ):
            state = smcycles[episode].noisy_step(envs[episode], agent, states[episode])
        else:
            state = smcycles[episode].step(envs[episode], agent, states[episode])

        return state

    def manage_end_of_episode(self, episode, t, controller, state, states):
        if self.is_object_out_of_taskspace(state):
            states[episode] = None
        else:
            states[episode] = state
            controller.model_data["batch_v"][episode, t - 1, :] = state[
                "VISUAL_SENSORS"
            ].ravel()
            effort = relative_effort(self.params, state.get("TOUCH_EFFORT"), state["JOINT_POSITIONS"])
            if effort is not None and np.any(np.asarray(state["TOUCH_SENSORS"]) > 0):
                previous = controller.model_data["batch_effort_s"][episode, t - 2] if t >= 2 else np.nan
                effort_s = smooth_effort(self.params.touch_overload_alpha, effort, previous)
                controller.model_data["batch_effort"][episode, t - 1] = effort
                controller.model_data["batch_effort_s"][episode, t - 1] = effort_s
            else:
                effort_s = effort
            controller.model_data["batch_ss"][episode, t - 1, :] = touch_input(self.params, state["TOUCH_SENSORS"], effort_s)
            controller.model_data["batch_p"][episode, t - 1, :] = state[
                "JOINT_POSITIONS"
            ][:5]

    def _prepare_episodes_for_batch(
        self,
        controller,
        contexts,
        params_ind,
        epoch_offset=0,
        render=None,
        plot_prefix=None,
        env_states=None,
        store_observations=False,
    ):
        """
        Prepare environments and initial states for a batch of episodes.

        This is a helper method that encapsulates the common episode preparation logic
        used in train, train_parasite, and evaluation_episodes.

        Args:
            controller: SMController instance with initialized model_data.
            contexts: Array of context values for each episode.
            params_ind: Array of object parameter indices for each episode.
            epoch_offset: Offset to add to seed for each episode.
            render: Render mode ('offline' or None).
            plot_prefix: Prefix for plot file paths.
            env_states: Optional list of environment states to restore.
            store_observations: Whether to store observations in the environment.

        Returns:
            tuple: (envs, states) - Lists of environments and initial states.
        """
        batch_size = len(contexts)
        envs = [None] * batch_size
        states = [None] * batch_size

        for episode in range(batch_size):
            if env_states is not None:
                seed = env_states[episode]["seed"]
            else:
                seed = self.seed + episode + epoch_offset

            env = SMEnv(
                seed,
                self.params,
                self.params.action_steps,
                store_observations=store_observations,
                rand_obj_params=self.obj_params_space[params_ind[episode]],
            )

            plot_path = None
            if plot_prefix is not None:
                plot_path = f"{plot_prefix}/episode_{episode}"

            states[episode] = env.reset(
                contexts[episode],
                plot=plot_path,
                render=render,
            )

            if env_states is not None:
                env.set_b2d_state(env_states[episode])

            envs[episode] = env
            state = states[episode]

            # Initialize controller model data for this episode
            self.episode_runner.initialize_episode_state(controller, episode, state)

        return envs, states

    def run_episodes(
        self,
        agent,
        controller,
        contexts,
        envs,
        states,
    ):
        batch_size = len(contexts)

        # fill all batches with zero policy with is used for first N steps
        controller.model_data["batch_a"][::] = 0

        cum_match = np.zeros((batch_size, self.params.stime), dtype=int)
        episode_len = np.zeros(batch_size, dtype=int)
        max_match = np.zeros((batch_size, self.params.stime))
        onset = np.zeros((batch_size, self.params.stime), dtype=bool)
        last_onset = np.full(batch_size, -1)
        policy_start = np.full(batch_size, -1)
        abs_max = np.zeros((batch_size, self.params.stime))
        matches = np.zeros((batch_size, self.params.stime), dtype=bool)
        policy_changed = np.zeros((batch_size, self.params.stime), dtype=bool)
        bsize = batch_size * self.params.action_steps
        match_inv = self.params.match_incr_inv
        if self.params.match_incr_inv_comp:
            # scaled by global competence: near the constant threshold until the agent is competent
            match_inv *= controller.getCompetenceGrid().mean()

        visual_activation = np.zeros((batch_size, self.params.stime))
        goal_activation = np.zeros((batch_size, self.params.stime))

        if self.params.saliency:
            controller.init_saliency(batch_size)

        # Main loop through time steps and episodes
        smcycles = [
            SensoryMotorCircle(self, self.params.action_steps, rng=controller.rng)
            for _ in range(batch_size)
        ]
        for t in range(1, self.params.stime + 1):
            if t < self.params.stime:
                for episode in range(batch_size):
                    # Do not update the episode if it has ended
                    if states[episode] is None:
                        continue
                    episode_len[episode] = t

                    # set correct policy
                    agent.updatePolicy(controller.model_data["batch_a"][episode, t, :])

                    # action-outcome step
                    state = self.action_outcome_step(
                        episode,
                        t,
                        smcycles,
                        agent,
                        envs,
                        states,
                    )

                    # End the episode if object moves too far away
                    self.manage_end_of_episode(
                        episode,
                        t,
                        controller,
                        state,
                        states,
                    )

            # Store states and decide action after each params.action_steps
            # interval
            if t % self.params.action_steps == 0 or t == self.params.stime:
                # get Representations for the last N = self.params.action_steps
                # steps
                t0 = t - self.params.action_steps
                sa = np.s_[:, t0:t, :]

                # Use representation sigma for building within-episode representations
                controller.updateParams(
                    self.params.representation_sigma, controller.curr_lr
                )

                # Compute state representations
                data_keys = [
                    "batch_v",
                    "batch_ss",
                    "batch_p",
                    "batch_a",
                    "batch_g",
                ]
                reshaped_data = [
                    controller.model_data[key][sa].reshape((bsize, -1))
                    for key in data_keys
                ]
                if self.params.saliency:
                    Rs, Rp = self.saliency_spread(controller, t0, t, batch_size)
                else:
                    Rs, Rp = controller.spread(reshaped_data)

                # Store representation in history
                result_keys_r = ["v_r", "ss_r", "p_r", "a_r"]
                result_keys_p = ["v_p", "ss_p", "p_p", "a_p", "g_p"]

                for i, key in enumerate(result_keys_r):
                    controller.model_data[key][sa].flat = Rs[i].flat

                for i, key in enumerate(result_keys_p):
                    controller.model_data[key][sa].flat = Rp[i].flat

                visual_activation[:, t0:t].flat = (
                    controller.stm_v.get_activation(reshaped_data[0]).sum(axis=-1).flat
                )

                # Do not update match during the initial empty steps
                if t <= self.params.drop_first_n_steps:
                    continue

                # calculate match value
                data = controller.model_data
                (
                    data["match_value"][:, t0:t],
                    data["match_value_per_mod"][sa],
                ) = controller.computeMatchSimple(
                    data["v_p"][sa],
                    data["ss_p"][sa],
                    data["p_p"][sa],
                    data["a_p"][sa],
                    data["g_p"][sa],
                    ss_contact=(
                        touch_grade(self.params, data["batch_ss"][sa])
                        if self.params.touch_grade
                        else np.linalg.norm(data["batch_ss"][sa], axis=-1) > 1e-6
                    ),
                )

                # update cumulative match only after the first policy was selected
                if (
                    t0
                    >= self.params.drop_first_n_steps + self.params.policy_selection_steps
                ):
                    for i in range(t0, t):
                        # When the policy changes, max_match is set to the current value
                        max_match[policy_changed[:, i], i:] = controller.model_data[
                            "match_value"
                        ][policy_changed[:, i], i, None]

                        # ####### Dataset Filtering
                        # Select time steps when match in internal representation of touch
                        # increases (touch onset event)
                        touch_mod = 1
                        mmask = (
                            controller.model_data["match_value_per_mod"][:, i, touch_mod]
                            > controller.model_data["match_value_per_mod"][
                                :, i - 1, touch_mod
                            ]
                            + self.params.touch_incr_th
                        )

                        # Select only timesteps where match increases *globally*
                        # over a certain threshold
                        m_now = controller.model_data["match_value"][:, i]
                        if match_inv > 0:
                            # threshold inversely proportional to the match at the event
                            with np.errstate(divide="ignore"):
                                incr_th = np.where(m_now > 0, np.maximum(self.params.match_incr_th, match_inv / m_now), np.inf)
                        else:
                            incr_th = self.params.match_incr_th
                        mmask[m_now - max_match[:, i] < incr_th] = 0

                        if self.params.credit_hold_steps > 0:
                            onset[:, i] = mmask
                            mmask = held_onsets(
                                onset,
                                controller.model_data["batch_ss"],
                                policy_changed,
                                i,
                                self.params.credit_hold_steps,
                            )

                        if self.params.gentle_bonus > 0:
                            first = mmask & (last_onset < 0)
                            last_onset[first] = i

                        max_match[mmask, i:] = controller.model_data["match_value"][
                            mmask, i, None
                        ]

                        if self.params.match_abs_bonus > 0:
                            m_i = controller.model_data["match_value"][:, i]
                            controller.maxmatch = max(controller.maxmatch or 0.0, float(m_i.max()))
                            b_i = near_record_match(self.params, m_i, controller.maxmatch)
                            reset = policy_changed[:, i]
                            abs_max[reset, i:] = b_i[reset, None]
                            abs_max[~reset, i:] = np.maximum(abs_max[~reset, i - 1 : i], b_i[~reset, None])

                        # ####### Competence - Option 1
                        # # use controller.model_data['match_value'] as it is

                        # ####### Competence - Option 2
                        # # use change event mask s computed in mmask
                        matches[:, i] = mmask

                        # Match is cumulated within a single policy and reset with
                        # policy change
                        event_weight = (
                            touch_grade(self.params, data["batch_ss"][:, i])
                            if self.params.touch_grade and self.params.touch_grade_events
                            else 1.0
                        )
                        cum_match[:, i] = (
                            cum_match[:, i - 1] * (1 - policy_changed[:, i])
                            + mmask * event_weight
                        )

                # Counts touch global increases up to threshold
                success_mask = cum_match[:, t - 1] >= self.params.cum_match_stop_th

                within_action_interval = (
                    t < self.params.stime
                    and t
                    >= self.params.drop_first_n_steps + self.params.policy_selection_steps
                )

                action_interval_onset = (
                    t < self.params.stime
                    and t
                    == self.params.drop_first_n_steps + self.params.policy_selection_steps
                )

                if within_action_interval:

                    if self.params.gentle_bonus > 0:
                        k = self.params.gentle_hold
                        success_mask = success_mask & (last_onset >= 0) & (t - 1 - last_onset >= k)
                        left, right = inner_faces(self.params)
                        for ep in np.where(success_mask)[0]:
                            i0 = last_onset[ep]
                            ss_end = controller.model_data["batch_ss"][ep, i0 + k, :]
                            both_faces = bool(ss_end[left].sum() > 0 and ss_end[right].sum() > 0)
                            mean_effort, bonus = gentle_bonus_value(
                                self.params, controller.model_data["batch_effort_s"][ep, i0 : i0 + k + 1], both_faces
                            )
                            controller.model_data["batch_gentle"][ep, t - 1] = [mean_effort, float(both_faces), bonus]
                            if bonus > 0:
                                controller.model_data["policy_extra"][ep, i0 + k] = bonus
                        last_onset[success_mask] = -1

                    # Set initial policy after warmup steps + action selection
                    # steps
                    if action_interval_onset:
                        success_mask[:] = 1

                    if self.params.policy_prune > 0:
                        for ep in np.where(success_mask)[0]:
                            if policy_start[ep] >= 0:
                                controller.model_data["policy_used"][ep, policy_start[ep] : t, :] = smcycles[ep].used_mask(
                                    self.params.policy_prune
                                )
                            smcycles[ep].reset_used()
                        policy_start[success_mask] = t

                    # Register every change of policy (including setting the
                    # initial one)
                    policy_changed[success_mask, t] = 1

                    data_slice = slice(t - self.params.policy_selection_steps, t)
                    v_pt = controller.model_data["v_p"][success_mask, data_slice, :]
                    v_rt = controller.model_data["v_r"][success_mask, data_slice, :]
                    ss_rt = controller.model_data["ss_r"][success_mask, data_slice, :]
                    p_rt = controller.model_data["p_r"][success_mask, data_slice, :]

                    goal_activation[success_mask, t:] = visual_activation[
                        success_mask,
                        t - self.params.policy_selection_steps : t,
                    ].mean(axis=1)[:, None]

                    # choose policy
                    chosen_policy_results = controller.choose_policy(
                        v_pt, v_rt, ss_rt, p_rt, goal_activation, t
                    )
                    if self.params.saliency:
                        controller.reset_saliency(success_mask)

                    (
                        goals_p,
                        goals,
                        policies,
                        competences,
                        lcompetences,
                        mean_policy_noise,
                    ) = chosen_policy_results

                    # fill successful batches with policies, goals, and
                    # competences (from the current timestep onward)
                    data = controller.model_data
                    data["batch_a"][success_mask, t:, :] = policies[:, None, :]
                    data["batch_g"][success_mask, t:, :] = goals[:, None, :]
                    data["batch_c"][success_mask, t:, :] = competences[:, None, :]
                    data["batch_log"][success_mask, t:, :] = lcompetences[:, None, :]
                    if controller.last_primitive is not None:
                        data["batch_prim"][success_mask, t:] = controller.last_primitive[:, None] + 1

        if self.params.match_abs_bonus > 0:
            max_match = max_match + self.params.match_abs_bonus * abs_max * (max_match > 0)

        if self.params.policy_prune > 0:
            for ep in np.where(policy_start >= 0)[0]:
                controller.model_data["policy_used"][ep, policy_start[ep] :, :] = smcycles[ep].used_mask(self.params.policy_prune)

        if self.params.gentle_bonus > 0:
            bonus = np.nan_to_num(controller.model_data["batch_gentle"][..., 2], nan=0.0)
            max_match = max_match + bonus * (max_match > 0)

        if getattr(self.params, "bilateral_lr_gain", 0.0) > 0:
            # an event is boosted when both inner finger faces touch within the next bilateral_window steps
            left, right = inner_faces(self.params)
            ss = controller.model_data["batch_ss"]
            both = np.minimum((ss[..., left] > 0).sum(-1), (ss[..., right] > 0).sum(-1)) >= self.params.touch_grade_ref
            c = np.concatenate([np.zeros((len(both), 1)), np.cumsum(both, axis=1)], axis=1)
            end = np.minimum(np.arange(both.shape[1]) + self.params.bilateral_window, both.shape[1])
            ahead = c[:, end] - c[:, : both.shape[1]] > 0
            step = getattr(self.params, "bilateral_lr_step", 0.0)
            if step > 0:
                gain, run = controller.model_data["event_gain"], np.zeros(len(both))
                for i in range(both.shape[1]):
                    bil = matches[:, i] & ahead[:, i]
                    run = np.where(bil, run + 1, np.where(matches[:, i], 0, run))
                    gain[bil, i] = np.minimum(self.params.bilateral_lr_cap, self.params.bilateral_lr_gain + step * (run[bil] - 1))
            else:
                controller.model_data["event_gain"][matches & ahead] = self.params.bilateral_lr_gain

        return (
            matches,
            max_match,
            cum_match,
            episode_len,
            policy_changed,
            goal_activation,
        )

    def saliency_spread(self, controller, t0, t, batch_size):
        md = controller.model_data
        stms = (controller.stm_v, controller.stm_ss, controller.stm_p, controller.stm_a)
        keys = ("batch_v", "batch_ss", "batch_p", "batch_a")
        pts = [[] for _ in range(4)]
        reps = [[] for _ in range(4)]
        for s_ in range(t0, t):
            xs = [md[k][:, s_, :] for k in keys]
            bu, cw, zs = controller.saliency_step(xs, md["batch_g"][:, s_, :])
            md["sal_bu"][:, s_] = bu
            md["sal_cw"][:, s_] = cw
            md["sal_store"][:, s_] = zs
            for m in range(4):
                p, r = controller.points_and_representations_from_winners(bu[:, m], stms[m])
                pts[m].append(p)
                reps[m].append(r)
        g_p, _ = controller.stm_a.get_point_and_representation(
            md["batch_g"][:, t0:t, :].reshape((batch_size * (t - t0), -1)),
            sigma=self.params.base_internal_sigma,
        )
        Rs = [np.stack(r, axis=1).reshape(batch_size * (t - t0), -1) for r in reps]
        Rp = [np.stack(p, axis=1).reshape(batch_size * (t - t0), -1) for p in pts]
        return Rs + [md["batch_g"][:, t0:t, :].reshape(batch_size * (t - t0), -1)], Rp + [g_p]

    def _execute_and_collect_episode_results(
        self,
        agent,
        controller,
        contexts,
        envs,
        states,
        render=None,
        suffix="",
        add_goal_suffix=False,
        env_states=None,
    ):
        """
        Execute episodes and collect results including trajectories.

        This method encapsulates the common logic for running episodes and
        collecting trajectory data used in evaluation_episodes.

        Args:
            agent: SMAgent instance.
            controller: SMController instance.
            contexts: Array of context values.
            envs: List of environments.
            states: List of initial states.
            render: Render mode.
            suffix: Suffix for output files.
            add_goal_suffix: Whether to add goal info to filenames.
            env_states: Optional environment states.

        Returns:
            tuple: (goal_counts, trajectories, policy_changed, policy_ended,
                   max_match, cum_match, episodes_len)
        """
        n_episodes = len(contexts)
        bsize = self.params.batch_size
        collected_res = defaultdict(list)
        controller_ = SMController(self.params, self.sm)
        self.initialize_model_data(controller_, n_episodes=n_episodes)

        for i in range(0, n_episodes, bsize):
            self.initialize_model_data(controller, n_episodes=bsize)
            res = self.run_episodes(
                agent,
                controller,
                contexts[i : (i + bsize)],
                envs[i : (i + bsize)],
                states[i : (i + bsize)],
            )
            for j, r in enumerate(res):
                collected_res[j].append(r)
            for key in [
                "batch_v",
                "batch_ss",
                "batch_effort",
                "batch_effort_s",
                "batch_gentle",
                "policy_extra",
                "event_gain",
                "batch_prim",
                "policy_used",
                "batch_p",
                "batch_a",
                "batch_c",
                "batch_log",
                "batch_g",
                "v_r",
                "ss_r",
                "p_r",
                "a_r",
                "v_p",
                "ss_p",
                "p_p",
                "a_p",
                "g_p",
                "match_value",
                "match_value_per_mod",
            ]:
                controller_.model_data[key][i : (i + bsize)] = controller.model_data[key]

        # Use the accumulated controller
        controller_out = controller_

        max_match = np.concatenate(collected_res[1])
        cum_match = np.concatenate(collected_res[2])
        episodes_len = np.concatenate(collected_res[3])
        policy_changed = np.concatenate(collected_res[4])

        goal_counts = defaultdict(int)
        for goal in controller_out.model_data["g_p"][policy_changed]:
            goal_counts[(int(goal[0]), int(goal[1]))] += 1

        all_trajectories = []
        for i in range(n_episodes):
            # only trajectory of the i-th episode from batch is collected
            postures = pd.DataFrame(controller_out.model_data["batch_p"][i, :, :])
            postures.columns = ["d1", "d2", "d3", "d4", "d5"]
            postures.loc[:, "index_"] = np.arange(postures.shape[0])
            ss_sensors = pd.DataFrame(controller_out.model_data["batch_ss"][i, :, : self.params.somatosensory_size])
            ss_sensors.columns = [f"s{x}" for x in range(self.params.somatosensory_size)]
            ss_sensors.loc[:, "index_"] = np.arange(ss_sensors.shape[0])
            trajectories = pd.merge(postures, ss_sensors, on="index_")
            if self.params.touch_overload > 0:
                trajectories["effort"] = controller_out.model_data["batch_effort"][i, :]
                trajectories["effort_s"] = np.nan_to_num(controller_out.model_data["batch_effort_s"][i, :], nan=0.0)
            if self.params.policy_primitives_file:
                trajectories["prim"] = controller_out.model_data["batch_prim"][i, :] - 1
            trajectories.drop("index_", axis=1, inplace=True)

            trajectories["prototype_x"] = controller_out.model_data["g_p"][i, :, 0]
            trajectories["prototype_y"] = controller_out.model_data["g_p"][i, :, 1]
            trajectories["visual_x"] = controller_out.model_data["v_p"][i, :, 0]
            trajectories["visual_y"] = controller_out.model_data["v_p"][i, :, 1]
            trajectories["touch_x"] = controller_out.model_data["ss_p"][i, :, 0]
            trajectories["touch_y"] = controller_out.model_data["ss_p"][i, :, 1]
            trajectories["proprio_x"] = controller_out.model_data["p_p"][i, :, 0]
            trajectories["proprio_y"] = controller_out.model_data["p_p"][i, :, 1]
            trajectories["match"] = controller_out.model_data["match_value"][i, :]
            trajectories["goal_id"] = np.cumsum(policy_changed[i]) - 1
            trajectories["tr_id"] = trajectories.goal_id + i * 100
            trajectories["episode_id"] = i
            trajectories["e_seed"] = envs[i].seed
            if env_states is not None:
                trajectories["state"] = [
                    tuple(
                        np.hstack(
                            [
                                env_states[i]["verts"].reshape(-1).round(5),
                                env_states[i]["pos"].reshape(-1).round(5),
                                env_states[i]["color"].reshape(-1).round(5),
                                [env_states[i]["context"]],
                                [np.round(env_states[i]["rot"], 5)],
                            ]
                        )
                    )
                    for x in trajectories.index
                ]

            trajectories["ts"] = (
                np.hstack(
                    list(
                        map(
                            np.cumsum,
                            np.split(
                                np.ones(self.params.stime),
                                np.argwhere(policy_changed[i])[:, 0],
                            ),
                        )
                    )
                )
                - 1
            )
            trajectories = trajectories.iloc[
                self.params.drop_first_n_steps + self.params.policy_selection_steps : -1
            ]

            # TMP: remove empty records (when episode ends prematurely). Should be
            # solved better in the future
            trajectories.drop(trajectories[trajectories["d1"] == 0].index, inplace=True)

            all_trajectories.append(trajectories)

        trajectories = pd.concat(all_trajectories)

        # Mark end of each policy
        policy_ended = np.zeros(policy_changed.shape, dtype=np.bool_)
        policy_ended[:, -1] = 1
        policy_ended[:, :-1] = policy_changed[:, 1:]
        # Initial policy change does not count
        policy_ended[
            :,
            self.params.drop_first_n_steps + self.params.policy_selection_steps - 1,
        ] = 0

        # Render episodes if requested
        if render is not None:
            for i in range(n_episodes):
                self.episode_runner.render_episode_results(
                    envs[i],
                    controller_out,
                    i,
                    episodes_len[i],
                    max_match,
                    cum_match,
                    self.sm.site_dir,
                )

                if add_goal_suffix:
                    first_g_p = controller_out.model_data["g_p"][
                        i,
                        self.params.drop_first_n_steps
                        + self.params.policy_selection_steps,
                    ]
                    shutil.copyfile(
                        f"{self.sm.site_dir}/episode_{i}{suffix}.gif",
                        f"{self.sm.site_dir}/episode_{i}{suffix}_"
                        f"{int(first_g_p[0])}_"
                        f"{int(first_g_p[1])}.gif",
                    )

        return (
            goal_counts,
            trajectories,
            policy_changed,
            policy_ended,
            max_match,
            cum_match,
            episodes_len,
            controller_out,
        )

    def train(self, time_limits):

        print(f">>> {self.epoch}")

        if self.epoch == 0:
            print("Training", flush=True)
        else:
            if self.epoch >= self.params.epochs - 1:
                raise TimeLimitsException

        env = self.env
        agent = self.agent
        logs = self.logs
        epoch = self.epoch
        epoch_start = time.perf_counter()

        self.initialize_model_data(self.controller)

        cum_match = None
        envs = [None] * self.params.batch_size
        states = [None] * self.params.batch_size

        # Store internal trajectories
        internal_trajectory_data = []

        while epoch < self.params.epochs:

            if epoch % self.params.epochs_to_test == 0 or epoch == self.params.epochs - 1:
                self.sm.update(epoch)

            self.reset_model_data(self.controller)

            total_time_elapsed = time.perf_counter() - self.start
            if total_time_elapsed >= time_limits:
                if self.epoch > 0:
                    raise TimeLimitsException

            print(f"{epoch:6d}", end=" ", flush=True)

            contexts, params_ind = self.batch_conditions(epoch)
            if getattr(self.params, "context_block_epochs", 0) and epoch % self.params.context_block_epochs == 0:
                print(f"[block cell size {contexts[0]} rot {params_ind[0]}]", end=" ", flush=True)

            # ----- prepare episodes
            for episode in range(self.params.batch_size):
                # Each environment in each epoch should have a different seed
                env = SMEnv(
                    self.seed + episode + epoch,
                    self.params,
                    self.params.action_steps,
                    rand_obj_params=self.train_obj_params(params_ind, epoch, episode),
                )

                states[episode] = env.reset(contexts[episode])
                envs[episode] = env
                state = states[episode]
                self.controller.model_data["batch_v"][episode, 0, :] = state[
                    "VISUAL_SENSORS"
                ].ravel()
                self.controller.model_data["batch_ss"][episode, 0, :] = touch_input(self.params, state["TOUCH_SENSORS"], state.get("TOUCH_EFFORT"))
                self.controller.model_data["batch_p"][episode, 0, :] = state[
                    "JOINT_POSITIONS"
                ][:5]

            (
                matches,
                max_match,
                cum_match,
                _,
                policy_changed,
                goal_activation,
            ) = self.run_episodes(
                agent,
                self.controller,
                contexts,
                envs,
                states,
            )

            # Episode success rate: in how many episodes policy ever changes
            # after the initial one?
            episode_success_rate = (policy_changed.sum(axis=1) >= 2).mean()
            print(f"success rate {episode_success_rate}")

            # How many timesteps involve touching the object?
            touch_freq = (self.controller.model_data["batch_ss"].sum(axis=-1) > 0).mean()

            # Mark end of each policy
            policy_ended = np.zeros(policy_changed.shape, dtype=bool)
            policy_ended[:, -1] = 1  # End of an episode automatically ends policy
            policy_ended[:, :-1] = policy_changed[:, 1:]
            # Initial policy change does not count
            policy_ended[
                :,
                self.params.drop_first_n_steps + self.params.policy_selection_steps - 1,
            ] = 0

            # # Calculate within-episode match increase
            # episode_match_inc_p, episode_match_inc_ss = (
            #     self.calc_match_inc_within_goal(
            #         policy_ended,
            #         self.controller,
            #     )
            # )
            #
            # (mi_score_context_touch,
            #  mi_score_context_policy,
            #  mi_score_policy_touch,
            #  mi_score_context_gripper,
            #  mi_score_policy_gripper
            # ) = self.calc_mi_metrics(contexts, params_ind,
            #                          self.controller,
            #                          policy_ended)

            # Local competences based on predictor
            comp_dict = self.controller.get_global_local_competence(
                self.controller.model_data["batch_c"]
            )
            global_competence = comp_dict["global_competence"]
            global_incompetence = comp_dict["global_incompetence"]
            local_incompetences = comp_dict["local_incompetence"]

            bsize = self.params.batch_size * self.params.stime
            local_incompetences = local_incompetences.reshape((bsize, -1))

            def modulate_param(base, limit, prop):
                return base + (limit - base) * prop

            self.controller.match_sigma = modulate_param(
                self.params.base_match_sigma,
                self.params.match_sigma,
                global_incompetence,
            )

            # No global modulation of LR and sigma
            # self.controller.curr_lr = modulate_param(
            #    self.params.base_lr,
            #    self.params.stm_lr,
            #    global_incompetence,
            # )
            self.controller.curr_sigma = modulate_param(
                self.params.base_internal_sigma,
                self.params.internal_sigma,
                global_incompetence,
            )

            # Local sigma is a vector of length batch_size * timesteps
            local_sigma = modulate_param(
                self.params.base_internal_sigma,
                self.params.internal_sigma,
                local_incompetences,
            )

            local_lr = modulate_param(
                self.params.base_lr,
                self.params.max_lr,
                local_incompetences,
            )
            if getattr(self.params, "lr_peak_c", 0) or getattr(self.params, "lr_log_a", 0):
                local_lr = lr_bump(local_incompetences, self.params)

            self.controller.updateParams(
                self.controller.curr_sigma, self.controller.curr_lr
            )

            print(f"sigma: {local_sigma.mean()} {self.params.internal_sigma} lr: {local_lr.mean()}")

            # ---- end of an epoch: controller update
            (update_items, update_episodes, curr_loss, mean_modulation) = (
                self.controller.update(
                    self.controller.model_data["batch_v"].reshape((bsize, -1)),
                    self.controller.model_data["batch_ss"].reshape((bsize, -1)),
                    self.controller.model_data["batch_p"].reshape((bsize, -1)),
                    self.controller.model_data["batch_a"].reshape((bsize, -1)),
                    self.controller.model_data["batch_g"].reshape((bsize, -1)),
                    self.controller.model_data["match_value"].reshape(-1),
                    matches.reshape(-1),
                    max_match.reshape(-1),
                    policy_changed.reshape(-1),
                    policy_ended.reshape(-1),
                    local_lr,
                    local_sigma,
                    match_per_mod=self.controller.model_data["match_value_per_mod"].reshape(-1, 4),
                    actuator=self.agent.grip_agent.grip,
                    **self.saliency_update_kwargs(self.controller),
                )
            )

            # Store trajectory data
            mvpm = self.controller.model_data["match_value_per_mod"].reshape(-1, 4)
            internal_trajectory_data.append(
                {
                    "epoch": [epoch] * self.params.batch_size * self.params.stime,
                    "episode": [
                        i
                        for i in range(self.params.batch_size)
                        for _ in range(self.params.stime)
                    ],
                    "context": [c for c in contexts for _ in range(self.params.stime)],
                    "params_index": [
                        i for i in params_ind for _ in range(self.params.stime)
                    ],
                    "timestep": list(range(self.params.stime)) * self.params.batch_size,
                    "v_p": self.controller.model_data["v_p"].reshape((-1, 2))[:, 0] * 10
                    + self.controller.model_data["v_p"].reshape((-1, 2))[:, 1],
                    "ss_p": self.controller.model_data["ss_p"].reshape((-1, 2))[:, 0] * 10
                    + self.controller.model_data["ss_p"].reshape((-1, 2))[:, 1],
                    "p_p": self.controller.model_data["p_p"].reshape((-1, 2))[:, 0] * 10
                    + self.controller.model_data["p_p"].reshape((-1, 2))[:, 1],
                    "a_p": self.controller.model_data["a_p"].reshape((-1, 2))[:, 0] * 10
                    + self.controller.model_data["a_p"].reshape((-1, 2))[:, 1],
                    "g_p": self.controller.model_data["g_p"].reshape((-1, 2))[:, 0] * 10
                    + self.controller.model_data["g_p"].reshape((-1, 2))[:, 1],
                    "match_value_v": mvpm[:, 0].copy(),
                    "match_value_ss": mvpm[:, 1].copy(),
                    "match_value_p": mvpm[:, 2].copy(),
                    "match_value_a": mvpm[:, 3].copy(),
                    "sensory_change": matches.reshape(-1).copy(),
                    **(
                        {"prim": self.controller.model_data["batch_prim"].reshape(-1) - 1}
                        if self.controller.primitives is not None
                        else {}
                    ),
                }
            )

            # ---- print
            c = np.outer(contexts, np.ones(self.params.stime)).ravel()
            items = [np.sum(update_episodes[c == k]) for k in range(1, 4)]
            items = "".join(
                list(
                    map(
                        lambda x: "{: 6d} {}".format(*x),
                        zip(items, ["f", "m", "c"]),
                    )
                )
            )

            print(f"{update_items:#7d} {items}", end=" ", flush=True)
            print(
                f"{self.controller.model_data['batch_ss'].sum():#10.2f}",
                end=" ",
                flush=True,
            )
            logs[epoch] = [
                self.controller.model_data["batch_log"][policy_ended].min(),
                self.controller.model_data["batch_log"][policy_ended].mean(),
                self.controller.model_data["batch_log"][policy_ended].max(),
            ]
            print(
                ("%8.7f " * 3)
                % (
                    self.controller.model_data["batch_log"][policy_ended].min(),
                    self.controller.model_data["batch_log"][policy_ended].mean(),
                    self.controller.model_data["batch_log"][policy_ended].max(),
                ),
                end="",
            )

            # Do not update statistics if there are no successful timesteps
            if matches.sum() > 0:
                print(f"  {np.mean(curr_loss):#8.7f}")
                if use_wandb:
                    wandb.log(
                        {
                            "min_comp": logs[epoch][0],
                            "mean_comp": logs[epoch][1],
                            "max_comp": logs[epoch][2],
                            "stm_loss": np.mean(curr_loss),
                            "stm_v_loss": curr_loss[0],
                            "stm_ss_loss": curr_loss[1],
                            "stm_p_loss": curr_loss[2],
                            "stm_a_loss": curr_loss[3],
                            "mean_sigma": local_sigma.mean(),
                            "mean_lr": local_lr.mean(),
                            "mean_cum_match": cum_match[policy_ended].mean()
                            / self.params.cum_match_stop_th,
                            "grid_comp_mean": global_competence,
                            "episode_success_rate": episode_success_rate,
                            "policy_weights_avg": np.abs(
                                self.controller.stm_a.get_weights()
                            ).mean(),
                            "policy_weights_norm": np.linalg.norm(
                                self.controller.stm_a.get_weights(), axis=-1
                            ).mean(),
                            "match_value_v": self.controller.model_data[
                                "match_value_per_mod"
                            ][matches, 0].mean(),
                            "match_value_ss": self.controller.model_data[
                                "match_value_per_mod"
                            ][matches, 1].mean(),
                            "match_value_p": self.controller.model_data[
                                "match_value_per_mod"
                            ][matches, 2].mean(),
                            "match_value_a": self.controller.model_data[
                                "match_value_per_mod"
                            ][matches, 3].mean(),
                            "goal_activation": goal_activation[policy_ended].mean(),
                            "goal_activation_blue": goal_activation[contexts == 1, :][
                                policy_ended[contexts == 1, :]
                            ].mean(),
                            "goal_activation_red": goal_activation[contexts == 2, :][
                                policy_ended[contexts == 2, :]
                            ].mean(),
                            "goal_activation_green": goal_activation[contexts == 3, :][
                                policy_ended[contexts == 3, :]
                            ].mean(),
                            "touch_freq": touch_freq,
                            **({"sal_shift": self.controller.sal_shift} if self.params.saliency else {}),
                        },
                        step=epoch,
                    )

            # diagnose
            if (epoch % self.params.epochs_to_test == 0) or epoch == (
                self.params.epochs - 1
            ):

                np.save(self.sm.epoch_dir / "main.dump", [self], allow_pickle=True)

                self.diagnose()

                time_elapsed = time.perf_counter() - epoch_start
                print("---- TIME: %10.4f" % time_elapsed, flush=True)
                epoch_start = time.perf_counter()

            epoch += 1
            self.epoch = epoch
            sys.stdout.flush()

        df_final = pd.concat(
            [pd.DataFrame.from_dict(d) for d in internal_trajectory_data],
            axis=0,
            ignore_index=True,
        )
        df_final.to_csv("internal_trajectory_data.csv")

    def train_parasite(self, time_limits):

        if self.epoch == 0:
            print("Training", flush=True)
        else:
            if self.epoch >= self.params.epochs - 1:
                raise TimeLimitsException

        env = self.env
        agent = self.agent
        controller = self.controller
        logs = self.logs
        epoch = self.epoch
        epoch_start = time.perf_counter()

        if not hasattr(self, "controller_par"):
            self.controller_par = self._build_parasite_controller()
            self.logs_par = np.zeros([self.params.epochs, 3])
        logs_par = self.logs_par

        self.initialize_model_data(self.controller)
        self.initialize_model_data(self.controller_par)

        cum_match = None
        envs = [None] * self.params.batch_size
        states = [None] * self.params.batch_size

        cum_match_par = None
        envs_par = [None] * self.params.batch_size
        states_par = [None] * self.params.batch_size

        # Store internal trajectories
        internal_trajectory_data = []
        internal_trajectory_data_par = []

        while epoch < self.params.epochs:

            snap = getattr(self.params, "snapshot_every", 0)
            snapshot = snap and epoch % snap == 0 and not (epoch % self.params.epochs_to_test == 0 or epoch == self.params.epochs - 1)
            if epoch % self.params.epochs_to_test == 0 or epoch == self.params.epochs - 1 or snapshot:
                self.sm.update(epoch)

            self.reset_model_data(self.controller)
            self.reset_model_data(self.controller_par)
            total_time_elapsed = time.perf_counter() - self.start
            if total_time_elapsed >= time_limits:
                if self.epoch > 0:
                    raise TimeLimitsException

            print(f"{epoch:6d}", end=" ", flush=True)

            contexts, params_ind = self.batch_conditions(epoch)
            if getattr(self.params, "context_block_epochs", 0) and epoch % self.params.context_block_epochs == 0:
                print(f"[block cell size {contexts[0]} rot {params_ind[0]}]", end=" ", flush=True)

            # ----- prepare episodes
            for episode in range(self.params.batch_size):
                # Each environment in each epoch should have a different seed
                env = SMEnv(
                    self.seed + episode + epoch,
                    self.params,
                    self.params.action_steps,
                    store_observations=True,
                    rand_obj_params=self.train_obj_params(params_ind, epoch, episode),
                )
                # env.b2d_env.prepare_world(contexts[episode])
                states[episode] = env.reset(contexts[episode])
                envs[episode] = env
                state = states[episode]
                self.controller.model_data["batch_v"][episode, 0, :] = state[
                    "VISUAL_SENSORS"
                ].ravel()
                self.controller.model_data["batch_ss"][episode, 0, :] = touch_input(self.params, state["TOUCH_SENSORS"], state.get("TOUCH_EFFORT"))
                self.controller.model_data["batch_p"][episode, 0, :] = state[
                    "JOINT_POSITIONS"
                ][:5]

            (
                matches,
                max_match,
                cum_match,
                _,
                policy_changed,
                goal_activation,
            ) = self.run_episodes(
                agent,
                self.controller,
                contexts,
                envs,
                states,
            )

            # ----- prepare episodes
            for episode in range(self.params.batch_size):
                # Each environment in each epoch should have a different seed
                env = SMEnvParasite(
                    self.seed + episode + epoch,
                    self.params,
                    envs[episode].stored_observations,
                    rand_obj_params=self.train_obj_params(params_ind, epoch, episode),
                )
                states_par[episode] = env.reset()
                envs_par[episode] = env
                state_par = states_par[episode]
                self.controller_par.model_data["batch_v"][episode, 0, :] = state_par[
                    "VISUAL_SENSORS"
                ].ravel()
                self.controller_par.model_data["batch_ss"][episode, 0, :] = touch_input(self.params, state_par["TOUCH_SENSORS"], state_par.get("TOUCH_EFFORT"))
                self.controller_par.model_data["batch_p"][episode, 0, :] = state_par[
                    "JOINT_POSITIONS"
                ][:5]

            (
                matches_par,
                max_match_par,
                cum_match_par,
                _,
                policy_changed_par,
                goal_activation_par,
            ) = self.run_episodes(
                agent,
                self.controller_par,
                contexts,
                envs_par,
                states_par,
            )

            # Episode success rate: in how many episodes policy ever changes?
            episode_success_rate = (policy_changed.sum(axis=1) >= 2).mean()
            episode_success_rate_par = (policy_changed_par.sum(axis=1) >= 2).mean()

            # How many timesteps involve touching the object?
            touch_freq = (self.controller.model_data["batch_ss"].sum(axis=-1) > 0).mean()
            touch_freq_par = (
                self.controller_par.model_data["batch_ss"].sum(axis=-1) > 0
            ).mean()

            # Mark end of each policy
            policy_ended = np.zeros(policy_changed.shape, dtype=bool)
            policy_ended[:, -1] = 1
            policy_ended[:, :-1] = policy_changed[:, 1:]
            # Initial policy change does not count
            policy_ended[
                :,
                self.params.drop_first_n_steps + self.params.policy_selection_steps - 1,
            ] = 0

            policy_ended_par = np.zeros(policy_changed_par.shape, dtype=bool)
            policy_ended_par[:, -1] = 1
            policy_ended_par[:, :-1] = policy_changed_par[:, 1:]
            # Initial policy change does not count
            policy_ended_par[
                :,
                self.params.drop_first_n_steps + self.params.policy_selection_steps - 1,
            ] = 0

            # # Calculate within-episode match increase
            # episode_match_inc_p, episode_match_inc_ss = (
            #     self.calc_match_inc_within_goal(
            #         policy_ended,
            #         self.controller,
            #     )
            # )
            # episode_match_inc_p_par, episode_match_inc_ss_par = (
            #     self.calc_match_inc_within_goal(
            #         policy_ended_par,
            #         self.controller_par,
            #     )
            # )
            #
            # (mi_score_context_touch,
            #  mi_score_context_policy,
            #  mi_score_policy_touch,
            #  mi_score_context_gripper,
            #  mi_score_policy_gripper,
            # ) = self.calc_mi_metrics(contexts, params_ind,
            #                          self.controller,
            #                          policy_ended)
            #
            # (mi_score_context_touch_par,
            #  mi_score_context_policy_par,
            #  mi_score_policy_touch_par,
            #  mi_score_context_gripper_par,
            #  mi_score_policy_gripper_par,
            # ) = self.calc_mi_metrics(contexts, params_ind,
            #                          self.controller_par,
            #                          policy_ended_par)

            # Local competences based on predictor
            comp_dict = self.controller.get_global_local_competence(
                self.controller.model_data["batch_c"]
            )
            global_competence = comp_dict["global_competence"]
            global_incompetence = comp_dict["global_incompetence"]
            local_incompetences = comp_dict["local_incompetence"]

            # Local competences based on predictor
            comp_dict = self.controller_par.get_global_local_competence(
                self.controller_par.model_data["batch_c"]
            )
            global_competence_par = comp_dict["global_competence"]
            global_incompetence_par = comp_dict["global_incompetence"]
            local_incompetences_par = comp_dict["local_incompetence"]

            bsize = self.params.batch_size * self.params.stime
            local_incompetences = local_incompetences.reshape((bsize, -1))
            local_incompetences_par = local_incompetences_par.reshape((bsize, -1))

            def modulate_param(base, limit, prop):
                return base + (limit - base) * prop

            self.controller.match_sigma = modulate_param(
                self.params.base_match_sigma,
                self.params.match_sigma,
                global_incompetence,
            )

            self.controller_par.match_sigma = modulate_param(
                self.params.base_match_sigma,
                self.params.match_sigma,
                global_incompetence_par,
            )

            # No global modulation of LR and sigma
            # controller.curr_lr = modulate_param(
            #    self.params.base_lr,
            #    self.params.stm_lr,
            #    global_incompetence,
            # )
            self.controller.curr_sigma = modulate_param(
                self.params.base_internal_sigma,
                self.params.internal_sigma,
                global_incompetence,
            )
            self.controller_par.curr_sigma = modulate_param(
                self.params.base_internal_sigma,
                self.params.internal_sigma,
                global_incompetence_par,
            )

            # Local sigma is a vector of length batch_size * timesteps
            local_sigma = modulate_param(
                self.params.base_internal_sigma,
                self.params.internal_sigma,
                local_incompetences,
            )
            local_lr = modulate_param(
                self.params.base_lr,
                self.params.max_lr,
                local_incompetences,
            )
            if getattr(self.params, "lr_peak_c", 0) or getattr(self.params, "lr_log_a", 0):
                local_lr = lr_bump(local_incompetences, self.params)
            self.controller.updateParams(
                self.controller.curr_sigma, self.controller.curr_lr
            )

            local_sigma_par = modulate_param(
                self.params.base_internal_sigma,
                self.params.internal_sigma,
                local_incompetences_par,
            )
            local_lr_par = modulate_param(
                self.params.base_lr,
                self.params.max_lr,
                local_incompetences_par,
            )
            if getattr(self.params, "lr_peak_c", 0) or getattr(self.params, "lr_log_a", 0):
                local_lr_par = lr_bump(local_incompetences_par, self.params)
            self.controller_par.updateParams(
                self.controller_par.curr_sigma, self.controller_par.curr_lr
            )

            print(f"sigma: {local_sigma.mean()} lr: {local_lr.mean()} lr_par: {local_lr_par.mean()}")

            # ---- end of an epoch: controller update
            (update_items, update_episodes, curr_loss, mean_modulation) = (
                controller.update(
                    self.controller.model_data["batch_v"].reshape((bsize, -1)),
                    self.controller.model_data["batch_ss"].reshape((bsize, -1)),
                    self.controller.model_data["batch_p"].reshape((bsize, -1)),
                    self.controller.model_data["batch_a"].reshape((bsize, -1)),
                    self.controller.model_data["batch_g"].reshape((bsize, -1)),
                    self.controller.model_data["match_value"].reshape(-1),
                    matches.reshape(-1),
                    max_match.reshape(-1),
                    policy_changed.reshape(-1),
                    policy_ended.reshape(-1),
                    local_lr,
                    local_sigma,
                    match_per_mod=self.controller.model_data["match_value_per_mod"].reshape(-1, 4),
                    actuator=self.agent.grip_agent.grip,
                    **self.saliency_update_kwargs(self.controller),
                )
            )

            (
                update_items_par,
                update_episodes_par,
                curr_loss_par,
                mean_modulation_par,
            ) = self.controller_par.update(
                self.controller_par.model_data["batch_v"].reshape((bsize, -1)),
                self.controller_par.model_data["batch_ss"].reshape((bsize, -1)),
                self.controller_par.model_data["batch_p"].reshape((bsize, -1)),
                self.controller_par.model_data["batch_a"].reshape((bsize, -1)),
                self.controller_par.model_data["batch_g"].reshape((bsize, -1)),
                self.controller_par.model_data["match_value"].reshape(-1),
                matches_par.reshape(-1),
                max_match_par.reshape(-1),
                policy_changed_par.reshape(-1),
                policy_ended_par.reshape(-1),
                local_lr_par,
                local_sigma_par,
                match_per_mod=self.controller_par.model_data["match_value_per_mod"].reshape(-1, 4),
                actuator=self.agent.grip_agent.grip,
                **self.saliency_update_kwargs(self.controller_par),
            )

            # Store trajectory data
            mvpm = self.controller.model_data["match_value_per_mod"].reshape(-1, 4)
            internal_trajectory_data.append(
                {
                    "epoch": [epoch] * self.params.batch_size * self.params.stime,
                    "episode": [
                        i
                        for i in range(self.params.batch_size)
                        for _ in range(self.params.stime)
                    ],
                    "context": [c for c in contexts for _ in range(self.params.stime)],
                    "timestep": list(range(self.params.stime)) * self.params.batch_size,
                    "v_p": self.controller.model_data["v_p"].reshape((-1, 2))[:, 0] * 10
                    + self.controller.model_data["v_p"].reshape((-1, 2))[:, 1],
                    "ss_p": self.controller.model_data["ss_p"].reshape((-1, 2))[:, 0] * 10
                    + self.controller.model_data["ss_p"].reshape((-1, 2))[:, 1],
                    "p_p": self.controller.model_data["p_p"].reshape((-1, 2))[:, 0] * 10
                    + self.controller.model_data["p_p"].reshape((-1, 2))[:, 1],
                    "a_p": self.controller.model_data["a_p"].reshape((-1, 2))[:, 0] * 10
                    + self.controller.model_data["a_p"].reshape((-1, 2))[:, 1],
                    "g_p": self.controller.model_data["g_p"].reshape((-1, 2))[:, 0] * 10
                    + self.controller.model_data["g_p"].reshape((-1, 2))[:, 1],
                    "match_value_v": mvpm[:, 0].copy(),
                    "match_value_ss": mvpm[:, 1].copy(),
                    "match_value_p": mvpm[:, 2].copy(),
                    "match_value_a": mvpm[:, 3].copy(),
                    "sensory_change": matches.reshape(-1).copy(),
                    **(
                        {"prim": self.controller.model_data["batch_prim"].reshape(-1) - 1}
                        if self.controller.primitives is not None
                        else {}
                    ),
                }
            )

            # Store trajectory data
            mvpm_par = self.controller_par.model_data["match_value_per_mod"].reshape(
                -1, 4
            )
            internal_trajectory_data_par.append(
                {
                    "epoch": [epoch] * self.params.batch_size * self.params.stime,
                    "episode": [
                        i
                        for i in range(self.params.batch_size)
                        for _ in range(self.params.stime)
                    ],
                    "context": [c for c in contexts for _ in range(self.params.stime)],
                    "timestep": list(range(self.params.stime)) * self.params.batch_size,
                    "v_p": self.controller_par.model_data["v_p"].reshape((-1, 2))[:, 0]
                    * 10
                    + self.controller_par.model_data["v_p"].reshape((-1, 2))[:, 1],
                    "ss_p": self.controller_par.model_data["ss_p"].reshape((-1, 2))[:, 0]
                    * 10
                    + self.controller_par.model_data["ss_p"].reshape((-1, 2))[:, 1],
                    "p_p": self.controller_par.model_data["p_p"].reshape((-1, 2))[:, 0]
                    * 10
                    + self.controller_par.model_data["p_p"].reshape((-1, 2))[:, 1],
                    "a_p": self.controller_par.model_data["a_p"].reshape((-1, 2))[:, 0]
                    * 10
                    + self.controller_par.model_data["a_p"].reshape((-1, 2))[:, 1],
                    "g_p": self.controller_par.model_data["g_p"].reshape((-1, 2))[:, 0]
                    * 10
                    + self.controller_par.model_data["g_p"].reshape((-1, 2))[:, 1],
                    "match_value_v": mvpm_par[:, 0].copy(),
                    "match_value_ss": mvpm_par[:, 1].copy(),
                    "match_value_p": mvpm_par[:, 2].copy(),
                    "match_value_a": mvpm_par[:, 3].copy(),
                    "sensory_change": matches_par.reshape(-1).copy(),
                    **(
                        {"prim": self.controller_par.model_data["batch_prim"].reshape(-1) - 1}
                        if self.controller_par.primitives is not None
                        else {}
                    ),
                }
            )

            # ---- print
            c = np.outer(contexts, np.ones(self.params.stime)).ravel()
            items = [np.sum(update_episodes[c == k]) for k in range(1, 4)]
            items = "".join(
                list(
                    map(
                        lambda x: "{: 6d} {}".format(*x),
                        zip(items, ["f", "m", "c"]),
                    )
                )
            )

            print(f"{update_items:#7d} {items}", end=" ", flush=True)
            print(
                f"{self.controller.model_data['batch_ss'].sum():#10.2f}",
                end=" ",
                flush=True,
            )
            logs[epoch] = [
                self.controller.model_data["batch_log"][policy_ended].min(),
                self.controller.model_data["batch_log"][policy_ended].mean(),
                self.controller.model_data["batch_log"][policy_ended].max(),
            ]
            logs_par[epoch] = [
                self.controller_par.model_data["batch_log"][policy_ended_par].min(),
                self.controller_par.model_data["batch_log"][policy_ended_par].mean(),
                self.controller_par.model_data["batch_log"][policy_ended_par].max(),
            ]

            print(
                ("%8.7f " * 3)
                % (
                    self.controller.model_data["batch_log"][policy_ended].min(),
                    self.controller.model_data["batch_log"][policy_ended].mean(),
                    self.controller.model_data["batch_log"][policy_ended].max(),
                ),
                end="",
            )

            # Do not update statistics if there are no successful timesteps
            if matches.sum() > 0:
                print(f"  {np.mean(curr_loss):#8.7f}")
                if use_wandb:
                    wandb.log(
                        {
                            "min_comp": logs[epoch][0],
                            "mean_comp": logs[epoch][1],
                            "max_comp": logs[epoch][2],
                            "stm_loss": np.mean(curr_loss),
                            "stm_v_loss": curr_loss[0],
                            "stm_ss_loss": curr_loss[1],
                            "stm_p_loss": curr_loss[2],
                            "stm_a_loss": curr_loss[3],
                            "mean_sigma": local_sigma.mean(),
                            "mean_lr": local_lr.mean(),
                            "mean_cum_match": cum_match[policy_ended].mean()
                            / self.params.cum_match_stop_th,
                            "grid_comp_mean": global_competence,
                            "episode_success_rate": episode_success_rate,
                            "policy_weights_avg": np.abs(
                                controller.stm_a.get_weights()
                            ).mean(),
                            "policy_weights_norm": np.linalg.norm(
                                controller.stm_a.get_weights(), axis=-1
                            ).mean(),
                            "match_value_v": self.controller.model_data[
                                "match_value_per_mod"
                            ][matches, 0].mean(),
                            "match_value_ss": self.controller.model_data[
                                "match_value_per_mod"
                            ][matches, 1].mean(),
                            "match_value_p": self.controller.model_data[
                                "match_value_per_mod"
                            ][matches, 2].mean(),
                            "match_value_a": self.controller.model_data[
                                "match_value_per_mod"
                            ][matches, 3].mean(),
                            "touch_freq": touch_freq,
                            **({"sal_shift": self.controller.sal_shift} if self.params.saliency else {}),
                            "goal_activation": goal_activation[policy_ended].mean(),
                            "goal_activation_blue": goal_activation[contexts == 1, :][
                                policy_ended[contexts == 1, :]
                            ].mean(),
                            "goal_activation_red": goal_activation[contexts == 2, :][
                                policy_ended[contexts == 2, :]
                            ].mean(),
                            "goal_activation_green": goal_activation[contexts == 3, :][
                                policy_ended[contexts == 3, :]
                            ].mean(),
                        },
                        step=epoch,
                    )

            # Do not update statistics if there are no successful timesteps
            if matches_par.sum() > 0:
                if use_wandb:
                    wandb.log(
                        {
                            "min_comp_par": logs_par[epoch][0],
                            "mean_comp_par": logs_par[epoch][1],
                            "max_comp_par": logs_par[epoch][2],
                            "stm_loss_par": np.mean(curr_loss_par),
                            "stm_v_loss_par": curr_loss_par[0],
                            "stm_ss_loss_par": curr_loss_par[1],
                            "stm_p_loss_par": curr_loss_par[2],
                            "stm_a_loss_par": curr_loss_par[3],
                            "mean_sigma_par": local_sigma_par.mean(),
                            "mean_lr_par": local_lr_par.mean(),
                            "mean_cum_match_par": cum_match_par[policy_ended_par].mean()
                            / self.params.cum_match_stop_th,
                            "grid_comp_mean_par": global_competence_par,
                            "episode_success_rate_par": episode_success_rate_par,
                            "policy_weights_norm_par": np.linalg.norm(
                                self.controller_par.stm_a.get_weights(),
                                axis=-1,
                            ).mean(),
                            "match_value_v_par": self.controller_par.model_data[
                                "match_value_per_mod"
                            ][matches_par, 0].mean(),
                            "match_value_ss_par": self.controller_par.model_data[
                                "match_value_per_mod"
                            ][matches_par, 1].mean(),
                            "match_value_p_par": self.controller_par.model_data[
                                "match_value_per_mod"
                            ][matches_par, 2].mean(),
                            "match_value_a_par": self.controller_par.model_data[
                                "match_value_per_mod"
                            ][matches_par, 3].mean(),
                            "goal_activation_par": goal_activation_par[
                                policy_ended_par
                            ].mean(),
                            "goal_activation_blue_par": goal_activation_par[
                                contexts == 1, :
                            ][policy_ended_par[contexts == 1, :]].mean(),
                            "goal_activation_red_par": goal_activation_par[
                                contexts == 2, :
                            ][policy_ended_par[contexts == 2, :]].mean(),
                            "goal_activation_green_par": goal_activation_par[
                                contexts == 3, :
                            ][policy_ended_par[contexts == 3, :]].mean(),
                            "touch_freq_par": touch_freq_par,
                        },
                        step=epoch,
                    )

            if snapshot:
                np.save(self.sm.epoch_dir / "main.dump", [self], allow_pickle=True)
                self.controller.save(epoch)
                self.controller_par.save(epoch, tag="parasite")

            # PARASITE EVALUATION
            if (epoch % self.params.epochs_to_test == 0) or epoch == (
                self.params.epochs - 1
            ):

                self.diagnose()
                self.diagnose(
                    controller=self.controller_par,
                    suffix="_par",
                    tag="parasite",
                    logs=logs_par,
                )

                time_elapsed = time.perf_counter() - epoch_start
                print("---- TIME: %10.4f" % time_elapsed, flush=True)
                epoch_start = time.perf_counter()

            epoch += 1
            self.epoch = epoch
            sys.stdout.flush()

        df_final = pd.concat(
            [pd.DataFrame.from_dict(d) for d in internal_trajectory_data],
            axis=0,
            ignore_index=True,
        )
        df_final.to_csv("internal_trajectory_data.csv")

        df_final_par = pd.concat(
            [pd.DataFrame.from_dict(d) for d in internal_trajectory_data_par],
            axis=0,
            ignore_index=True,
        )
        df_final_par.to_csv("internal_trajectory_data_parasite.csv")

    def diagnose(self, controller=None, suffix=None, tag=None, logs=None):

        np.save(self.sm.epoch_dir / "main.dump", [self], allow_pickle=True)

        controller = controller or self.controller
        suffix = suffix or ""
        logs = self.logs if logs is None else logs
        epoch = self.epoch
        tag_suffix = f"-{tag}" if tag else ""

        data = {}
        data["match_value"] = controller.model_data["match_value"]
        data["match_value_per_mod"] = controller.model_data["match_value_per_mod"]
        data["v_r"] = controller.model_data["v_r"]
        data["ss_r"] = controller.model_data["ss_r"]
        data["p_r"] = controller.model_data["p_r"]
        data["a_r"] = controller.model_data["a_r"]
        data["v"] = controller.model_data["batch_v"]
        data["ss"] = controller.model_data["batch_ss"]
        data["p"] = controller.model_data["batch_p"]
        data["a"] = controller.model_data["batch_a"]

        controller.save(epoch, tag=tag)

        np.save(self.sm.epoch_dir / f"data{suffix}", [data])
        np.save(self.sm.site_dir / f"log{suffix}", logs[: epoch + 1])
        np.save(self.sm.epoch_dir / f"log{suffix}", logs[: epoch + 1])

        print("----> Evaluation tests  ...", flush=True)
        gc, tr = self.evaluation_episodes(
            epoch=epoch,
            n_episodes=self.params.tests,
            render=None,
            save_stats=True,
            suffix=suffix,
            orig_controller=controller,
        )

        tr.to_csv(self.sm.epoch_dir / f"trajectories{suffix}.csv")

        if self.params.early_measures:
            print("----> Early-posture measures  ...", flush=True)
            try:
                measures = early_measures(self, controller, self.params.early_steps, self.params.tests)
                if self.params.use_wandb:
                    wandb.log({f"eval_{k}{suffix}": float(v) for k, v in measures.items()}, step=epoch)
            except Exception:
                traceback.print_exc()

        if self.params.cti_measures:
            print("----> Cell Transfer Index  ...", flush=True)
            noise = self.params.motor_noise
            try:
                self.params.motor_noise = 0.0
                cti = perturbed_cti(self, controller, epoch, CTI_KINDS, 1, np.random.default_rng(0), n_perm=0)
                metrics = cti_metrics(cti)
                if self.params.use_wandb:
                    wandb.log({f"eval_{k}{suffix}": float(v) for k, v in metrics.items()}, step=epoch)
            except Exception:
                traceback.print_exc()
            finally:
                self.params.motor_noise = noise

        print("----> Map renderings  ...", flush=True)
        weights_file = self.sm.site_dir / f"weights{tag_suffix}.npy"
        self.gm.log(wfile=self.sm.site_dir / f"log{suffix}.npy", png_suffix=suffix)
        self.gm.visual_map(wfile=weights_file, png_suffix=suffix)
        self.gm.comp_map(
            wfile=self.sm.site_dir / f"comp_grid{tag_suffix}.npy", png_suffix=suffix
        )
        self.gm.somatosensory_map(wfile=weights_file, png_suffix=suffix)
        self.gm.proprio_map(wfile=weights_file, png_suffix=suffix)

        if use_wandb:
            log_data = {
                f"visual_map{suffix}": wandb.Image(
                    self.sm.site_dir / f"visual_map{suffix}.png"
                ),
                f"comp_map{suffix}": wandb.Image(
                    self.sm.site_dir / f"comp_map{suffix}.png"
                ),
                f"ssensory_map{suffix}": wandb.Image(
                    self.sm.site_dir / f"ssensory_map{suffix}.png"
                ),
                f"proprio_map{suffix}": wandb.Image(
                    self.sm.site_dir / f"proprio_map{suffix}.png"
                ),
            }
            wandb.log(log_data, step=epoch)

        # Render demos
        if self.plots:
            print("----> Demo renderings ...", end=" ", flush=True)
            self.evaluation_episodes(
                epoch=epoch,
                n_episodes=self.params.tests,
                render="offline",
                suffix="_demo" + suffix,
                save_stats=False,
                orig_controller=controller,
            )

    def run_single_episode(
        self,
        episode_index,
        controller=None,
        render=None,
        output_path=None,
        seed_offset=0,
        zero_noise=True,
        render_params=None,
    ):
        """
        Run and optionally render a single episode based on the episode dataset index.

        This method provides a unified interface for executing a single episode
        that can be used for demos, evaluation, or debugging.

        Args:
            episode_index: Index into the episode dataset (0 to len(episode_dataset)-1).
            controller: Optional SMController to use. If None, uses self.controller.
            render: Render mode ('offline' or None).
            output_path: Path for saving rendered output.
            seed_offset: Additional offset to add to the seed for variation.
            zero_noise: Whether to disable policy noise (default True for evaluation).

        Returns:
            dict: Results containing:
                - 'matches': Match array
                - 'max_match': Maximum match values
                - 'cum_match': Cumulative match values
                - 'episode_len': Episode length
                - 'policy_changed': Policy change indicators
                - 'goal_activation': Goal activation values
                - 'controller': The controller used (with model_data populated)
                - 'env': The environment instance
                - 'config': Episode configuration from dataset
        """
        # Get episode configuration from dataset
        config = self.get_episode_config(episode_index)
        obj_params = self.get_obj_params_for_episode(episode_index)
        context = config["context"]
        print(obj_params)

        # Setup controller
        if controller is None:
            ctrl = SMController(self.params, self.sm)
            ctrl.__setstate__(self.controller.__getstate__())
        else:
            ctrl = SMController(self.params, self.sm)
            ctrl.__setstate__(controller.__getstate__())

        # Initialize model data for single episode
        self.initialize_model_data(ctrl, n_episodes=1)

        # Disable policy noise if requested
        if zero_noise:
            ctrl.base_policy_noise = 0.0
            ctrl.max_policy_noise = 0.0

        # Prepare environment
        seed = self.seed + episode_index + seed_offset
        env, state = self.episode_runner.prepare_environment(
            episode_index=0,
            seed=seed,
            obj_params=obj_params,
            render_params=render_params,
            context=context,
            render=render,
            plot_path=output_path,
        )

        # Initialize controller state
        self.episode_runner.initialize_episode_state(ctrl, 0, state)

        # Run the episode
        envs = [env]
        states = [state]
        contexts = [context]

        (
            matches,
            max_match,
            cum_match,
            episode_len,
            policy_changed,
            goal_activation,
        ) = self.run_episodes(
            self.agent,
            ctrl,
            contexts,
            envs,
            states,
        )

        # Render if requested
        if render is not None:
            self.episode_runner.render_episode_results(
                env,
                ctrl,
                0,
                episode_len[0],
                max_match,
                cum_match,
                self.sm.site_dir,
            )

        return {
            "matches": matches,
            "max_match": max_match,
            "cum_match": cum_match,
            "episode_len": episode_len,
            "policy_changed": policy_changed,
            "goal_activation": goal_activation,
            "controller": ctrl,
            "env": env,
            "config": config,
        }

    def evaluation_episodes(
        self,
        orig_controller=None,
        epoch=0,
        suffix="",
        render=None,
        env_states=None,
        save_stats=True,
        add_goal_suffix=False,
        n_episodes=None,
        zero_noise=True,
        e_seed=None,
        render_path=None,
    ):

        print(f"------> {suffix}")

        n_episodes = n_episodes or self.params.evaluation_episodes
        agent = self.agent
        controller = SMController(
            self.params,
            self.sm,
        )
        if orig_controller is None:
            controller.__setstate__(self.controller.__getstate__())
        else:
            controller.__setstate__(orig_controller.__getstate__())

        self.initialize_model_data(controller, n_episodes)

        if env_states is not None:
            n_episodes = len(env_states)

            gen = cycle(
                chain.from_iterable(
                    repeat(x, 3) for x in range(len(self.obj_params_space))
                )
            )
            params_ind = np.array([next(gen) for _ in range(n_episodes)])

            contexts = np.array([s["context"] for s in env_states])
            seeds = np.array([s["seed"] for s in env_states])
        else:
            contexts = np.zeros(n_episodes)
            params_ind = np.zeros(n_episodes)

        envs = [None] * n_episodes
        states = [None] * n_episodes

        # ----- prepare episodes using the encapsulated method
        for episode in range(n_episodes):

            if env_states is not None:
                seed = seeds[episode]
                context = contexts[episode]
                obj_params = self.obj_params_space[params_ind[episode]]
            else:
                seed = self.seed if e_seed is None else e_seed

                db_episode = episode % len(self.episode_dataset)

                config = self.get_episode_config(db_episode)
                obj_param_index = config["obj_param_index"]
                context = config["context"]
                obj_params = self.get_obj_params_for_episode(db_episode)
                contexts[episode] = context
                params_ind[episode] = obj_param_index

            plot_path = (
                f"{render_path or self.sm.site_dir}/episode_{episode}{suffix}"
                if render is not None
                else None
            )

            env, state = self.episode_runner.prepare_environment(
                episode_index=episode,
                seed=seed,
                obj_params=obj_params,
                context=context,
                render=render,
                plot_path=plot_path,
            )
            env.seed = seed

            if env_states is not None:
                env.set_b2d_state(env_states[episode])

            envs[episode] = env
            states[episode] = state

            # Initialize controller model data
            self.episode_runner.initialize_episode_state(controller, episode, state)

        # Notice: For some reason without noise eval results are much worse
        # than with normal noise.
        if zero_noise:
            # Do not introduce noise to policy search
            controller.base_policy_noise = 0.0
            controller.max_policy_noise = 0.0

        print("Evaluation episodes")

        # Execute and collect results using the encapsulated method
        (
            goal_counts,
            trajectories,
            policy_changed,
            policy_ended,
            max_match,
            cum_match,
            episodes_len,
            controller_out,
        ) = self._execute_and_collect_episode_results(
            agent,
            controller,
            contexts,
            envs,
            states,
            render=render,
            suffix=suffix,
            add_goal_suffix=add_goal_suffix,
            env_states=env_states,
        )

        # Episode success rate: in how many episodes policy ever changes?
        episode_success_rate = (policy_changed.sum(axis=1) >= 2).mean()
        print(f"eval success rate {episode_success_rate}")

        # How many timesteps involve touching the object?
        touch_freq = (controller_out.model_data["batch_ss"].sum(axis=-1) > 0).mean()

        episode_match_inc_p, episode_match_inc_ss = self.calc_match_inc_within_goal(
            policy_ended, controller_out
        )

        mi_metrics = self.calc_mi_metrics(
            contexts, params_ind, controller_out, policy_ended
        )
        grasp_metrics = self.calc_grasp_metrics(contexts, controller_out)

        if self.params.use_wandb:
            log_data = {}
            if save_stats:
                log_data = {
                    f"eval_mean_comp{suffix}": controller_out.model_data["batch_log"][
                        policy_ended
                    ].mean(),
                    f"eval_mean_cum_match{suffix}": cum_match[policy_ended].mean()
                    / self.params.cum_match_stop_th,
                    f"eval_episode_success_rate{suffix}": episode_success_rate,
                    f"eval_episode_match_inc_ss{suffix}": episode_match_inc_ss,
                    f"eval_episode_match_inc_p{suffix}": episode_match_inc_p,
                    f"eval_episode_match_inc{suffix}": (
                        episode_match_inc_ss + episode_match_inc_p
                    )
                    / 2,
                    f"eval_touch_freq{suffix}": touch_freq,
                }
                for key, val in mi_metrics.items():
                    log_data[f"{key}{suffix}"] = val
                for key, val in grasp_metrics.items():
                    log_data[f"eval_{key}{suffix}"] = val
            for f in glob.glob(f"{self.sm.site_dir}/episode_*{suffix}*.gif"):
                log_data[Path(f).stem] = wandb.Image(f)
            wandb.log(log_data, step=epoch)

        return goal_counts, trajectories

    def monte_carlo_episode_search(self, controller=None):
        n_trials = self.params.demo_episodes_max_trials
        agent = self.agent

        if controller is None:
            controller = SMController(self.params, self.sm)
            controller.__setstate__(self.controller.__getstate__())
        else:
            copied = SMController(self.params, self.sm)
            copied.__setstate__(controller.__getstate__())
            controller = copied

        controller.curr_sigma = 0.1

        self.initialize_model_data(controller, 1)

        goals_env_states = defaultdict(list)

        def choose_unique_policy(self, v_rt, ss_rt, p_rt, goal_activation, t):
            ret_val = self.choose_policy_(v_rt, ss_rt, p_rt, goal_activation, t)
            if ret_val[0].shape[0] < 1:
                return ret_val

            goal_p = (int(ret_val[0][0, 0]), int(ret_val[0][0, 1]))
            # Count frequency of individual goals
            goals_env_states[goal_p].append(init_b2d_state)
            raise RepeatedGoalPrototypeException(f"Goal prototype {goal_p}")

        controller.choose_policy_ = controller.choose_policy
        controller.choose_policy = types.MethodType(choose_unique_policy, controller)

        for i in range(n_trials):
            print(f"montecarlo_trial ---- {i: 4d}/{n_trials} ----")
            context = (i % 3) + 1
            seed = self.seed + i
            env = SMEnv(
                seed,
                self.params,
                self.params.action_steps,
                rand_obj_params=self.random_obj_params,
            )
            env.b2d_env.renderer_fig_size = (8, 8)
            env.b2d_env.prepare_world(context)
            state = env.reset(context)
            init_b2d_state = env.get_b2d_state()
            init_b2d_state["context"] = context
            init_b2d_state["seed"] = seed

            envs = [env]
            states = [state]
            contexts = [context]

            controller.model_data["batch_v"][0, 0, :] = state["VISUAL_SENSORS"].ravel()
            controller.model_data["batch_ss"][0, 0, :] = touch_input(self.params, state["TOUCH_SENSORS"], state.get("TOUCH_EFFORT"))
            controller.model_data["batch_p"][0, 0, :] = state["JOINT_POSITIONS"][:5]

            # Use minimal sigma for building internal representations
            controller.updateParams(self.params.base_internal_sigma, controller.curr_lr)

            # get Representations for initial states
            Rs, Rp = controller.spread(
                [
                    controller.model_data["batch_v"][:, 0, :],
                    controller.model_data["batch_ss"][:, 0, :],
                    controller.model_data["batch_p"][:, 0, :],
                    controller.model_data["batch_a"][:, 0, :],
                    controller.model_data["batch_g"][:, 0, :],
                ]
            )
            (
                controller.model_data["v_r"][:, 0, :],
                controller.model_data["ss_r"][:, 0, :],
                controller.model_data["p_r"][:, 0, :],
                controller.model_data["a_r"][:, 0, :],
                _,
            ) = Rs
            (
                controller.model_data["v_p"][:, 0, :],
                controller.model_data["ss_p"][:, 0, :],
                controller.model_data["p_p"][:, 0, :],
                controller.model_data["a_p"][:, 0, :],
                controller.model_data["g_p"][:, 0, :],
            ) = Rp

            # Do not introduce noise to policy search
            controller.base_policy_noise = 0.0
            controller.max_policy_noise = 0.0

            try:
                (
                    matches,
                    max_match,
                    cum_match,
                    episodes_len,
                    visual_goal_changed,
                    goal_activation,
                ) = self.run_episodes(
                    agent,
                    controller,
                    contexts,
                    envs,
                    states,
                )
            except RepeatedGoalPrototypeException as e:
                print(e)
                continue

            # Reset policy noise
            controller.base_policy_noise = self.params.base_policy_noise
            controller.max_policy_noise = self.params.max_policy_noise

        controller.choose_policy = controller.choose_policy_

        return goals_env_states

    def demo_episodes(self, epoch=0, render=None):
        self.gm.update_weight_data()
        self.gm.visual_map()
        self.gm.somatosensory_map()
        self.gm.proprio_map()

        goal_counts, trajectories = self.evaluation_episodes(
            epoch=epoch,
            suffix="_goal",
            save_stats=False,
            render=render,
            n_episodes=self.params.tests,
        )

        action_onset = self.params.drop_first_n_steps + self.params.policy_selection_steps

        first_goal_counts = defaultdict(int)
        for _, row in trajectories[trajectories.index == action_onset].iterrows():
            first_goal_counts[(int(row["prototype_x"]), int(row["prototype_y"]))] += 1

        self.gm.goal_frequency_map(first_goal_counts)
        shutil.copyfile(
            f"{self.sm.site_dir}/goal_frequency_map.png",
            f"{self.sm.site_dir}/first_goal_frequency_map.png",
        )

        self.gm.goal_frequency_map(goal_counts)
        shutil.copyfile(
            f"{self.sm.site_dir}/goal_frequency_map.png",
            f"{self.sm.site_dir}/all_goal_frequency_map.png",
        )

        print("Plot grid graph of trajectories")
        tp = TPlotManager(
            plot_path=f"{self.sm.site_dir}/trajectory_plots.png",
            n_prototypes=self.params.internal_size,
            max_ts=self.params.stime,
        )
        tp.plot_prototypes(trajectories)

        if use_wandb:
            log_data = {
                "first_goal_frequency_map": wandb.Image(
                    f"{self.sm.site_dir}/first_goal_frequency_map.png"
                ),
                "all_goal_frequency_map": wandb.Image(
                    f"{self.sm.site_dir}/all_goal_frequency_map.png"
                ),
                "trajectory_plots": wandb.Image(
                    f"{self.sm.site_dir}/trajectory_plots.png"
                ),
            }
            wandb.log(log_data, step=epoch)

    def demo_episodes_monte_carlo(self, epoch=0, render=None):
        self.gm.update_weight_data()
        self.gm.visual_map()
        self.gm.somatosensory_map()
        self.gm.proprio_map()

        goals_env_states = main.monte_carlo_episode_search()
        goal_counts = {k: len(v) for k, v in goals_env_states.items()}
        self.gm.goal_frequency_map(goal_counts)
        shutil.copyfile(
            f"{self.sm.site_dir}/goal_frequency_map.png",
            f"{self.sm.site_dir}/first_goal_frequency_map.png",
        )

        goal_counts = defaultdict(int)
        trajectories = []
        for i, (goal, states) in enumerate(goals_env_states.items()):
            if len(states) > 1:
                pass

            # evaluate evironments
            print(f"Evaluate {len(states)} environments for goal {goal}")
            gc, tr = self.evaluation_episodes(
                epoch=epoch,
                env_states=states,
                suffix="_goal",
                save_stats=False,
            )

            tr.loc[:, "episode_id"] = tr.episode_id + i * 100
            tr.loc[:, "tr_id"] = tr.tr_id + i * 10000
            trajectories.append(tr)

            # count goals
            for k1 in gc:
                goal_counts[k1] += gc[k1]

        trajectories = pd.concat(trajectories)

        # Find best state for goal
        groups = ["prototype_x", "prototype_y", "state"]
        state_freqs = (
            trajectories.query("ts == 0").groupby(groups).size().reset_index(name="count")
        )

        groups = ["prototype_x", "prototype_y"]
        state_bests = (
            state_freqs.groupby(groups)
            .apply(
                lambda x: x.loc[x["count"].idxmax(), "state"],
                include_groups=False,
            )
            .reset_index(name="state")
        )
        trajectories = trajectories.reset_index()
        trajectories.loc[:, "idx"] = trajectories.index
        trajectories.loc[:, "best"] = False
        trajectories.loc[trajectories.merge(state_bests).idx, "best"] = True

        trajectories = trajectories.reset_index()
        print("Save trajectories dataset")
        trajectories.to_csv(f"{self.sm.site_dir}/trajectories.csv")

        print("Select a dataset of  best trajectories for each prototype ")
        prototype_trajectories = trajectories.query("best==True")

        # Selects the first trajectory among the bests for each prototype
        prototype_trajectories["best_tr"] = False
        groups = ["prototype_x", "prototype_y"]
        for idx, data in prototype_trajectories.groupby(groups):
            groups = ["tr_id"]
            for counter, (idx1, data1) in enumerate(data.groupby(groups)):
                if counter == 0:
                    tr_idx = prototype_trajectories.tr_id == (data1.tr_id.iloc[0])
                    prototype_trajectories.loc[tr_idx, "best_tr"] = True

        prototype_trajectories = prototype_trajectories.query("best_tr == True")

        prototype_trajectories.to_csv(f"{self.sm.site_dir}/prototype_trajectories.csv")

        print("Render the simulation for each prototype")
        for prototype_idx, row in prototype_trajectories.groupby(
            ["prototype_x", "prototype_y"]
        ):

            head = row.iloc[0, :]

            state = np.array(head.state)

            state = {
                "verts": state[:-7].reshape(2, -1),
                "pos": state[-7:-5],
                "color": state[-5:-2],
                "context": int(state[-2]),
                "rot": state[-1],
                "seed": 0,
            }

            # render demo for single prototype
            self.evaluation_episodes(
                epoch=0,
                env_states=[state],
                render=render,
                suffix=(f"_{head.prototype_x:03.0f}_" f"{head.prototype_y:03.0f}_demo"),
                save_stats=False,
                add_goal_suffix=False,
                n_episodes=1,
            )

        self.gm.goal_frequency_map(goal_counts)
        shutil.copyfile(
            f"{self.sm.site_dir}/goal_frequency_map.png",
            f"{self.sm.site_dir}/all_goal_frequency_map.png",
        )

        print("Plot grid graph of trajectories")
        tp = TPlotManager(
            plot_path=f"{self.sm.site_dir}/trajectory_plots.png",
            n_prototypes=self.params.internal_size,
            max_ts=self.params.stime,
        )
        tp.plot_prototypes(prototype_trajectories)

        if use_wandb:
            log_data = {
                "first_goal_frequency_map": wandb.Image(
                    f"{self.sm.site_dir}/first_goal_frequency_map.png"
                ),
                "all_goal_frequency_map": wandb.Image(
                    f"{self.sm.site_dir}/all_goal_frequency_map.png"
                ),
                "trajectory_plots": wandb.Image(
                    f"{self.sm.site_dir}/trajectory_plots.png"
                ),
            }
            wandb.log(log_data, step=epoch)


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-t",
        "--time",
        help="The maximum time for the simulation (seconds)",
        action="store",
        default=1e99,
    )
    parser.add_argument("-g", "--gpu", help="Use gpu", action="store_true")
    parser.add_argument("-s", "--seed", help="Simulation seed", action="store", default=1)
    parser.add_argument(
        "-w",
        "--wandb",
        help="Store simulations results to Weights" " and Biases",
        action="store_true",
    )
    parser.add_argument(
        "--local",
        help="Store simulation results in a local database"
        " (alternative to wandb; see localwandb_server.py)",
        action="store_true",
    )
    parser.add_argument(
        "--db",
        help="Path of the local database (default: ./localwandb.db)",
        action="store",
        default=None,
    )
    parser.add_argument("-x", "--plots", help="Plot graphs", action="store_true")
    parser.add_argument(
        "-n",
        "--name",
        help="Simulation name (to store results in" " named folders)",
        action="store",
        default=None,
    )
    parser.add_argument(
        "-d",
        "--dir",
        help="Simulation simulation_directory",
        action="store",
        default=None,
    )
    parser.add_argument(
        "--group",
        help="Simulation group name (to organize wandb runs)",
        action="store",
        default=None,
    )
    parser.add_argument(
        "-p",
        "--parasite",
        help="Train a parasite model alongside" " the normal one",
        action="store_true",
    )
    parser.add_argument(
        "-l",
        "--load_weights",
        help="Load controller weights from" " file",
        action="store",
        default=None,
    )
    parser.add_argument(
        "--wdb_project",
        help="the name of thw wandb project",
        action="store",
        default=None,
    )
    parser.add_argument(
        "--wdb_entity",
        help="the name of thw wandb entity",
        action="store",
        default=None,
    )
    parser.add_argument("--demo", help="Generate demo episodes", action="store_true")
    parser.add_argument(
        "--render", help="Render generated demo episodes", action="store_true"
    )
    parser.add_argument(
        "-o",
        "--opt",
        nargs=1,
        help="Additional simulation option" " in KEY=VALUE format (overrides params.py)",
        action=AppendParamsAction,
        metavar="KEY=VALUE",
    )
    return parser.parse_args()


class AppendParamsAction(argparse.Action):
    params_string = ""

    def __call__(self, parser, args, values, option_string=None):
        assert len(values) == 1
        try:
            k, v = values[0].split("=", 2)
            AppendParamsAction.params_string += f"{k}={v};"
        except ValueError:
            raise argparse.ArgumentError(
                self,
                f'could not parse argument "{values[0]}"' " as k=v format",
            )


if __name__ == "__main__":

    args = parse_arguments()
    timing = float(args.time)
    gpu = bool(args.gpu)
    seed = int(args.seed)
    plots = bool(args.plots)
    use_local = bool(args.local)
    use_wandb = bool(args.wandb) or use_local
    train_parasite = bool(args.parasite)
    demo = bool(args.demo)
    render = bool(args.render)
    simulation_name = args.name
    simulation_dir = args.dir or simulation_name
    wdb_project = args.wdb_project
    wdb_entity = args.wdb_entity

    params = Parameters()
    sm = StorageManager(simulation_dir)
    if Path("params.json").is_file():
        params.load("params.json", mode="json")

    device = "cuda" if torch.cuda.is_available() and gpu else "cpu"
    torch.set_default_device(device)

    print(AppendParamsAction.params_string)
    params.update(AppendParamsAction.params_string)
    params.policy_size = (params.grip_policy_dim or params.grip_hidden) * params.grip_output
    params.use_wandb = use_wandb
    print(f"Updated params: {params}")

    if use_local:
        import localwandb as wandb

    if use_wandb:
        config = {k: v for k, v in vars(params).items() if not k.startswith("_")}
        config["seed"] = seed
        run = wandb.init(
            project=wdb_project or "kickstarting_concept",
            entity=wdb_entity or "hill_uw",
            name=simulation_name,
            group=args.group if args.group else None,
            config=config,
            **({"db": args.db} if use_local else {}),
        )

    if os.path.isfile(sm.sim_dir / "main.dump.npy"):
        main = np.load("main.dump.npy", allow_pickle=True)[0]
        main.plots = plots
        main.params.update(AppendParamsAction.params_string)
        main.params.policy_size = (main.params.grip_policy_dim or main.params.grip_hidden) * main.params.grip_output
        params.use_wandb = use_wandb
        main.sm = sm
    else:
        main = Main(seed=seed, params=params, plots=plots, sm=sm)

    if args.load_weights is not None:
        weights = np.load(args.load_weights, allow_pickle=True)[0]
        main.controller.load(weights=weights)

        main.sm.update(main.epoch)
        main.controller.save(main.epoch)

    print(main.epoch)

    try:
        if demo:
            main.demo_episodes(
                render="offline" if render else None,
            )
        elif train_parasite:
            main.train_parasite(timing)
        else:
            main.train(timing)
        print("Done!!", flush=True)
    except TimeLimitsException:
        print(f"Epoch {main.epoch}. end", flush=True)
        try:
            main.diagnose()
        except AttributeError:
            pass
