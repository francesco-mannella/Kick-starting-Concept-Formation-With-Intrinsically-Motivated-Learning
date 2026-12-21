from types import SimpleNamespace

import numpy as np

from SMController import SMController


def make(dists, winners):
    c = SimpleNamespace(
        params=SimpleNamespace(policy_selection_steps=25, stime=200),
        stm_v=SimpleNamespace(distances=lambda x: dists[x[:, 0].astype(int)]),
        internal_side=10,
        model_data={"v_p": np.stack([winners // 10, winners % 10], axis=-1).reshape(1, 200, 2).astype(float)},
    )
    goals, events, changed = np.zeros((200, 100)), np.zeros(200, bool), np.zeros(200, bool)
    goals[50:80, 7], goals[80:, 8] = 1, 1
    changed[[50, 80]] = True
    events[[78, 120]] = True
    return SMController.goal_frames(c, np.arange(200)[:, None], goals, events, changed)


def test_closest_voting_frame_of_the_achieved_goal():
    winners, dists = np.zeros(200, int), np.full((200, 100), 5.0)
    winners[[30, 40]], winners[[60, 70]] = 7, 8
    dists[np.arange(200), winners] = 2.0
    dists[40, 7] = dists[60, 8] = 1.0
    assert make(dists, winners).tolist() == [40, 60]


def test_tie_broken_differently_from_the_recorded_vote():
    winners, dists = np.zeros(200, int), np.full((200, 100), 5.0)
    winners[30], winners[60] = 7, 8
    dists[:, 0] = 2.0
    dists[30, [7, 9]] = 1.0001, 1.0
    dists[60, [8, 9]] = 1.0001, 1.0
    assert make(dists, winners).tolist() == [30, 60]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
