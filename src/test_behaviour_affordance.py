import numpy as np

import behaviour_affordance as ba


def planted():
    rng = np.random.default_rng(0)
    kind = np.repeat(np.arange(4), 60)
    shapes = rng.normal(size=(4, 40, 5))
    joints = shapes[kind] + 0.2 * rng.normal(size=(240, 40, 5))
    sensory = np.eye(4)[kind] @ rng.normal(size=(4, 30)) + 0.2 * rng.normal(size=(240, 30))
    return kind, joints, sensory


def test_planted_clusters_are_found_and_scored():
    kind, joints, sensory = planted()
    x = ba.behaviour_features(joints)
    k, _ = ba.choose_k(x)
    labels = ba.kmeans(x, k).labels_
    assert k == 4 and ba.adjusted_rand_score(kind, labels) > 0.99
    assert ba.stability(x, k) > 0.99
    assert ba.information(sensory, labels) > 0.9
    assert abs(ba.information(sensory, np.random.default_rng(1).permutation(labels))) < 0.05


def test_donors_come_from_the_requested_type():
    labels = np.array([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
    same, other = ba.draw_donors(labels, np.random.default_rng(0))
    mates = np.bincount(labels)[labels] > 1
    assert (labels[same[mates]] == labels[mates]).all() and (same[mates] != np.arange(10)[mates]).all()
    assert (same[~mates] == np.arange(10)[~mates]).all()
    assert (labels[other] != labels).all()
