import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aggregation import aggregate, first_hit  # noqa: E402

B = (0, 0, 10, 10)


def test_stable_object_accepted():
    frames = [[(B, "plastic", 0.7)]] * 8 + [[]] * 2
    r = aggregate(frames)
    assert r.accepted == ["plastic"] and not r.uncertain


def test_single_false_positive_rejected():
    frames = [[]] * 9 + [[(B, "glass", 0.9)]]
    assert aggregate(frames).accepted == []
    assert first_hit(frames) == ["glass"]  # the coursework rule raises a false alarm


def test_class_flicker_maps_to_one_fraction():
    # 'can' and 'metal' are the same fraction after harmonization
    frames = [[(B, "can", 0.6)], [(B, "metal", 0.6)]] * 5
    assert aggregate(frames).accepted == ["metal"]


def test_abstention_on_weak_presence():
    frames = [[(B, "plastic", 0.3)], [(B, "paper", 0.35)]] * 5
    r = aggregate(frames)
    assert r.accepted == [] and r.uncertain


def test_empty_episode():
    r = aggregate([])
    assert r.accepted == [] and not r.uncertain
