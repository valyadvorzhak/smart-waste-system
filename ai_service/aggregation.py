"""Temporal aggregation of per-frame detections with abstention (section 2.4, formulas 2.6-2.8).

A monitoring episode is a short sequence of N analysed frames from one camera.
For every fraction f the per-frame score s_f(t) is the maximum confidence of objects
of that fraction; the fraction is accepted if the share of frames with s_f(t) >= tau
is at least rho ("k of N" rule with k = ceil(rho*N)). If nothing is accepted but an
object is steadily present with low confidence, the episode is marked 'uncertain'
(abstention) and handed to an operator instead of producing a wrong fraction.
"""
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from waste_fractions import FRACTIONS, to_fraction

Detection = tuple  # (box, label, confidence)


@dataclass
class EpisodeResult:
    accepted: list = field(default_factory=list)      # fractions with an event
    uncertain: bool = False                           # abstention
    support: dict = field(default_factory=dict)       # a_f for every fraction
    confidence: dict = field(default_factory=dict)    # mean s_f over supporting frames
    n_frames: int = 0


def frame_scores(dets: Iterable[Detection], phi=to_fraction) -> dict:
    s = {f: 0.0 for f in FRACTIONS}
    for _, label, p in dets:
        f = phi(label)
        s[f] = max(s[f], float(p))
    return s


def aggregate(frames: Sequence[Iterable[Detection]], tau=0.5, tau_low=0.25, rho=0.5,
              phi=to_fraction) -> EpisodeResult:
    n = len(frames)
    res = EpisodeResult(n_frames=n)
    if n == 0:
        return res
    hits = {f: 0 for f in FRACTIONS}
    conf_sum = {f: 0.0 for f in FRACTIONS}
    weak = 0
    for dets in frames:
        s = frame_scores(dets, phi)
        for f in FRACTIONS:
            if s[f] >= tau:
                hits[f] += 1
                conf_sum[f] += s[f]
        weak += max(s.values()) >= tau_low
    res.support = {f: hits[f] / n for f in FRACTIONS}
    res.accepted = [f for f in FRACTIONS if res.support[f] >= rho]
    res.confidence = {f: round(conf_sum[f] / hits[f], 3) for f in res.accepted}
    res.uncertain = not res.accepted and weak / n >= rho
    return res


def first_hit(frames: Sequence[Iterable[Detection]], tau=0.5, phi=to_fraction) -> list:
    """Baseline (previous system version): a fraction is reported if it appears in any frame."""
    out = set()
    for dets in frames:
        for f, v in frame_scores(dets, phi).items():
            if v >= tau:
                out.add(f)
    return sorted(out, key=FRACTIONS.index)
