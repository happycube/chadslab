"""speculative.AdaptiveDrafts: each count measured COST_MIN times first (the start first), then the
count with the most tokens a second from the acceptance of the recent rounds and the round times
(Bolt E4B's on the 3090), and a switch when the acceptance changes."""
from reclank.core.speculative import AdaptiveDrafts

# the measured time of a round of k drafts (Bolt E4B, DFlash, the 3090)
COST = {1: 0.027, 2: 0.029, 3: 0.032, 4: 0.040, 5: 0.044, 6: 0.048, 7: 0.053}


def run(ad, rounds, kept_of):
    picks = []
    for _ in range(rounds):
        k = ad.pick()
        picks.append(k)
        ad.update(k, min(k, kept_of(k)), COST[k])
    return picks


def test_explores_each_count_from_the_start():
    ad = AdaptiveDrafts(range(1, 8), start=3)
    picks = run(ad, 21, lambda k: k)
    assert picks[:3] == [3, 3, 3]
    assert sorted(set(picks)) == list(range(1, 8))
    assert all(len(ad.times[k]) == AdaptiveDrafts.COST_MIN for k in ad.ks)


def test_long_drafts_kept_takes_the_best_rate():
    ad = AdaptiveDrafts(range(1, 8), start=3)
    run(ad, 21, lambda k: 0)
    # every draft kept: k + 1 tokens a round; the best (k + 1) / COST[k] is 7 (8 / 0.053)
    assert run(ad, 30, lambda k: k)[-1] == max(COST, key=lambda k: (k + 1) / COST[k])


def test_few_kept_takes_few_drafts_and_switches_back():
    ad = AdaptiveDrafts(range(1, 8), start=3)
    run(ad, 21, lambda k: k)
    # one draft kept a round (a short chat): 1 or 2 drafts
    assert run(ad, 40, lambda k: 1)[-1] in (1, 2)
    # then code-like rounds: more drafts again
    assert run(ad, 40, lambda k: k)[-1] >= 5


def test_unreached_drafts_take_the_last_acceptance():
    ad = AdaptiveDrafts(range(1, 8), start=2)
    for _ in range(20):
        ad.update(2, 1, COST[2])
    a = ad.accept()
    assert abs(a[1] - 1.0) < 1e-9 and a[2] < 0.01
    assert a[3:] == [a[2]] * 5


# Inkling on the 3090: a plain step 13 ms, a round of k drafts (the draft and the verify of k + 1 rows)
ICOST = {0: 0.0130, 1: 0.0197, 2: 0.0242, 3: 0.0285}


def irun(ad, rounds, kept_of):
    picks = []
    for _ in range(rounds):
        k = ad.pick()
        picks.append(k)
        ad.update(k, min(k, kept_of(k)), ICOST[k])
    return picks


def test_no_drafts_when_few_are_kept_with_probes():
    ad = AdaptiveDrafts(range(0, 4), start=3)
    irun(ad, 12, lambda k: k)
    # nothing kept: plain steps, a round of drafts now and then, the waits between them doubling
    picks = irun(ad, 400, lambda k: 0)
    tail = picks[60:]
    assert tail.count(0) > 0.95 * len(tail)
    probes = [i for i, k in enumerate(picks) if k > 0 and i > 20]
    gaps = [b - a for a, b in zip(probes, probes[1:])]
    assert gaps and gaps[-1] > AdaptiveDrafts.PROBE[1] and gaps[-1] <= AdaptiveDrafts.PROBE[1] + 2


def test_no_drafts_then_drafts_again_when_kept():
    ad = AdaptiveDrafts(range(0, 4), start=3)
    irun(ad, 12, lambda k: k)
    irun(ad, 300, lambda k: 0)
    # every draft kept (code): the probes find it, then 3 drafts a round
    assert irun(ad, 200, lambda k: k)[-1] == 3


def test_zero_rounds_keep_the_acceptance():
    ad = AdaptiveDrafts(range(0, 4), start=1)
    for _ in range(30):
        ad.update(1, 0, ICOST[1])
        ad.update(1, 1, ICOST[1])
    a1 = ad.accept()[1]
    for _ in range(100):
        ad.update(0, 0, ICOST[0])
    assert abs(ad.accept()[1] - a1) < 1e-9 and ad.reach[1] >= 1.0
