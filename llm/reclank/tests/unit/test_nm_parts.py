"""NemotronGPU.plan, the runs of a prompt by a cost of each size (no GPU: a stub with the groups): Bolt's BOLT_COST puts
the tail in one group partly filled or in groups of 4, not a group of each size whole; Super's GROUP_COST (a fixed
cost) gives the runs it gave before."""
from reclank.models.nemotron import gpu as G


class _Stub:
    groups = (4, 16, 64, 256, 1024)


def plan(n, cost, room=10 ** 9):
    return G.NemotronGPU.plan(_Stub(), n, room, cost)


def test_bolt_tail_in_one_group():
    assert plan(1488, G.BOLT_COST) == [1024, 464]
    assert plan(766, G.BOLT_COST) == [766]
    assert set(plan(100, G.BOLT_COST)) == {4}
    assert plan(1, G.BOLT_COST) == [1]


def test_runs_cover_and_fit():
    for n in (1, 2, 5, 37, 300, 1262, 5152, 18739):
        p = plan(n, G.BOLT_COST)
        assert sum(p) == n
        assert all(0 < t <= 1024 for t in p)
    # a group partly filled at the end of the cache writes all its rows: none past the room
    for room in (466, 470, 600):
        p, o = plan(466, G.BOLT_COST, room=room), 0
        assert sum(p) == 466
        for t in p:
            size = next(s for s in (1,) + _Stub.groups if s >= t)
            assert o + size <= room, (room, p)
            o += t


def test_super_plan_as_before():
    fixed = {s: (c, 0.0) for s, c in G.GROUP_COST.items()}
    assert plan(943, fixed) == [943]
    assert sum(plan(5000, fixed)) == 5000
