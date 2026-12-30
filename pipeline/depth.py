"""Diagnostic sampling between native grasp depths; original checks/ranking remain."""
import numpy as np


OFFSETS = (-.004, -.002, .002, .004, .006)


def candidate_order(candidates, rank):
    """Explore only already accepted candidates; preserve every rejection and its checks."""
    if type(rank) is not int or rank < 0:
        raise ValueError('Candidate rank must be a nonnegative integer')
    passing = [c for c in candidates if c['ok']]
    if not passing or rank == 0:
        return candidates
    k = rank % len(passing)
    return passing[k:] + passing[:k] + [c for c in candidates if not c['ok']]


def refine(score, cell):
    def scored(*args, **kwargs):
        base = score(*args, **kwargs)
        if kwargs.get('cells') is not None:
            return base
        parents = [c for c in base if c['ok'] and c['kind'] in ('line', 'cap')][:3]
        cells, provenance = [], []
        for c in parents:
            p, a, cl = (np.array(c[k]) for k in ('pos', 'approach', 'closing'))
            for delta in OFFSETS:
                cells.append((c['kind'], [cell(p + delta * a, a, np.cross(a, cl), 0., c['q'])]))
                provenance.append((c['i'], delta))
        if not cells:
            return base
        extra = score(*args, **{**kwargs, 'cells': cells})
        start = max(c['i'] for c in base) + 1
        for c in extra:
            parent, delta = provenance[c['i']]
            c.update(parent_candidate=parent, depth_delta_mm=1000 * delta, i=start + c['i'])
        # Same ordering as the pinned dm.grip.score_grasps; no new acceptance threshold.
        return sorted(base + extra, key=lambda c: (c['ok'], c.get('holds', False), c['kind'] == 'bar',
            c.get('torque_Nmm', 0) <= 80, c['kind'] != 'cap', c['total']), reverse=True)

    return scored
