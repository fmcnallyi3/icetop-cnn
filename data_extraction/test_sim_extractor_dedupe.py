#!/bin/sh /cvmfs/icecube.opensciencegrid.org/py3-v4.4.2/icetray-start
#METAPROJECT icetray/v1.17.0
"""Guard check for the extractor payload dedupe. Both directions must hold:
same payload -> dropped, different payload -> kept. No data files needed."""

import importlib.util
import sys

spec = importlib.util.spec_from_file_location(
    'ext', '/home/jstowers/icetop-cnn/data_extraction/sim-extractor.py')
ext = importlib.util.module_from_spec(spec)
sys.modules['ext'] = ext
spec.loader.exec_module(ext)


def ev(hlc_q, slc_q):
    '''Build the payload shape payload_key expects: [[q,t],[q,t]].'''
    return [[dict(hlc_q), {k: 0.0 for k in hlc_q}],
            [dict(slc_q), {k: 0.0 for k in slc_q}]]


def guard_key(data, run, event):
    '''Mirror of the guard in Physics: digest, or event ID when payload is empty.'''
    k = ext.payload_key(data)
    if k is None:
        k = 'id:%06i_%06i' % (run, event)
    return k


def main():
    a = ev({'0101': 1.5, '0102': 2.5}, {'0103': 0.5})
    same = ev({'0101': 1.5, '0102': 2.5}, {'0103': 0.5})
    reordered = ev({'0102': 2.5, '0101': 1.5}, {'0103': 0.5})
    nudged = ev({'0101': 1.5000001, '0102': 2.5}, {'0103': 0.5})
    other = ev({'0101': 1.5, '0199': 2.5}, {'0103': 0.5})
    empty = ev({}, {})

    assert ext.payload_key(a) == ext.payload_key(same), 'identical payload must hash equal'
    assert ext.payload_key(a) == ext.payload_key(reordered), 'map order must not matter'
    assert ext.payload_key(a) != ext.payload_key(nudged), 'changed charge must hash apart'
    assert ext.payload_key(a) != ext.payload_key(other), 'changed DOM must hash apart'
    assert ext.payload_key(empty) is None, 'empty payload must return None'

    # [a, a, b] -> one drop, two kept
    seen, kept, dropped = set(), 0, 0
    for d, run, evid in ((a, 1, 1), (same, 1, 1), (other, 1, 2)):
        k = guard_key(d, run, evid)
        if k in seen:
            dropped += 1
            continue
        seen.add(k)
        kept += 1
    assert (kept, dropped) == (2, 1), f'expected 2 kept / 1 dropped, got {kept}/{dropped}'

    # empty payloads: same ID collapses, different IDs both survive
    seen, kept, dropped = set(), 0, 0
    for d, run, evid in ((empty, 1, 7), (empty, 1, 7), (empty, 1, 8)):
        k = guard_key(d, run, evid)
        if k in seen:
            dropped += 1
            continue
        seen.add(k)
        kept += 1
    assert (kept, dropped) == (2, 1), f'empty fallback wrong: {kept}/{dropped}'

    print('dedupe guard: ok (payload twins drop, distinct payloads kept, '
          'empty payloads keyed by ID)')


main()
