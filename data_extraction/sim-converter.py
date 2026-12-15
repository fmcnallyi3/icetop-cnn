#!/bin/sh /cvmfs/icecube.opensciencegrid.org/py3-v4.4.2/icetray-start
#METAPROJECT icetray/v1.17.0

import argparse
import os
import getpass
from glob import glob

import numpy as np

from sim_utils import load_data, dict_to_mat


def _to_float32_dir(rows):
    cleaned = [[np.nan, np.nan] if (r is None or r[0] is None or r[1] is None) else r for r in rows]
    return np.asarray(cleaned, dtype=np.float32)


# Event-tied lists in the extractor's dict. gain and position are detector constants.
_EVENT_KEYS = ('charge_HLC', 'charge_SLC', 'time_HLC', 'time_SLC', 'file_info', 'energy',
               'comp', 'dir', 'plane_dir', 'laputop_dir', 'small_dir',
               'passed_STA5', 'uncontained_cut', 'quality_cut')


def _row_digests(rows):
    '''One 8-byte digest per event, over the converted detector payload.'''
    import hashlib

    flat = np.ascontiguousarray(rows).view(np.uint8).reshape(len(rows), -1)
    return np.fromiter(
        (int.from_bytes(hashlib.blake2b(memoryview(r), digest_size=8).digest(), 'big')
         for r in flat),
        dtype=np.uint64, count=len(flat))


def _drop_twins(rows, seen, f):
    '''Drops events whose detector payload was already converted in this run.

    The ID is not a usable key. Repeated (run, event) pairs appear with different
    payloads (one snow2018 batch: 63% repeated IDs, 0% identical arrays), and the
    same payload appears twice under one ID (one 2012_2015 batch: exactly 2.0x).
    Only the payload identifies a shower, so a second copy is dropped and a reused
    ID is kept.

    All-zero payloads are never dropped or recorded: an event with no tank hits is
    still a distinct primary, and many of them hash identically. Returns
    (keep_mask, seen_digests).
    '''
    n = len(rows)
    dup = np.zeros(n, dtype=bool)
    nz = np.flatnonzero(np.asarray(rows).reshape(n, -1).any(axis=1))
    if len(nz):
        digests = _row_digests(rows[nz])
        hit = np.zeros(len(nz), dtype=bool)
        if len(seen):
            pos = np.searchsorted(seen, digests)
            pos[pos == len(seen)] = 0
            hit |= seen[pos] == digests
        # Twins inside one file: keep the first copy of each digest.
        _, first = np.unique(digests, return_index=True)
        in_file = np.ones(len(nz), dtype=bool)
        in_file[first] = False
        hit |= in_file
        dup[nz] = hit
        fresh = np.unique(digests[~hit])
        seen = np.union1d(seen, fresh) if len(seen) else fresh
    dropped = int(dup.sum())
    if dropped:
        print(f'  dropped {dropped} duplicate event(s) from {os.path.basename(f)}')
    return ~dup, seen


def main(args):
    
    
    # Verify source folder exists
    source = args.source;
    sim_name = source[source.lstrip().rfind('/')+1:]
    if not os.path.exists(source):
        raise Exception('Source folder containing extracted simulation data was not found.')
    # Verify destination folder exists, create otherwise.
    data_dir = os.environ.get('ICETOP_CNN_DATA_DIR', f'/data/user/{getpass.getuser()}/icetop-cnn')
    dest = os.path.join(data_dir, 'simdata', sim_name)
    for sub in ('icetop', 'event_parameters'):
        os.makedirs(os.path.join(dest, sub), exist_ok=True)

    if args.audit:
        total = dup = 0
        seen = np.empty(0, dtype=np.uint64)
        for f in sorted(glob(os.path.join(dest, 'icetop', 'icetop_*.npy'))):
            keep, seen = _drop_twins(np.load(f, mmap_mode='r'), seen, f)
            n = int((~keep).sum())
            total += len(keep)
            dup += n
            if n:
                print(f'{os.path.basename(f)}: {n} duplicate rows')
        print(f'AUDIT {sim_name}: {total} rows, {dup} duplicate rows ({100 * dup / max(total, 1):.2f}%)')
        return

    # Loop over files and convert array and parameter data
    files = sorted(glob(f'{source}/sim_*.npy'))
    comp = {'PPlus':1, 'He4Nucleus':4, 'O16Nucleus':16, 'Fe56Nucleus':56}
    comp_aliases = {1:'12360', 4:'12630', 16:'12631', 56:'12362'}
    # Payload digests already converted into this dataset dir. Persisted so a
    # conversion split across invocations (or a resumed run) cannot re-add twins.
    # --overwrite rebuilds every file, so it must start from an empty census.
    digests_path = os.path.join(dest, '_twin_digests.npy')
    if args.overwrite or not os.path.exists(digests_path):
        seen = np.empty(0, dtype=np.uint64)
    else:
        seen = np.load(digests_path)
        print(f'Loaded {len(seen)} converted event digests from {digests_path}')
    if args.output == 'param':
        print('Note: param-only conversion cannot detect duplicate events; use -o both.')
    for f in files:
        d = load_data(f, infill=args.infill)
        if not d['comp']:
            print(f'Skipping empty file {f}')
            continue
        batch = f.rsplit('_', 1)[-1]
        unique_comps = set(d['comp'])
        if len(unique_comps) > 1:
            print(f'Warning: mixed compositions {sorted(unique_comps)} in {f}; using first.')
        first_comp = d['comp'][0]
        alias = comp_aliases.get(comp.get(first_comp), str(first_comp))
        # simset ID in the name: batch numbers restart at 000 per simset, so
        # alias+batch alone collides across simsets and skip-if-exists drops data
        simset = f.split('_')[-2]
        array_out = os.path.join(dest, 'icetop', f'icetop_{alias}_{simset}_{sim_name}_{batch}')
        infill_out = os.path.join(dest, 'icetop', f'infill_{alias}_{simset}_{sim_name}_{batch}')
        param_out = os.path.join(dest, 'event_parameters', f'event_parameters_{alias}_{simset}_{sim_name}_{batch}')

        # Skip files already created if not overwriting
        array_done = os.path.isfile(array_out) and (not args.infill or os.path.isfile(infill_out))
        param_done = os.path.isfile(param_out)
        if not args.overwrite and any([
            args.output == 'both'  and array_done and param_done,
            args.output == 'array' and array_done,
            args.output == 'param' and param_done
        ]):
            continue

        print(f'Converting {f}...')

        if args.output in ['array', 'both']:
            array_data, infill_data = dict_to_mat(d, infill=args.infill)
            keep, seen = _drop_twins(array_data, seen, f)
            if not keep.any():
                if not (os.path.isfile(array_out) and (not args.infill or os.path.isfile(infill_out))):
                    raise Exception(
                        f'{f}: every event matches the digest census, but {array_out} is missing. '
                        'The output was deleted or the census is stale. Re-run with --overwrite.')
                print(f'Skipping {f}: every event was already converted')
                continue
            if not keep.all():
                array_data = array_data[keep]
                if args.infill:
                    infill_data = infill_data[keep]
                idx = np.flatnonzero(keep)
                d = {k: ([v[i] for i in idx] if k in _EVENT_KEYS else v) for k, v in d.items()}
            np.save(array_out, array_data)
            if args.infill:
                np.save(infill_out, infill_data)

        if args.output in ['param','both']:
            param_data = {
                # Event info
                'file_info':       d['file_info'],
                'energy':          np.log10(d['energy']).astype(np.float32),
                'comp':            np.array([comp[c] for c in d['comp']]),
                'dir':             _to_float32_dir(d['dir']),
                'plane_dir':       _to_float32_dir(d['plane_dir']),
                'laputop_dir':     _to_float32_dir(d['laputop_dir']),
                'small_dir':       _to_float32_dir(d['small_dir']),

                # Cuts
                'passed_STA5':     np.asarray(d['passed_STA5'], dtype=np.bool_),
                'uncontained_cut': np.asarray(d['uncontained_cut'], dtype=np.bool_),
                'quality_cut':     np.asarray(d['quality_cut'], dtype=np.bool_)
            }
            np.save(param_out, param_data)

    if args.output in ['array', 'both']:
        np.save(digests_path, np.sort(seen))
        print(f'Saved {len(seen)} converted event digests to {digests_path}')


if __name__ == "__main__":
    p = argparse.ArgumentParser(
            description='Converts numpy dictionaries of events into matrices')
    p.add_argument('-s', '--source', dest='source',
            help='Source folder of simulation data')
    p.add_argument('-i', '--infill', dest='infill',
            default=False, action='store_true',
            help='Option to include infill array')
    p.add_argument('-o', '--output', dest='output',
            default='both', choices=['array','param','both'],
            help='Output detector reaction (array), primary info (param), or both')
    p.add_argument('--overwrite', dest='overwrite',
            default=False, action='store_true',
            help='Option to overwrite existing matrix files')
    p.add_argument('-a', '--audit', dest='audit',
            default=False, action='store_true',
            help='Report duplicate rows already converted in the destination, change nothing')
    main(p.parse_args())
