#!/usr/bin/env python3

import argparse
import os
import getpass
from glob import glob
import shlex
import random
from pathlib import Path

from pysubmit import pysubmit

def simset_of(path):
    # simset dir: '12360_v1' in the regular trees, bare '20144' in NewL3_MC
    return next((pt.split('_')[0] for pt in reversed(Path(path).parent.parts)
                 if pt.split('_')[0].isdigit()), None)

def dedupe_files(files):
    '''One entry per real file, by inode.

    rglob over a mirror tree (symlinked dirs) or a root holding two copies of a
    production lists the same shower twice, and the extractor writes every frame
    it reads: that is how an output came out exactly 2.0x. Symlinked dirs are not
    caught by is_symlink(), which is only true for the link itself.
    '''
    seen, out = set(), []
    for f in files:
        st = os.stat(f)
        key = (st.st_dev, st.st_ino)
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    if len(out) != len(files):
        print(f'Dropped {len(files) - len(out)} duplicate input paths '
              f'(same file listed twice): {len(files)} -> {len(out)}')
    return out


def main(args):
    gcd_path = Path(args.gcd_path.lstrip()) if args.gcd_path else None
    file_path = Path(args.inp_path.lstrip()) if args.inp_path else None

    #Create the output folder and parse the sim name
    out_dir = args.out_dir.lstrip().rstrip('/')
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    sim_name = os.path.basename(out_dir)
    
    #Path to extractor
    exe = f'/home/{getpass.getuser()}/icetop-cnn/data_extraction/sim-extractor.py'

    comp = {'proton': [12360], 'helium': [12630], 'oxygen': [12631], 'iron': [12362], 'all': [12360, 12630, 12631, 12362]}
    c = comp[args.composition]    

    # per-ID loop re-globbed the SAME files once per composition (4x jobs AND
    # 4x duplicate data with -c all). One pass for real data; per-ID loop is
    # an --mc-only concern. Drop this whole block if --mc dies.
    for ID in (c if args.mc else [c[0]]):
        if args.mc:
            mc_prefix = '/data/sim/IceTop/2012/generated/CORSIKA-ice-top'
            files = glob(f'{mc_prefix}/{ID}/topsimulator/*/*.i3.gz')
        else:
            # -i may be a comp root spanning many simsets; per-simset GCD is
            # resolved per BATCH below (each sim set has its own GCD).
            files = sorted(f for f in file_path.rglob('*.i3*') if f.is_file() and not f.is_symlink() and not any(x in f.parts for x in ('_ITonly', 'incomplete_obsolete')))
        files.sort()
        
        # empty dir guard: version dirs / filtered dirs can hold zero extractable files
        if not files:
            print(f'No extractable .i3 files under {file_path}; skipping.')
            return
        files = dedupe_files(files)

        # Group by simset dir, chunk each group; jobs = ceil(files_in_simset/n).
        by_simset = {}
        for f in files:
            simset = simset_of(f)
            if(not simset):
                print(f'No simset dir in {f}; skipping file.')
                continue
            by_simset.setdefault(simset, []).append(str(f))
        batch_list = []
        for group in by_simset.values():
            batch_list += [[str(x) for x in group[i:i+args.n]] for i in range(0, len(group), args.n)]

        # Every file goes to exactly one batch: no gaps, no repeats.
        _flat = [x for b in batch_list for x in b]
        assert len(_flat) == len(set(_flat)) == len(files), (
            f'batch list is not a partition of the input: {len(_flat)} slots, '
            f'{len(set(_flat))} unique, {len(files)} files')

        for i, batch in enumerate(batch_list):
            # per-batch GCD: files in one batch can still span energy-bin dirs of
            # one simset, and batches are sequential over the sorted list, so a
            # batch boundary can split a simset. Resolve from batch[0]'s path.
            # simset from the batch's first file drives out_file naming
            simset = simset_of(batch[0])
            # -g wins outright; else walk up: tree depth differs by production
            # year (2012 nests energy bins, 2018 does not), so probe each
            # ancestor for a GCD dir with this simset's file, else a lone
            # year-wide GeoCalib
            gcd = str(gcd_path) if gcd_path else None
            if gcd is None:
                for anc in list(Path(batch[0]).parents)[:6]:
                    cands = [anc / 'GCD' / f'Level3_{simset}_GCD.i3.gz']
                    if cands[0].exists():
                        gcd = str(cands[0]); break
                    geo = sorted(glob(str(anc / 'GCD' / '*.i3.gz')))
                    if len(geo) == 1:
                        gcd = geo[0]; break
                if not gcd:
                    print(f'No GCD found for simset {simset} (batch {i}); skipping batch.')
                    continue
            if args.test:
                batch = batch[:5]
            execs_dir = Path('./condor/npx4-execs').resolve()
            execs_dir.mkdir(parents=True, exist_ok=True)
            manifest_file = execs_dir / f'filelist_{sim_name}_{simset}_{i:03}_{os.getpid()}_{random.randint(0, 999999):06d}.txt'
            manifest_file.write_text('\n'.join(batch) + '\n')

            # Weak spot fix: include the sim set ID so batches from different
            # primaries in one extraction cannot overwrite each other.
            # Put --mc/--test tags before _{simset}_{i:03} so sim-converter's
            # split('_')[-2] still parses simset and rsplit('_', 1)[-1] gets batch.
            tags = []
            batch_exe = exe
            if args.mc:
                batch_exe = exe.replace('sim-extractor.py', 'sim-mc_extractor.py')
                tags.append('mc')
            if args.test:
                tags.append('test')
            tag_str = ('_' + '_'.join(tags)) if tags else ''
            out_file = f'{out_dir}/sim_{sim_name}{tag_str}_{simset}_{i:03}.npy'

            exelines = f'{batch_exe} -g {shlex.quote(gcd)} --file-list {shlex.quote(str(manifest_file))} -o {shlex.quote(out_file)}'
            
            pysubmit(exelines, outdir='./condor', test=args.test,
                      sublines=['request_memory = 12 GB'])

            if args.test:
                break


if __name__ == "__main__":

    p = argparse.ArgumentParser(
        description='Runs extractor.py on the cluster')
    p.add_argument('-c', '--composition', dest='composition', type=str,
        default='proton', choices=['proton','helium','oxygen','iron','all'],
        help='Composition you want to run over')
    p.add_argument('-n', '--n', dest='n', type=int,
        default=5000,
        help='Number of files to run per batch (sim-wrapper passes EVENTS_PER_BATCH/55)')
    p.add_argument('-o', '--out', dest='out_dir', type=str,
        default=f'/data/user/{getpass.getuser()}/sim',
        help='Output directory')
    p.add_argument('--mc', dest='mc',
        default=False, action='store_true',
        help='Extract energy information from generated sim files instead')
    p.add_argument('--test', dest='test',
        default=False, action='store_true',
        help='Option for running test off cluster')
    #Arguments added by yours truly!
    p.add_argument('-g', '--gcdPath', dest='gcd_path', type=str, default=None,
        help='Path to the GCD file')
    p.add_argument('-i', '--inputPath', dest='inp_path', type=str,
        help='Path to the input files')

    main(p.parse_args())