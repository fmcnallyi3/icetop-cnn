#!/bin/sh /cvmfs/icecube.opensciencegrid.org/py3-v4.4.2/icetray-start
import sys, glob
from icecube import dataio

roots = [
    '/data/ana/CosmicRay/IceTop_level3/sim/IC86.2012/SIBYLL2.1/p/12360_v1',
    '/data/ana/CosmicRay/IceTop_level3/sim/IC86.2012/SIBYLL2.1/He/12630_v1',
    '/data/ana/CosmicRay/IceTop_level3/sim/IC86.2012/SIBYLL2.1/O/12631_v1',
    '/data/ana/CosmicRay/IceTop_level3/sim/IC86.2012/SIBYLL2.1/Fe/12362_v1',
]
for r in roots:
    fs = sorted(glob.glob(r + '/**/*.i3*', recursive=True))[:3]
    tot = 0
    for f in fs:
        n = 0
        try:
            for fr in dataio.I3File(f):
                n += 1
        except Exception as e:
            print('  ERR', type(e).__name__, str(e)[:60])
        print(f'  {f.split("/")[-1][:52]:52s} frames={n}')
        tot += n
    print(f'{r.split("/")[-1]}: mean={tot/max(1,len(fs)):.1f} frames/file over {len(fs)} files')
