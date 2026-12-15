#!/bin/sh /cvmfs/icecube.opensciencegrid.org/py3-v4.4.2/icetray-start
#METAPROJECT icetray/v1.17.0
"""
Created on Thu Jun 28 13:33:40 2018

@author: fmcnally & Ethan Dorr ... and jstowers!!!

Extracts IceTop hit data to prepare for CR CNN

Previous cvmfs: /cvmfs/icecube.opensciencegrid.org/py2-v2/icetray-start
icerec/V05-01-06
"""

import argparse
import hashlib
import math

import numpy as np

from icecube import icetray
from icecube.icetray import I3Tray
from icecube.frame_object_diff.segments import uncompress as _uncompress_segment


def uncompress(tray, name, files=None):
    # Newer productions (IC86.2018+) ship full geometry frames instead of
    # I3GeometryDiff; the stock uncompress segment KeyErrors on them. Detect
    # the layout from the first file and only add the segment when needed.
    from icecube import dataio
    from icecube.icetray import I3Frame
    needs_diff = False
    # peek: the GCD file and/or the first data file may carry geometry diffs
    # (Level3_*_GCD files are diff-only); if EITHER does, uncompress must run
    for f in (files or []):
        peek = dataio.I3File(f)
        try:
            while peek.more():
                fr = peek.pop_frame()
                if fr.Stop == I3Frame.Geometry:
                    if 'I3GeometryDiff' in fr:
                        needs_diff = True
                    break
        finally:
            if hasattr(peek, 'close'):
                peek.close()
            del peek
        if needs_diff:
            break
    if needs_diff:
        _uncompress_segment(tray, name)



def get_omkey(om):
    return '%02i%02i' % (om.string, om.om)


# One digest per event payload, per job. Two rows with the same detector payload
# are the same shower whatever the run/event ID says; a reused ID with a
# different payload is a different event and is kept.
_SEEN = set()
_DROPPED = [0]


def payload_key(data):
    '''Digest of the HLC/SLC charge and time maps, or None when all are empty.'''
    h = hashlib.blake2b(digest_size=8)
    empty = True
    for pair in data:
        for d in pair:
            for om in sorted(d):
                v = d[om]
                h.update(om.encode())
                h.update(np.float32(v if math.isfinite(v) else float('nan')).tobytes())
            if d:
                empty = False
    return None if empty else h.digest()


# Find the maximum charge pulse for a particular DOM that does not have a NaN or inf value associated with it
def find_max_q(om, pulses):
    max_q, max_idx = float('-inf'), None
    for i, pulse in enumerate(pulses):
        if pulse.charge > max_q and math.isfinite(pulse.charge) and math.isfinite(pulse.time):
            max_q, max_idx = pulse.charge, i
    return max_idx


class extraction(icetray.I3ConditionalModule):
    def __init__(self, context):
        icetray.I3ConditionalModule.__init__(self, context)

        # Detector parameters
        self.AddParameter('position',        'position of tanks', None)
        self.AddParameter('gain',            'high/low gain of DOM', None)

        # Event-specific parameters
        self.AddParameter('charge_HLC',      'HLC charge deposit values', None)
        self.AddParameter('charge_SLC',      'SLC charge deposit values', None)
        self.AddParameter('time_HLC',        'HLC time deposit values', None)
        self.AddParameter('time_SLC',        'SLC time deposit values', None)
        self.AddParameter('file_info',       'run ID and event ID', None)
        self.AddParameter('energy',          'energy of primary', None)
        self.AddParameter('comp',            'composition of primary', None)
        self.AddParameter('dir',             'direction of primary', None)
        self.AddParameter('plane_dir',       'direction of plane fit', None)
        self.AddParameter('laputop_dir',     'direction of laputop fit', None)
        self.AddParameter('small_dir',       'direction of laputop small fit', None)

        # Cuts
        self.AddParameter('passed_STA5',     'whether the event passes the STA5 filter', None)
        self.AddParameter('uncontained_cut', 'whether the event passes the uncontained cut', None)
        self.AddParameter('quality_cut',     'whether the event passes the quality cut', None)


    def Configure(self):
        # Detector parameters
        self.position        = self.GetParameter('position')
        self.gain            = self.GetParameter('gain')
        # Event-specific parameters
        self.charge_HLC      = self.GetParameter('charge_HLC')
        self.charge_SLC      = self.GetParameter('charge_SLC')
        self.time_HLC        = self.GetParameter('time_HLC')
        self.time_SLC        = self.GetParameter('time_SLC')
        self.file_info       = self.GetParameter('file_info')
        self.energy          = self.GetParameter('energy')
        self.comp            = self.GetParameter('comp')
        self.direction       = self.GetParameter('dir')
        self.plane_dir       = self.GetParameter('plane_dir')
        self.laputop_dir     = self.GetParameter('laputop_dir')
        self.small_dir       = self.GetParameter('small_dir')

        # Cuts
        self.passed_STA5     = self.GetParameter('passed_STA5')
        self.uncontained_cut = self.GetParameter('uncontained_cut')
        self.quality_cut     = self.GetParameter('quality_cut')


    def Geometry(self, frame):
        self.geometry = frame['I3Geometry']
        self.PushFrame(frame)


    def Calibration(self, frame):
        self.calibration = frame['I3Calibration']
        self.PushFrame(frame)


    def DetectorStatus(self, frame):
        status = frame['I3DetectorStatus']
        # Extract info on tank positions
        self.omList = []
        tankx, tanky, gain = {},{},{}

        # Build station geometry, including gain
        for station_id in self.geometry.stationgeo:
            station = self.geometry.stationgeo[station_id]
            for tank in station:
                for om in tank.omkey_list:
                    omstr = get_omkey(om)
                    # Code fails at (39,61) (DOM not functional?)
                    # ^ Well, it does show up in the Bad DOMs list
                    try: gain[omstr] = str(status.dom_status[om].dom_gain_type)
                    except KeyError: 
                        continue
                    self.omList += [omstr]
                    tankx[omstr] = tank.position.x
                    tanky[omstr] = tank.position.y

        self.gain[:] = [gain]
        self.position[:] = [tankx, tanky]
        self.PushFrame(frame)


    def Physics(self, frame):
        # Must have 3 hits
        sta3 = next((k for k in ('IceTopSTA3_12', 'IceTopSTA3_13') if k in frame['QFilterMask']), None)
        sta5 = next((k for k in ('IceTopSTA5_12', 'IceTopSTA5_13') if k in frame['QFilterMask']), None)
        if sta3 is None or not frame['QFilterMask'][sta3].condition_passed:
            self.PushFrame(frame)
            return

        data = [[{}, {}], [{}, {}]]
        slc = next((k for k in ('OfflineIceTopSLCTankPulses', 'OfflineIceTopSLCVEMPulses') if k in frame), None)
        pulse_frames = ['OfflineIceTopHLCTankPulses', slc]
        for i, (data_pair, pulse_frame) in enumerate(zip(data, pulse_frames)):
            if pulse_frame is None or pulse_frame not in frame:
                continue
            pulse_map = frame[pulse_frame]
            for om, pulses in pulse_map.items():
                pulse_max_index = find_max_q(om, pulses)
                if pulse_max_index is None:
                    continue
                pulse = pulses[pulse_max_index]
                omstr = get_omkey(om)
                data_pair[0][omstr] = pulse.charge
                data_pair[1][omstr] = pulse.time

        key = payload_key(data)
        if key is None:
            # No usable payload: every pulse had a non-finite charge or time. Fall
            # back to the event ID so a repeated frame still drops. 0 such events in
            # 22,897 sampled across 2012/2013/2014/2018.
            hdr = frame['I3EventHeader']
            key = 'id:%06i_%06i' % (hdr.run_id, hdr.event_id)
        if key in _SEEN:
            _DROPPED[0] += 1
            self.PushFrame(frame)
            return
        _SEEN.add(key)

        atts = [[self.charge_HLC, self.time_HLC], [self.charge_SLC, self.time_SLC]]
        for att_pair, data_pair in zip(atts, data):
            for att, val in zip(att_pair, data_pair):
                att.append(val)

        # Event identification
        self.event_header = frame['I3EventHeader']
        RunID = self.event_header.run_id
        EventID = self.event_header.event_id
        ID = '%06i_%06i' % (RunID, EventID)
        self.file_info.append(ID)

        # Primary information
        primary = frame['MCPrimary']
        self.energy += [primary.total_energy]
        self.comp += [primary.type_string]
        self.direction += [[primary.dir.theta, primary.dir.phi]]

        plane_reco = [None, None]
        if 'ShowerPlane' in frame:
            planeFit = frame['ShowerPlane']
            if planeFit.fit_status.name == 'OK':
                plane_reco = [planeFit.dir.theta, planeFit.dir.phi]
        self.plane_dir.append(plane_reco)

        lap_reco = [None, None]
        small_reco = [None, None]
        if 'Laputop' in frame:
            laputopFit = frame['Laputop']
            check = laputopFit.fit_status.name == 'OK'
            if check:
                lap_reco = [laputopFit.dir.theta, laputopFit.dir.phi]
            # Additionally extract small shower reco if Laputop fails
            smallFit = laputopFit if check else (frame['LaputopSmall'] if 'LaputopSmall' in frame else None)
            if smallFit is not None and smallFit.fit_status.name == 'OK':
                small_reco = [smallFit.dir.theta, smallFit.dir.phi]
        self.laputop_dir.append(lap_reco)
        self.small_dir.append(small_reco)

        # Data/Quality cuts
        if sta5 is not None:
            self.passed_STA5 += [frame['QFilterMask'][sta5].condition_passed]
        else:
            self.passed_STA5 += [sta3 is not None and frame['QFilterMask'][sta3].condition_passed]
        if 'IT73AnalysisIceTopQualityCuts' in frame:
            cuts = frame['IT73AnalysisIceTopQualityCuts']
            self.uncontained_cut += [cuts['IceTop_StandardFilter'] and not cuts['IceTopMaxSignalInside']]
        else:
            self.uncontained_cut += [sta3 is not None and frame['QFilterMask'][sta3].condition_passed]
        if 'IT73AnalysisIceTopQualityCuts' in frame and 'Laputop' in frame:
            self.quality_cut += [all(frame['IT73AnalysisIceTopQualityCuts'].values()) and np.pi - frame['Laputop'].dir.theta <= 40 * np.pi/180]
        else:
            self.quality_cut += [sta3 is not None and frame['QFilterMask'][sta3].condition_passed]

        self.PushFrame(frame)
        return


if __name__ == "__main__":

    l3sim = '/data/ana/CosmicRay/IceTop_level3/sim/IC86.2012'
    default_gcd = '%s/GCD/Level3_12360_GCD.i3.gz' % l3sim
    default_file = '%s/oldstructure/12360/Level3_IC86.2012_12360_Run012079.i3.gz' % l3sim

    parser = argparse.ArgumentParser(
        description='Extracts information for use with CR CNN energy reco')
    parser.add_argument('-g', '--gcd', dest='gcdFile', 
        default=default_gcd)
    parser.add_argument('-f', '--files', dest='files', nargs='*',
        default=None,
        help='List of input files to run over')
    parser.add_argument('--file-list', dest='file_list', type=str,
        default=None,
        help='Path to file containing newline-separated input .i3 files')
    parser.add_argument('-o', '--out', dest='out',
        help='Output file name')
    args = parser.parse_args()

    data_files = []
    if args.file_list:
        with open(args.file_list) as fh:
            data_files.extend(line.strip() for line in fh if line.strip())
    if args.files:
        data_files.extend(args.files)
    if not data_files:
        data_files = [default_file]

    probe_files = ([args.gcdFile] if args.gcdFile else []) + [data_files[0]]
    all_files = ([args.gcdFile] if args.gcdFile else []) + data_files

    kwargs = ['position', 'gain', # Detector parameters
              'charge_HLC', 'charge_SLC', 'time_HLC', 'time_SLC', # DOM data
              'file_info', 'energy', 'comp', 'dir', 'plane_dir', 'laputop_dir', 'small_dir', # Event info
              'passed_STA5', 'uncontained_cut', 'quality_cut'] # Cuts
    data = {k:[] for k in kwargs}

    tray = I3Tray()
    tray.AddModule('I3Reader','reader', FileNameList=all_files)
    tray.AddSegment(uncompress, 'uncompress', files=probe_files)
    tray.AddModule(extraction, **data)
    tray.Execute()

    if _DROPPED[0]:
        print(f'dropped {_DROPPED[0]} duplicate event(s) within this job')
    np.save(args.out, data)
