from __future__ import annotations

import os
from collections import defaultdict
from glob import glob
import shutil
from typing import Any
from warnings import catch_warnings, filterwarnings 

import numpy as np

ASSESSMENT_SPLIT = 0.1

########################################################################################################################
#
# USEFUL MATHEMATICAL OPERATIONS
#
########################################################################################################################

def mod_log(n: np.ndarray[int | float]):
    '''Modified logarithm convenient for dealing with zeros and maintaining sign.'''
    return np.sign(n) * np.log10(np.abs(n) + 1)

def mod_ilog(n: np.ndarray[int | float]):
    """Modified logarithm convenient for dealing with zeros and maintaining sign. \\
    This function modifies the input in-place."""
    np.multiply(np.sign(n), np.log10(np.abs(n) + 1), out=n)


def r_log(m: np.ndarray[int | float]):
    '''Modified antilogarithm convenient for dealing with zeros and maintaining sign.'''
    with np.errstate(over='ignore'):
        return np.sign(m) * (10**np.abs(m) - 1)

def r_ilog(m: np.ndarray[int | float]):
    """Modified antilogarithm convenient for dealing with zeros and maintaining sign. \\
    This function modifies the input in-place."""
    np.multiply(np.sign(m), (np.power(10, np.abs(m)) - 1), out=m)


########################################################################################################################
#
# FUNCTIONS ASSOCIATED WITH LOADING DETECTOR ARRAY DATA AND EVENT PARAMETERS
#
########################################################################################################################

_TWIN_CHECKED: set[str] = set()


def check_twins(simdata_folder_path: str) -> None:
    '''Refuses a dataset whose converted rows are not all distinct.

    sim-converter drops exact payload twins and records one digest per written
    row in _twin_digests.npy, so the row count must equal the census length.
    A dataset converted before that guard has no census: warn, or raise when
    DEDUPE_STRICT is set.
    '''

    if simdata_folder_path in _TWIN_CHECKED:
        return

    # Same real file listed twice (a symlinked mirror, or a set built by linking
    # one dataset in twice). Cheap stat check, needs no census: this is the exact
    # shape that produced the 2.0x mix build.
    icetop_path = os.path.join(simdata_folder_path, 'icetop')
    inodes = {}
    for f in glob(os.path.join(icetop_path, 'icetop_*.npy')):
        st = os.stat(f)
        key = (st.st_dev, st.st_ino)
        assert key not in inodes, (
            f'{simdata_folder_path}: {os.path.basename(f)} and '
            f'{os.path.basename(inodes[key])} are the same file. '
            'The dataset links one file twice, so every event in it is doubled.')
        inodes[key] = f

    census_path = os.path.join(simdata_folder_path, '_twin_digests.npy')
    if not os.path.exists(census_path):
        msg = (f'{simdata_folder_path}: no duplicate census (_twin_digests.npy). '
               'Converted before the dedupe guard, or converted with -o param.')
        # Unverifiable is not the same as clean. Refuse by default; the escape
        # hatch exists only for reading pre-guard sets on purpose.
        if not os.environ.get('DEDUPE_ALLOW_UNCENSUSED'):
            raise Exception(msg + ' Re-convert with --overwrite.')
        print('WARNING: ' + msg)
        _TWIN_CHECKED.add(simdata_folder_path)
        return

    rows = sum(np.load(f, mmap_mode='r').shape[0] for f in glob(os.path.join(icetop_path, 'icetop_*.npy')))
    census = len(np.load(census_path))
    assert rows == census, (
        f'{simdata_folder_path}: {rows} converted rows but {census} distinct payloads. '
        'Duplicate events are on disk. Re-convert with --overwrite.')

    # Only a dataset that passed is remembered. Marking it up front would let a
    # retry after a caught failure skip the check entirely.
    _TWIN_CHECKED.add(simdata_folder_path)


def files(simdata_folder_path: str, data: str, composition: str = 'pf', test: bool = False) -> list[str]:
    '''Loads subset of desired data from given folder path based on composition.'''

    simdata_data_path = os.path.join(simdata_folder_path, data)
    if data == 'icetop':
        check_twins(simdata_folder_path)

    # Ensure that a directory is actually found
    assert os.path.exists(simdata_data_path), f'Could not find simulation data folder: {simdata_data_path}'

    # Mapping of nuclei to IceCube Simulation IDs
    composition_aliases = {'p':'12360', 'h':'12630', 'o':'12631', 'f':'12362'}
    alias_list = [composition_aliases[nucleus] for nucleus in composition]

    composition_files = []
    for alias in sorted(alias_list):
        filenames = sorted(glob(os.path.join(simdata_data_path, f'{data}_{alias}_*.npy')))[:1 if test else None]
        composition_files.extend(filenames)

    return composition_files


### DETECTOR ARRAY DATA ###

def load_detector_array(filepaths: list[str]) -> np.ndarray:
    '''Loads data provided by IceTop detectors. Returns numpy ndarray.'''

    # Load times and memory usage can be greatly reduced by pre-allocating
    # space for the detector array. The entire sequence takes a fraction of
    # a second to compute, so we don't have to hard-code the length, which
    # may (will) change during the course of the project.
    if not filepaths:
        raise ValueError('load_detector_array received an empty filepaths list.')

    if not filepaths:
        raise ValueError('load_detector_array received an empty filepaths list.')

    num_events = 0
    for filepath in filepaths:
        composition_data = np.load(filepath, mmap_mode='r')
        num_events += composition_data.shape[0]
    else:
        detector_shape = composition_data.shape[1:]

    detector_array = np.empty((num_events,) + detector_shape, dtype=np.float32) # Pre-allocate

    # Replace the pre-allocated data in place, 100k events at a time.
    # A full np.load() holds the float64 file whole and OOMs 16 GB kernels.
    start_idx = 0
    for filepath in filepaths:
        composition_data = np.load(filepath, mmap_mode='r')
        n = composition_data.shape[0]
        for c0 in range(0, n, 100_000):
            c1 = min(c0 + 100_000, n)
            detector_array[start_idx + c0 : start_idx + c1] = composition_data[c0:c1]
        start_idx += n

    return detector_array

def iter_slabs(filepath: str, slab_events: int = 100_000, dtype: str | None = 'float32'):
    '''Yields (start row, slab) for one .npy file without loading it whole.

    A full np.load(mmap) makes the page cache count against kernel RSS (~10 GB
    on snow2018 batches). Seek and fromfile read the same bytes at ~4 GB.

    dtype casts each slab on the way out. Pass None to keep the file's own
    dtype, which is what a result must match when it is compared against a
    whole-file computation.
    '''

    with open(filepath, 'rb') as fh:
        version = np.lib.format.read_magic(fh)
        shape, fortran_order, file_dtype = np.lib.format._read_array_header(fh, version)
        assert not fortran_order, f'Fortran-ordered .npy files are not supported by iter_slabs: {filepath}'
        offset = fh.tell()
        row_bytes = int(np.prod(shape[1:])) * file_dtype.itemsize
        for start in range(0, shape[0], slab_events):
            count = min(slab_events, shape[0] - start)
            fh.seek(offset + start * row_bytes)
            slab = np.fromfile(fh, dtype=file_dtype, count=count * int(np.prod(shape[1:])))
            slab = slab.reshape(count, *shape[1:])
            yield start, slab if dtype is None else slab.astype(dtype)


def get_detector_inputs(simdata_folder_path: str, infill: bool, composition: str = 'pf', test: bool = False) -> dict[str, np.ndarray]:
    '''Loads detector inputs of desired composition. Returns a dictionary mapping input names to numpy ndarrays.'''

    # Prepare IceTop files/data
    icetop_files = files(simdata_folder_path, 'icetop', composition=composition, test=test)
    detector_inputs = {'icetop': load_detector_array(icetop_files)}

    # Prepare Infill files/data, if specified
    if infill:
        infill_files = files(simdata_folder_path, 'infill', composition=composition, test=test)
        detector_inputs.update({'infill': load_detector_array(infill_files)})
    
    return detector_inputs


### EVENT PARAMETERS ###

def load_event_parameters(composition_files: list[str]) -> dict[str, np.ndarray]:
    '''Returns event parameters as a dictionary mapping strings to numpy arrays'''

    # Accumulate raw pieces per key, then join once. list(+=) boxes every
    # event as a python object (~minutes on 7.8M-event sets); concat of the
    # per-file arrays is C-speed.
    pieces = defaultdict(list)
    for composition_file in composition_files:
        composition_data = np.load(composition_file, allow_pickle=True).item()
        for key, key_data in composition_data.items():
            pieces[key].append(key_data)

    event_parameters = {}
    for key, parts in pieces.items():
        # Lists of scalars (file_info) and lists of 2D arrays (dir) both
        # pass through np.asarray + concatenate; swap for structured dtypes if a
        # future key mixes shapes within one file.
        parts = [np.asarray(p) for p in parts]
        event_parameters[key] = np.concatenate(parts) if len(parts) > 1 else parts[0]

    return event_parameters


def get_event_parameters(simdata_folder_path: str, composition: str = 'pf', test: bool = False) -> dict[str, np.ndarray]:
    '''Loads event parameters of desired composition. Returns a dictionary mapping parameter names to numpy ndarrays.'''

    # Prepare event parameter files/data
    event_files = files(simdata_folder_path, 'event_parameters', composition=composition, test=test)

    # Unpickling costs the same however it is done, so cache the merged arrays
    # as plain .npy and mmap them on later calls. The name hashes source names
    # and sizes, so a reconversion drops the cache.
    import hashlib
    tag = hashlib.md5('|'.join(f'{os.path.basename(f)}:{os.path.getsize(f)}' for f in event_files).encode()).hexdigest()[:12]
    cache_dir = os.path.join(simdata_folder_path, 'event_parameters', f'_merged_{composition}_{tag}')

    if os.path.isdir(cache_dir):
        event_parameters = {}
        for f in glob(os.path.join(cache_dir, '*.npy')):
            name = os.path.basename(f)[:-4]
            try:
                event_parameters[name] = np.load(f, mmap_mode='r')
            except ValueError:
                # Object-dtype keys (dir etc) can't mmap; load straight
                event_parameters[name] = np.load(f, allow_pickle=True)
        # 4 GB kernel: float64 dirs/energies are plot/cut precision only; f32 halves RSS
        for name, arr in event_parameters.items():
            if getattr(arr, 'dtype', None) == np.float64:
                event_parameters[name] = arr.astype(np.float32)
        return event_parameters

    event_parameters = load_event_parameters(event_files)
    for name, arr in event_parameters.items():
        if getattr(arr, 'dtype', None) == np.float64:
            event_parameters[name] = arr.astype(np.float32)
        elif getattr(arr, 'dtype', None) == object and name.endswith('_dir'):
            # Object-dtype dir arrays cannot mmap and unpickle into Python lists,
            # which costs ~10x RAM on every notebook load. [None, None] -> NaN.
            event_parameters[name] = np.asarray(
                [[np.nan, np.nan] if (r is None or r[0] is None) else r for r in arr],
                dtype=np.float32)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        for key, arr in event_parameters.items():
            np.save(os.path.join(cache_dir, key), arr)
    except OSError:
        # Read-only simdata mount -> cache silently unavailable, still correct
        shutil.rmtree(cache_dir, ignore_errors=True)

    return event_parameters


### BOTH DETECTOR ARRAY DATA AND EVENT PARAMETERS ### 

def get_preprocessed(simdata_folder_path: str, infill: bool, composition: str = 'pf', test: bool = False) -> tuple[dict[str, np.ndarray]]:
    '''Loads both detector inputs and event parameters of desired composition.'''
    detector_inputs = get_detector_inputs(simdata_folder_path, infill, composition=composition, test=test)
    event_parameters = get_event_parameters(simdata_folder_path, composition=composition, test=test)

    return detector_inputs, event_parameters


########################################################################################################################
#
# FUNCTIONS ASSOCIATED WITH TRANSFORMING DETECTOR ARRAY DATA
#
# ASSUMPTIONS: 
#   1) Detector array data is stored in the following format: (num_events, detector_array_shape, channels).
#      1a) detector_array_shape can be a scalar (infill) or a tuple (icetop). What matters is the channels.
#   2) There are 8 channels, and they are in the following order: (q1h, q1s, q2h, q2s, t1h, t1s, t2h, t2s).
#      2a) q/t -> charge/time | 1/2 -> tank1/tank2 | h/s -> hard local coincidence / soft local coincidence
#      2b) If you are having trouble visualizing this 4-dimensional data structure, it is essentially a row
#          of rank three tensors, which themselves can be visualized as rectangular prisms.
#
# TODO: Rename
#
########################################################################################################################

def data_prep(detector_inputs: dict[str, np.ndarray], prep: dict[str, Any]):
    '''Augments and prepares raw data for model input'''

    minimums = {
        'charge': None,
        'time': 7023.3447265625
    }
    maximums = {
        'charge': 3.949448997609407,
        'time': 35047.6552734375
    }

    # Create slices to keep track of which channels are charge and time
    layer_slices = {'charge': np.s_[:2], 'time': np.s_[-2:]}

    # Ensure prep dictionary contains all keys required for data preparation
    required_keys = ['infill', 'clc', 'sta5', 'q', 't', 't_shift', 'q_clip', 't_clip', 'normed']
    assert all(key in prep for key in required_keys), 'Error: one or more required keys missing from prep arguments.'

    def merge_tank_layers(array: np.ndarray) -> np.ndarray:
        '''Merges tank layers depending on whether soft local coincidences are being analyzed'''

        if prep['clc']:
            # Want locations of maximum charge pulses
            out = np.empty(array.shape[:-1] + (4,), dtype=array.dtype)
            tank1mask = array[..., 0] > array[..., 1]
            tank2mask = array[..., 2] > array[..., 3]

            # Populate preallocated output in-place to avoid intermediate array copies
            out[..., 0] = array[..., 1]
            np.copyto(out[..., 0], array[..., 0], where=tank1mask)
            out[..., 1] = array[..., 3]
            np.copyto(out[..., 1], array[..., 2], where=tank2mask)
            out[..., 2] = array[..., 5]
            np.copyto(out[..., 2], array[..., 4], where=tank1mask)
            out[..., 3] = array[..., 7]
            np.copyto(out[..., 3], array[..., 6], where=tank2mask)

            return out

        else:
            # Return an independent copy excluding soft local coincidences
            return array[..., ::2].copy()
        
    def merge_qt_layers(array: np.ndarray) -> np.ndarray:
        '''Merges charge and time values. Options are: None, False, "mean", "sum", "product", "min", or "max"'''

        ignore_values = {'mean':np.nan, 'min':np.inf, 'max':-np.inf}
        for layer_type, merge_type in zip(layer_slices.keys(), (prep['q'], prep['t'])):
            # Options for combining: do nothing, remove layers, mean, sum, product, min, max
            assert merge_type in (
                None, False, 'mean', 'sum', 'product', 'min', 'max'
            ), f'Unexpected argument for {layer_type} layer merge type, received {merge_type}.'

            # Do nothing
            if merge_type == None:
                continue
            # Remove layers
            elif merge_type == False:
                array = np.delete(array, layer_slices[layer_type], axis=-1)
                continue

            # Converts zeros to special values on charge or time layers for mean/min/max functions
            if merge_type in ignore_values.keys():
                array[..., layer_slices[layer_type]][
                    array[..., layer_slices[layer_type]] == 0
                ] = ignore_values[merge_type]

            # Mean requires special conversion back (since np.nan != np.nan)
            if merge_type == 'mean':
                # Special warning is given when all values in a mean calculation are np.nan
                # Returns np.nan, so we can ignore - math works out
                with catch_warnings():
                    filterwarnings('ignore', category=RuntimeWarning, message='Mean of empty slice')
                    merged_layer =  np.nanmean(array[..., layer_slices[layer_type]], axis=-1, keepdims=True)
                merged_layer[merged_layer != merged_layer] = 0 # Remember np.nan != np.nan
            elif merge_type == 'sum':
                merged_layer = np.sum(array[..., layer_slices[layer_type]], axis=-1, keepdims=True)
            elif merge_type == 'product':
                merged_layer = np.prod(array[..., layer_slices[layer_type]], axis=-1, keepdims=True)
            elif merge_type == 'min':
                merged_layer = np.amin(array[..., layer_slices[layer_type]], axis=-1, keepdims=True)
            elif merge_type == 'max':
                merged_layer = np.amax(array[..., layer_slices[layer_type]], axis=-1, keepdims=True)

            # Convert zeros back
            if merge_type in ['min','max']:
                merged_layer[merged_layer == ignore_values[merge_type]] = 0

            # Maintain channel order
            if layer_type == 'charge':
                array = np.concatenate((merged_layer, np.delete(array, layer_slices[layer_type], axis=-1)), axis=-1)
            elif layer_type == 'time':
                array = np.concatenate((np.delete(array, layer_slices[layer_type], axis=-1), merged_layer), axis=-1)

        return array

    def update_layer_slices(layer_slices: dict[str, np.s_]) -> dict[str, np.s_]:
        '''Returns updated layer slices after the potential merging of charge/time layers'''

        if prep['q']:
            layer_slices['charge'] = np.s_[:1]
        if prep['t']:
            layer_slices['time'] = np.s_[-1:]

        return layer_slices

    def log_charge(array: np.ndarray) -> np.ndarray:
        '''Takes modified logarithm of charge layers and returns array'''

        if prep['q'] != False:
            mod_ilog(array[..., layer_slices['charge']])

        return array

    def clip_charge(array: np.ndarray) -> np.ndarray:
        '''Clips the top charge values to not exceed the maximum charge'''

        if prep['q'] == False or not prep['q_clip']: return array

        # Clip all charge values that are greater than the heuristic maximum charge
        np.clip(array[..., layer_slices['charge']], None, maximums['charge'],
                out=array[..., layer_slices['charge']])

        return array

    def clip_time(array: np.ndarray) -> np.ndarray:
        '''Clips the top time values to not exceed the maximum time'''

        if prep['t'] == False or not prep['t_clip']: return array

        # Clip all time values that are greater than the heuristic maximum time
        np.clip(array[..., layer_slices['time']], None, maximums['time'],
                out=array[..., layer_slices['time']])
        
        return array
    
    def shift_time(array: np.ndarray) -> np.ndarray:
        '''Shifts all time values such that the smallest nonzero time is shifted to zero'''

        if prep['t'] == False or not prep['t_shift']: return array

        # Subtract nonzero minimum time from all nonzero times across all time layers
        t = array[..., layer_slices['time']]
        np.subtract(t, minimums['time'], out=t, where=(t != 0))

        return array

    def normalize(array: np.ndarray) -> np.ndarray:
        '''Normalizes charge/time data to be within the range [0,1]'''

        if not prep['normed']:
            return array

        # Normalize charge and time layers
        for layer_type, merge_type in zip(layer_slices.keys(), (prep['q'], prep['t'])):
            if merge_type == False:
                continue

            # Normalize values between the range [0,1] by dividing by the maximum value
            array[..., layer_slices[layer_type]] /= maximums[layer_type]

        return array
    
    # Merge tank layers based on whether we are analyzing soft local coincidences
    for detector_name, detector_input in detector_inputs.items():
        detector_inputs[detector_name] = merge_tank_layers(detector_input)

    # Merge charge and time layers with options specified in CONFIG
    for detector_name, detector_input in detector_inputs.items():
        detector_inputs[detector_name] = merge_qt_layers(detector_input)

    # Update respective layer slices if either charge/time layers are merged
    layer_slices = update_layer_slices(layer_slices)

    # Take modified logarithm of charge values
    for detector_name, detector_input in detector_inputs.items():
        detector_inputs[detector_name] = log_charge(detector_input)

    # Clip charge values to not exceed some maximum value
    for detector_name, detector_input in detector_inputs.items():
        detector_inputs[detector_name] = clip_charge(detector_input)

    # Clip time values to not exceed some maximum value
    for detector_name, detector_input in detector_inputs.items():
        detector_inputs[detector_name] = clip_time(detector_input)

    # Shift time values such that minimum falls at zero
    for detector_name, detector_input in detector_inputs.items():
        detector_inputs[detector_name] = shift_time(detector_input)

    # Normalize detector data
    for detector_name, detector_input in detector_inputs.items():
        detector_inputs[detector_name] = normalize(detector_input)
    
    return detector_inputs


########################################################################################################################
#
# FUNCTIONS ASSOCIATED WITH CUTTING EVENTS FROM THE OVERALL DATASET
#
########################################################################################################################

# TODO: Rename (does a lot more than training/assessment)
def get_training_assessment_cut(event_parameters: dict[str, np.ndarray], mode: str | None, prep: dict[str, Any]) -> np.ndarray:
    '''Returns a cut based on whether the user is training or assessing a model'''

    # Make sure user selects a valid mode
    assert mode in ['training', 'assessment', None], f'Invalid mode choice, received {mode}'

    # Ensure prep dictionary contains all keys required for cutting data
    required_keys = ['sta5', 'reco']
    assert all(key in prep for key in required_keys), 'Error: one or more required keys missing from prep arguments.'

    # Get number of events from an arbitrary key
    num_events = event_parameters['file_info'].shape[0]

    # Used for testing/debugging/statistics
    if mode is None:
        return np.full(num_events, True)

    # Create the same randomized cut each time without mutating global numpy RNG state
    # Seed is arbitrary - what's important is that it's set and never changed
    rng = np.random.RandomState(1148)

    # Create training cut
    cut = rng.rand(num_events) > ASSESSMENT_SPLIT
    # Assessment cut is the complement of the training cut
    if mode == 'assessment':
        cut = np.logical_not(cut)

    # Optionally remove events that do not pass the STA5 filter
    if prep['sta5']:
        cut *= event_parameters['passed_STA5']
        
    # Filter NaNs from directional reconstruction data if used
    if prep['reco']:
        assert prep['reco'] in ['plane', 'laputop', 'small'], f"Invalid reco choice, received {prep['reco']}"
        cut *= ~np.isnan(event_parameters[f"{prep['reco']}_dir"].transpose()[0].astype('float32'))

    return cut
    

def get_cuts(data_cut: np.ndarray, event_parameters: dict[str, np.ndarray], cut_str: str):
    '''Returns a cut for reconstructed parameter and a cut for true parameter'''
    available_cuts = {'Uncut', 'Uncontained', 'Quality'}
    cut_str = cut_str.title()
    assert cut_str in available_cuts, f'Bad cut! Options are {available_cuts}'

    # No Cut
    if cut_str == 'Uncut':
        return np.full(np.sum(data_cut), True), data_cut
    # Uncontained Cut
    if cut_str == 'Uncontained':
        return event_parameters['uncontained_cut'][data_cut], data_cut * event_parameters['uncontained_cut']
    # Quality Cut
    if cut_str == 'Quality':
        return event_parameters['quality_cut'][data_cut], data_cut * event_parameters['quality_cut']