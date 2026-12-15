#!/usr/bin/env python3

import argparse
import getpass
import os
import numpy as np
import sys
from glob import glob

import utils

ERROR_ENVIRONMENT_NOT_ACTIVATED = 'Virtual environment not activated. Activate with the command "icetop-cnn"'
ERROR_ARCHITECTURE_NOT_FOUND = f'Model architecture not found in "architectures" folder. Please check for typos.'
ERROR_MODEL_ALREADY_FOUND = 'Model folder already found with this name, but it is incomplete.\n'\
    '  This indicates a model with that name may be currently training.\n'\
    '  You can check your active jobs with "condor_q" when logged on to the submitter.\n'\
    '  At your own risk, re-run with the "--overwrite" flag to overwrite existing data.'

# Check that the environment has been activated
# Not necessary to check if ran on the cluster
# Should check first before the rest of the code is parsed
# default to the checkout this script lives in; env only overrides
ICETOP_CNN_DIR = os.getenv('ICETOP_CNN_DIR') or os.path.dirname(os.path.abspath(__file__))
venv_path = os.path.join(ICETOP_CNN_DIR, '.venv')
assert os.getenv('VIRTUAL_ENV'), ERROR_ENVIRONMENT_NOT_ACTIVATED


ICETOP_CNN_DATA_DIR = os.getenv('ICETOP_CNN_DATA_DIR') or f'/data/user/{os.environ.get("USER", getpass.getuser())}/icetop-cnn'
ICETOP_CNN_SCRATCH_DIR = os.getenv('ICETOP_CNN_SCRATCH_DIR') or f'/scratch/{getpass.getuser()}/icetop-cnn'
LOGS_DIR = os.path.join(ICETOP_CNN_SCRATCH_DIR, 'condor', 'logs')

def request_gb(n_events):
    '''Returns (peak_gb, request_gb) for a dataset with n_events rows.

    Two bands cover the measured peaks (2.4-9.8 GB over 1.1M-7.8M events).
    The request goes to the next 4 GB slot.
    '''
    peak_gb = max(4.4 if n_events < 3e6 else 9.8, 2.5 + n_events * 800 / 1e9)
    return peak_gb, max(8, int((peak_gb + 3.99) // 4 * 4))


def _extra_env(args):
    '''Returns extra NAME='value' pairs from -Xe, each with a leading space.'''
    out = ''
    for name, value in args.trainer_set_env:
        if '"' in name or "'" in name:
            raise RuntimeError(f'Invalid environment variable name "{name}"')
        out += f" {name}='{value}'"
    return out


def main(args):
    '''Submission script for training models on the cluster'''

    # None: something went wrong, terminate program and display error
    # False: restore a model and continue training
    # True: overwrite whatever data may exist
    new_model: bool | None = get_model_origin(args)
    if new_model is None: return

    # Check if the user is okay overwriting files if a new model is being trained
    if new_model and not ok_to_overwrite_files(args): return

    assert os.path.exists(os.path.join(ICETOP_CNN_DIR, 'architectures', f'{args.model_design}.py')), ERROR_ARCHITECTURE_NOT_FOUND

    # Create model folder
    os.makedirs(os.path.join(ICETOP_CNN_DATA_DIR, 'models', args.model_name), exist_ok=True)
    
    # Optionally run the model off the cluster with a custom command prompt
    if args.test:
        if not args.epochs or args.epochs > 10:
            print('Defaulting to 10 epochs...')
            args.epochs = 10
        seed_arg = f' --seed {args.seed}' if args.seed is not None else ''
        command = (
            f'{sys.executable} {os.path.join(ICETOP_CNN_DIR, "trainer.py")} '
            f'-c {args.composition} -p {" ".join(args.predict)} -e {args.epochs} '
            f'{("-r", "-o")[new_model]} -t -n {args.model_name} -m {args.model_design} '
            f'-d {args.simdata}{seed_arg} --limit-cpus {args.limit_cpus}'
        )
        print('Starting training...')
        return os.system(command)
    
    # Create condor directories
    create_required_directories()
    
    lines = [
        f'executable = {os.path.join(ICETOP_CNN_DIR, "trainer.py")}',
        f'arguments = "{" ".join(sys.argv[1:])}"',
        f'environment = "PATH=/usr/bin:/bin ICETOP_CNN_DIR={ICETOP_CNN_DIR} ICETOP_CNN_DATA_DIR={ICETOP_CNN_DATA_DIR} ICETOP_CNN_SCRATCH_DIR={ICETOP_CNN_SCRATCH_DIR} TF_FORCE_GPU_ALLOW_GROWTH=true SLOT_GB={_slots}{_extra_env(args)}"',
        f'transfer_input_files = assessment.py,config.py,loss_grapher.py,model.py,utils.py,architectures/{args.model_design}.py',
        '',

        f'log = {os.path.join("condor", "logs", f"{args.model_name}.log")}',

        f'output = {os.path.join("condor", "output", f"{args.model_name}.out")}',
        f'error = {os.path.join("condor", "errors", f"{args.model_name }.err")}',
        'notification = never',
        '',
        'universe = container',
        'container_image = /data/user/fmcnally/icetop-cnn/tf.sif',
        'should_transfer_files = YES',
        'when_to_transfer_output = ON_EXIT',
        f'initialdir = {ICETOP_CNN_DIR}',
        '',
        f'request_memory = {_slots}G',
        'request_gpus = 1',
        '',
        # Old cards only: the TF/cuDNN stack cannot initialize on compute capability >= 8.0
        'requirements = HasSingularity && GPUs_Capability < 8.0',
        '',
        'queue',
        ''
    ]
    if args.limit_cpus:
        lines.insert(lines.index('request_gpus = 1'), f'request_cpus = {args.limit_cpus}')

    submission_filepath = os.path.join(ICETOP_CNN_DIR, 'condor', 'submissions', f'{args.model_name}.sub')
    with open(submission_filepath, 'w') as f:
        f.write('\n'.join(lines))

    return os.system(f'condor_submit {submission_filepath}')

def get_model_origin(args):
    '''Returns True if a new model should be created, False if and old model should be restored, and None if there is an error.'''
    if args.overwrite: return True
    
    model_path = os.path.join(ICETOP_CNN_DATA_DIR, 'models', args.model_name)
    # Check to see if the model folder exists. This could indicate that the model already exists or is actively training
    if not os.path.exists(model_path): return True

    # The model folder exists -> check for model weights and configuration files
    assert all(os.path.exists(os.path.join(model_path, f'{args.model_name}.{ext}')) for ext in ('keras', 'json')), ERROR_MODEL_ALREADY_FOUND

    # Model was found, and the user indicated that they would like to restore it
    if args.restore:
        return False

    # Model was found, but the user did not indicate whether they wanted to restore or overwrite the model
    print('Model already found with this name.\n'
          '  Choose a different name or run with EITHER the "--overwrite" or "--restore" flags enabled.')
    return

def ok_to_overwrite_files(args):
    '''Prompts the user and returns a boolean indicating whether they are sure they want to overwrite a model'''
    files = sorted(
        # Data files
        glob(os.path.join('*', '*', f'{args.model_name}.*'), root_dir=ICETOP_CNN_DATA_DIR) +
        # Submission files
        glob(os.path.join('condor', '*', f'{args.model_name}.*'), root_dir=ICETOP_CNN_DIR) + 
        # Log file
        glob(os.path.join(LOGS_DIR, f'{args.model_name}.log'))
    )
    if files:
        print('WARNING: The following files will be overwritten:')
        for file in files: print(' '*9 + f'- {file}')
        if input('Would you like to continue? [y/n]: ').lower() not in ('y', 'ye', 'yes'):
            print('Exiting...')
            return False
    return True

def create_required_directories():
    ''' Create all required directories needed for job submission '''
    required_directories = [
        # Submission scripts
        os.path.join(ICETOP_CNN_DIR, 'condor', 'submissions'),
        # Standard output
        os.path.join(ICETOP_CNN_DIR, 'condor', 'output'),
        # Standard error
        os.path.join(ICETOP_CNN_DIR, 'condor', 'errors'),
        # Log files
        LOGS_DIR,
    ]
    for required_directory in required_directories:
        os.makedirs(required_directory, exist_ok=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description='Submission script to train ML models with TensorFlow on the cluster using GPUs')
    p.add_argument(
        '-n', '--name', dest='model_name', type=str,
        required=True,
        help='Name of the model to train')
    p.add_argument(
        '-c', '--composition', type=str,
        default='phof',
        help='Composition of datasets to load and train the model on.')
    p.add_argument(
        '-e', '--epochs', type=int,
        help='The number of epochs that the model should train for')
    p.add_argument(
        '-m', '--model', dest='model_design', type=str,
        choices=sorted(os.path.splitext(arch)[0] for arch in glob('*.py', root_dir=f'{ICETOP_CNN_DIR}/architectures')),
        default='mini0',
        help='Desired model architecture')
    p.add_argument(
        '-p', '--predict', nargs='+', type=str,
        choices=['comp', 'energy', 'zenith', 'azimuth', 'y_over_x', 'x_dir', 'y_dir', 'z_dir'],
        required=True,
        help='A list of one or more desired model outputs')
    p.add_argument(
        '--seed', dest='seed', type=int, default=None,
        help='Random seed; forwarded to trainer.py for independent models on the same dataset')
    p.add_argument(
        '-t', '--test', action='store_true',
        help='Run the script off the cluster on a limited dataset for a maximum of 10 epochs')
    p.add_argument(
        '-d', '--dataset', dest='dataset', type=str,
        help='Dataset name; resolved to $ICETOP_CNN_DATA_DIR/simdata/<name>')
    p.add_argument(
        '--simdata', dest='simdata', type=str,
        help='Full simdata folder path; overrides -d')
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        '-o', '--overwrite', action='store_true',
        help='Overwrite a model with the same name if it exists. Can not be used with restore')
    g.add_argument(
        '-r', '--restore', action='store_true',
        help='Attempt to restore and continue training a model if it exists. Can not be used with overwrite')
    p.add_argument(
        '--limit-cpus', type=int,
        default=0,
        help='Maximum number of CPUs that the training process is allowed to use')
    p.add_argument(
        '-Xe', '--trainer-set-env', nargs=2, action='append', type=str,
        dest='trainer_set_env', default=[],
        metavar=('NAME', 'VALUE'),
        help='Set an environment variable on the trainer')
    args = p.parse_args()
    
    '''
    MANUAL ARGUMENT VALIDATION
    All arguments get passed directly to trainer.py, so only arguments that
        will crash a program need to be validated in submit.py (so the time
        spent idling isn't wasted).
    '''
    # Ensure that there are no unrecognized characters in the composition string
    #Resolve simdata: full --simdata wins, else -d dataset name, else upstream default
    args.simdata = args.simdata or (os.path.join(ICETOP_CNN_DATA_DIR, 'simdata', args.dataset) if args.dataset else os.path.join(ICETOP_CNN_DATA_DIR, 'simdata'))

    #Forward one full path to trainer.py: strip dataset flags, append resolved
    def _strip(argv, flag):
        out, skip = [], False
        for a in argv:
            if skip:
                skip = False
            elif a == flag:
                skip = True
            elif a.startswith(flag + '='):
                continue
            else:
                out.append(a)
        return out
    argv = sys.argv[1:]
    for flag in ('-d', '--dataset', '--simdata'):
        argv = _strip(argv, flag)
    # Drop -Xe pairs before forwarding argv to trainer.py
    clean, i = [], 0
    while i < len(argv):
        if argv[i] in ('-Xe', '--trainer-set-env'):
            i += 3
        else:
            clean.append(argv[i])
            i += 1
    argv = clean
    sys.argv[1:] = argv + ['--simdata', args.simdata]

    assert os.path.exists(args.simdata), f'Simdata folder not found: {args.simdata}'

    # Size memory from measured condor_history peaks. Peaks run 2.4-9.8 GB
    # over 1.1M-7.8M events, so two bands cover the range. Stay under 16 GB:
    # only 2 pool slots have 16 GB, and 218 have 12 GB.
    if not all(c in 'phof' for c in args.composition):
        p.error('Unrecognized composition dataset combination requested')
    args.composition = ''.join(sorted(args.composition, key=lambda c: list('phof').index(c)))

    # Ensure epochs are a valid number
    if args.epochs and args.epochs <= 0:
        p.error('Epochs must be a positive value')

    def _npy_row_count(filepath):
        with open(filepath, 'rb') as fh:
            ver = np.lib.format.read_magic(fh)
            shape, _, _ = np.lib.format._read_array_header(fh, ver)
            return shape[0]

    _icetop_files = utils.files(args.simdata, 'icetop', composition=args.composition, test=args.test)
    _n_events = sum(_npy_row_count(f) for f in _icetop_files)
    _peak_gb, _slots = request_gb(_n_events)
    if _slots > 20:
        print(f'NOTE: estimated peak RAM {_peak_gb:.0f} GB exceeds the largest slot (20 GB).')
        print('      Trainer preps per file and gathers per batch; it will still run,')
        print('      but condor may kill it. Consider trimming the dataset or splitting.')
    print(f'Estimate: ~{_n_events/1e6:.1f}M events -> ~{_peak_gb:.1f} GB peak (requesting {_slots} GB)')
    _epochs = args.epochs or 100
    _secs_per_epoch = 60 * (1 + _n_events / 6e6)   # ~1 min at 6M, scales ~linearly
    print(f'          ~{_secs_per_epoch/60:.0f} min/epoch x up to {_epochs} epochs')
    _tot = _secs_per_epoch * _epochs / 3600
    print(f'          worst case ~{_tot:.1f} h; early stopping usually cuts this by 2-4x')
    
    main(args)
