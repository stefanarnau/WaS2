clear all;

% Path vars
path_in = '/mnt/data_dump/WaS2/WaS2_020/';
path_eeglab = '/home/plkn/eeglab2025.0.0/';

% Init eeglab
addpath(path_eeglab);
eeglab;

% Load (LSL) streams
lsl_streams = load_xdf([path_in, 'WaS2_020_LabRecorder.xdf']);

% BrainVision EEG files
EEG = pop_loadbv(path_in, 'WaS2_020.vhdr', [], []);

% Load faros edf file
ECG = pop_biosig([path_in, 'WaS2_020.EDF']);

MOTMARK = readtable([path_in, 'WaS2_020_stand_flat_1_marker+forceplate_data_2025-08-26_1046010001.txt']);

% Read threadmill and trigger data
TRDMILL = readtable([path_in, 'WaS2_020_stand_flat_1_treadmill+trigger_data_2025-08-26_105659.txt']);
