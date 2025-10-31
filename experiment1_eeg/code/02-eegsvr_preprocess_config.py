# Default settings for data processing and analysis.


import os
import numpy as np

# Bids root
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bids_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

log_type = "file"  # 'file' or 'console'

use_pyprep = True
use_icalabel = True
compute_features = False
custom_tfr = True

tasks_to_process = ["eegsvr"]
sessions_to_process = []

task = 'eegsvr'
deriv_root = os.path.join(bids_root, "derivatives")
config_validation = "warn"
# Subjects to analyze. If `'all'`, include all subjects.
# Otherwise, a list of subject IDs.
subjects = "all"

##################################
# Pyprep bad channels detection
##################################
# Path to the BIDS root directory.
pyprep_bids_path = bids_root
pyprep_subjects = subjects
pyprep_pipeline_path = deriv_root
pyprep_task = task  # Rest eyes closed
pyprep_ransac = False
pyprep_repeats = 3
pyprep_average_reref = False
pyprep_file_extension = ".vhdr"
pyprep_montage = "easycap-M1"
pyprep_l_pass = 100
pyprep_notch = 60.0
pyprep_delete_breaks = True
pyprep_breaks_min_length = 20
pyprep_t_start_after_previous = 10
pyprep_t_stop_before_next = 2
pyprep_consider_previous_bads = False
pyprep_rename_anot_dict = None
pyprep_overwrite_chans_tsv = True
pyprep_n_jobs = 5


##################################
# ica label config
##################################

icalabel_pipeline_path = deriv_root
icalabel_task = task 
icalabel_prob_threshold = 0.7 # Probability threshold for automatic component labeling and removal
icalabel_labels_to_keep = ["brain", "other"] # Labels to keep in the data
icalabel_n_jobs = 5 # Number of jobs for ica label
icalabel_subjects = subjects


##################################
# MNE-BIDS preprocessing config
##################################
# General settings

# Number of jobs
n_jobs = 5
# The task to process.
# Whether the task should be treated as resting-state data.
task_is_rest = False

# The channel types to consider.
ch_types = ["eeg"]
# Specify EOG channels to use, or create virtual EOG channels.
eog_channels = ["Fp1", "Fp2"]
# The EEG reference to use. If `average`, will use the average reference,
eeg_reference = "average"
# eeg_template_montage
eeg_template_montage = "easycap-M1"
# You can specify the seed of the random number generator (RNG).
random_state = 42
# The low-frequency cut-off in the highpass filtering step.
l_freq = 1.0
# The high-frequency cut-off in the lowpass filtering step.
h_freq = 100.0
# Specifies frequency to remove using Zapline filtering. If None, zapline will not be used.
zapline_fline = 60.0
# Resampling
raw_resample_sfreq = 500

# ## Epoching
# Use the pain conditions for epoching. the -2 s will be in the Hz and the 6 s will be in the Hz+pain
# Also add additional conditions for the 10, 20, 40 Hz and CNHz time locked on the onset of the svr
conditions = ["10/Hi", "10/Lo", "20/Hi", "20/Lo", "40/Hi", "40/Lo", "CN/Hi", "CN/Lo"]
epochs_tmin = -2
epochs_tmax = 6

# Breaks detection parameters (recording was not stopped during breaks and impendance checks)
find_breaks = True
min_break_duration = 20.0
t_break_annot_start_after_previous_event = 15.0
t_break_annot_stop_before_next_event = 2

# if `None`, no baseline correction is applied.
baseline = None
# Whether to use a spatial filter to detect and remove artifacts. The BIDS
# Pipeline offers the use of signal-space projection (SSP) and independent
# component analysis (ICA).
spatial_filter = "ica"
# Peak-to-peak amplitude limits to exclude epochs from ICA fitting. This allows you to remove strong transient artifacts from the epochs used for fitting ICA, which could negatively affect ICA performance.
ica_reject = {"eeg": 300e-6}
# The ICA algorithm to use. `"picard-extended_infomax"` operates `picard` such that the
ica_algorithm = "extended_infomax"  # extended infomax for mne icalabel


# For this first pass, we stop after the ICA fitting and do not perform any further processing steps.
run_source_estimation = False

# Second pass settings (after ICA)
# Peak-to-peak amplitude limits to reject epochs after ICA has been applied.
reject = dict(eeg=150e-6)

##################################
# Custom tfr config
##################################
custom_tfr_pipeline_path = deriv_root
custom_tfr_task = task
custom_tfr_subjects = subjects
custom_tfr_n_jobs = 10  # Number of jobs for TFR computation
custom_tfr_freqs = np.arange(1, 81, 1)  # Frequencies to compute 1-80 Hz
custom_tfr_crop = None  # Time interval to crop the TFR
custom_tfr_n_cycles  = np.logspace(np.log10(3), np.log10(30), num=len(custom_tfr_freqs))
custom_tfr_decim = 5  # Decimation factor for TFR computation
custom_tfr_return_itc = False  # Whether to return inter-trial coherence
custom_tfr_interpolate_bads = True  # Whether to interpolate bad channels before TFR computation
custom_tfr_average = True  # Whether to average TFR across epochs
custom_tfr_return_average = (
    True  # Whether to return the average TFR in  addition to single trials
)
custom_tfr_subtract_evoked = False  # Whether to subtract the evoked response
custom_tfr_crop = (-2, 6) # Crop time interval to this window
custom_tfr_conditions = [
    "10/Hi",
    "10/Lo",
    "20/Hi",
    "20/Lo",
    "40/Hi",
    "40/Lo",
    "CN/Hi",
    "CN/Lo",
] # Conditions to compute TFRs for and average over
