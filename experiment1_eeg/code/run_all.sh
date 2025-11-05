
# !/bin/bash

######################################
# Environment setup
######################################
# # Create python environment
# conda create --name eegrvs  python=3.12 -y
# # Re-initialize conda for bash shell (might need to adjust based on your OS and shell)
# eval "$(command conda 'shell.bash' 'hook' 2> /dev/null)"
# # Activate the environment
# conda activate eegrvs
# # We used the development version of mne-bids-pipeline (March 2025) at the time of analysis because the stable release did not yet support some functions (Zapline)
# pip install git+https://github.com/mne-tools/mne-bids-pipeline.git@75e100e04e1365501b2424c928c4dc1b69d69227
# # Install other dependencies
# pip install pingouin==0.5.5 nilearn==0.11.1 pyprep==0.4.3 bctpy==0.6.1 mne-icalabel==0.7.0 specparam==2.0.0rc3 mne-connectivity==0.7.0 torch==2.6.0

######################################
# Run all analysis steps
######################################

# Raw to BIDS conversion (only needed if starting from raw data, skip if using shared BIDS dataset)
# python 00_eegsvr_rawtobids.py || exit 1

# Behavioural analysis
python 01_eegsvr_behaviour.py || exit 1
# Preprocessing using our customized mne-bids-pipeline wrapper (adds pyprep + mne-icalabel)
python coll_lab_eeg_pipeline.py -r 02-eegsvr_preprocess_config.py || exit 1
# Time-frequency analysis
python 03_eegsvr_tfr_group.py || exit 1
# Time-frequency analysis no flip for left-handers (supplementary material)
python 03s_eegsvr_tfr_group_noflip_suppmat.py || exit 1
# SNR plots
python 04_eegsvr_snr_epo.py || exit 1

