
# !/bin/bash
# Make sure to run this script from the directory where it is located and in the right python environment created using the requirements.txt file.


# Behavioural analysis
python 01_eegsvr_behaviour.py
# Preprocessing
python python coll_lab_eeg_pipeline.py -r 02-eegsvr_preprocess_config.py
# Time-frequency analysis
python 03_eegsvr_tfrgroup.py
# Time-frequency analysis no flip for left-handers (supplementary material)
python 03s_eegsvr_tfr_group_noflip_suppmat.py
# SNR plots
python 04_eegsvr_snr_epo.py

