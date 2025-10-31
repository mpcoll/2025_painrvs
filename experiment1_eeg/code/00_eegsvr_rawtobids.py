# Author: michel-pierre.coll
# Date: 2023-10-17
# Project: eegsvr
# Description: Convert raw data to BIDS format
# TODO: Add questionnaires to participant tsv + temp selected
# TODO: Add physio data to bids
# TODO add questionnaires


""""
sourcedata
├── sub-XXX
    │-sub-xxx_.mff
    │-sub-xxx_EEG_SVR_Officiel_XXX.csv
    │-sub-xxx_EEG_SVR_EEG_bloc1-3.protocol.csv
    │-sub-xxx_EEG_SVR_EEG_bloc4-6.protocol.csv
    │-sub-xxx_EEG_SVR_EEG_bloc7-9.protocol.csv
    │-sub-xxx_EEG_SVR_EEG_bloc10.protocol.csv
├── socio.csv   (socio questionnaire)
├── iastay1.csv (IASTA y1 questionnaire)
├── iastay2.csv (IASTA y2 questionnaire)
├── bdi.csv     (BDI questionnaire)
├── pcs.csv     (PCS questionnaire)
```

"""


import json
import matplotlib.pyplot as plt
from os.path import join as opj

import pandas as pd
import numpy as np
import os
import mne


import pandas as pd
import json
import os


def eeg_json():
    return {
        "TaskName": "",
        "TaskDescription": "",
        "Instructions": "See Psychopy scripts for instructions",
        "InstitutionName": "Universite Laval",
        "EEGChannelCount": 64,
        "EOGChannelCount": 0,
        "ECGChannelCount": 0,
        "EEGPlacementScheme": "10-10",
        "EEGReference": "FCz",
        "EEGGround": "AFz",
        "SamplingFrequency": 500,
        "SoftwareFilters": {
            "Anti-aliasing filter": {"half-amplitude cutoff (Hz)": 250}
        },
        "PowerLineFrequency": 60,
        "Manufacturer": "EGI/BrainVision",
        "ManufacturersModelName": "Net Amps 300/actiChamp",
        "CapManufacturer": "BrainVision",
        "CapManufacturersModelName": "actiCAP slim 64 Ch",
        "RecordingType": "continuous",
    }


def channels_file(elec_list):
    return pd.DataFrame(
        {
            "name": elec_list,
            "type": "EEG",
            "units": "V",
            "reference": "FCz",
            "status": "good",
        }
    )


def writetojson(outfile, content):
    """
    Helper to write a dictionnary to json
    """

    if not os.path.isfile(outfile):
        with open(outfile, "w") as outfile:
            json.dump(content, outfile)
    else:
        print("File " + outfile + " already exists.")


import pandas as pd
import json
import os
import mne


def channels_file(elec_list):
    return pd.DataFrame(
        {
            "name": elec_list,
            "type": "EEG",
            "units": "V",
            "reference": "FCz",
            "status": "good",
        }
    )


def writetojson(outfile, content):
    """
    Helper to write a dictionnary to json
    """

    if not os.path.isfile(outfile):
        with open(outfile, "w") as outfile:
            json.dump(content, outfile)
    else:
        print("File " + outfile + " already exists.")


# Pahts
bids_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
source_dir = opj(bids_dir, "sourcedata")

# Create output folders if necessary
if not os.path.exists(opj(bids_dir, "derivatives", "eeg_import_figs")):
    os.makedirs(opj(bids_dir, "derivatives", "eeg_import_figs"))


elec_list = {
    "E1": "Fp1",
    "E2": "Fz",
    "E3": "F3",
    "E4": "F7",
    "E5": "FT9",
    "E6": "FC5",
    "E7": "FC1",
    "E8": "C3",
    "E9": "T7",
    "E10": "TP9",
    "E11": "CP5",
    "E12": "CP1",
    "E13": "Pz",
    "E14": "P3",
    "E15": "P7",
    "E16": "O1",
    "E17": "Oz",
    "E18": "O2",
    "E19": "P4",
    "E20": "P8",
    "E21": "TP10",
    "E22": "CP6",
    "E23": "CP2",
    "E24": "Cz",
    "E25": "C4",
    "E26": "T8",
    "E27": "FT10",
    "E28": "FC6",
    "E29": "FC2",
    "E30": "F4",
    "E31": "F8",
    "E32": "Fp2",
    "E33": "AF7",
    "E34": "AF3",
    "E35": "AFz",
    "E36": "F1",
    "E37": "F5",
    "E38": "FT7",
    "E39": "FC3",
    "E40": "C1",
    "E41": "C5",
    "E42": "TP7",
    "E43": "CP3",
    "E44": "P1",
    "E45": "P5",
    "E46": "PO7",
    "E47": "PO3",
    "E48": "POz",
    "E49": "PO4",
    "E50": "PO8",
    "E51": "P6",
    "E52": "P2",
    "E53": "CPz",
    "E54": "CP4",
    "E55": "TP8",
    "E56": "C6",
    "E57": "C2",
    "E58": "FC4",
    "E59": "FT8",
    "E60": "F6",
    "E61": "AF8",
    "E62": "AF4",
    "E63": "F2",
    "E64": "Iz",
    "VREF": "FCz",
}


# Find participants in source directory

part_all = part = [
    p
    for p in os.listdir(source_dir)
    if os.path.isdir(opj(source_dir, p))
    and "sub-" in p   and int(p[-3:]) > 8
]
part_all = ['sub-' + p[-3:] for p in part_all]
part_all.sort()
part_frame = pd.DataFrame(part_all, columns=["participant_id"])
part_frame.set_index("participant_id", inplace=True)

# For participants 8-12 fix missing triggers
part = [
    p
    for p in os.listdir(source_dir)
    if os.path.isdir(opj(source_dir, p))
    and "sub-" in p
    and int(p[-3:]) < 13
    and int(p[-3:]) > 8
]
part.sort()



for p in part:
    p_out = p.replace("pilot", "")
    if not os.path.exists(opj(bids_dir, p_out)):
        os.mkdir(opj(bids_dir, p_out))
        os.mkdir(opj(bids_dir, p_out, "eeg"))
    # EEG files
    eeg_files = [f for f in os.listdir(opj(source_dir, p)) if ".mff" in f]

    for f in eeg_files:
        # Read raw data
        raw = mne.io.read_raw_egi(opj(source_dir, p, f), preload=False, events_as_annotations=True)
        part_frame.loc[p_out, "eeg_amp"] = "egi - na300"

        # Rename channels according to acticap template
        raw.rename_channels(elec_list)

        # Find events
        events, events_desc = mne.events_from_annotations(raw)
        annot = raw.annotations

        # Get task name and output name
        taskname = "eegsvr"
        outname = "%s_task-%s_eeg.vhdr" % (p_out, taskname)


        # Add events as annotations (plays nice with brainvision) and drop stim channels
        events, event_desc = mne.events_from_annotations(raw)


        # Events out
        events_frame = pd.DataFrame(
            data=dict(
                onset=[dict(annot[i])["onset"] for i in range(len(annot))],
                duration=0,
                sample=[
                    int(dict(annot[i])["onset"] * raw.info["sfreq"])
                    for i in range(len(annot))
                ],
                trial_type=[dict(annot[i])["description"] for i in range(len(annot))],
                value=[
                    event_desc[annot[i]["description"]] for i in range(len(annot))
                ],
            )
        )


        # Add distance from previous event for sanity check
        events_frame["distance_from_previous"] = [events_frame["onset"][0]] + list(
            np.diff(events_frame["onset"])
        )

        keep_list = ["wait", "CNhz", "CNLo", "CNHi", "10Lo", "10Hi", "10hz",
                     "20hz", "20Lo", "20Hi", "40hz", "40Lo",
                     "40Hi", "Pain_start/P  1", "Svr_start/S  1", "Wait_start/W  1",
                     "st40", "st20", "st10", "stCN", "s10L", "s20L", "s40L", "sCNL",]
        events_frame = events_frame[events_frame["trial_type"].isin(keep_list)].reset_index(drop=True)


        # Make sure no missing triggers
        assert len(events_frame) == 480

        # Fix but with channel key by adding annotations to all channels
        annot_fix = mne.Annotations(
            onset=[dict(annot[i])["onset"] for i in range(len(annot))],
            description=[dict(annot[i])["description"] for i in range(len(annot))],
            duration=[dict(annot[i])["duration"] for i in range(len(annot))],
            ch_names=[raw.ch_names for i in range(len(annot))],
        )
        raw.set_annotations(annot_fix)
        # Remove stim channels
        raw.pick_types(eeg=True)

        # Export to brainvision format
        mne.export.export_raw(
            opj(bids_dir, p_out, "eeg", outname), raw, add_ch_type=True, overwrite=True
        )

        # Save channels file
        channels_file(raw.ch_names).to_csv(
            opj(bids_dir, p_out, "eeg", outname.replace("_eeg.vhdr", "_channels.tsv")),
            index=False,
            sep="\t",
        )

        # Load and export behavioral data
        behav = pd.read_csv(
            opj(
                source_dir,
                p,
                [i for i in os.listdir(opj(source_dir, p)) if "-EEG_SVR_O" in i][0],
            )
        )
        # Get wide info for participant
        part_frame.loc[p_out, "date"] = behav["date"].iloc[0]
        part_frame.loc[p_out, "temp_low"] = behav["low"].iloc[0]
        part_frame.loc[p_out, "temp_high"] = behav["high"].iloc[0]
        part_frame.loc[p_out, "brightness"] = behav["brightness"].iloc[0]


        # Drop practice trials and pauses
        behav = behav[~behav["reps.thisRepN"].isna()]
        # Make sure no missing trials
        assert len(behav) == 160

        # Repeat each trial three times to fit with eeg data
        behav["trial"] = np.arange(1, len(behav) + 1)
        behav = pd.DataFrame(np.repeat(behav.values, 3, axis=0), columns=behav.columns)

        events_frame = pd.concat([events_frame, behav], axis=1)

        # Save events file
        events_frame.to_csv(
            opj(bids_dir, p_out, "eeg", outname.replace("_eeg.vhdr", "_events.tsv")),
            sep="\t",
            index=False,
        )

        # Save json file
        eeg_json_out = eeg_json()

        eeg_json_out["TaskName"] = "eegsvr"
        eeg_json_out["TaskDescription"] = (
            "Thermal stimulation with visual rhytmic stimulation at different frequencies"
        )

        writetojson(
            opj(bids_dir, p_out, "eeg", outname.replace(".vhdr", ".json")), eeg_json_out
        )

        # TEMPERATURE recordings

        # Find time of first heat stim of each block
        first_stim_onset = []
        for blocks in [0, 3, 6, 9]:
            bframe = events_frame[events_frame["block.thisN"] == blocks].reset_index()
            first_stim_onset.append(bframe.iloc[2]["onset"])

        if "008" not in p:
            # Load temperature files for each segment and center on eeg trigger
            all_temp_files = [i for i in os.listdir(opj(source_dir, p)) if "protocol" in i and "._" not in i]
            all_temp_frames = []
            for idx, (temp_files, eegons) in enumerate(
                zip(["1-3", "4-6", "7-9", "k10"], first_stim_onset)
            ):
                temp = pd.read_csv(
                    opj(source_dir, p, [i for i in all_temp_files if temp_files in i][0]),
                    header=None,
                )

                print([i for i in all_temp_files if temp_files in i][0])
                temp.columns = [
                    "time",
                    "step",
                    "type",
                    "temp1",
                    "temp2",
                    "temp3",
                    "temp4",
                    "temp5",
                ]



                temp["file"] = [i for i in all_temp_files if temp_files in i][0]
                temp_first_trig_time = temp["time"].iloc[
                    np.argwhere(np.array(temp["type"].astype(str)) == "STIMULATE")[0][0]
                ]


                temp["time_sync"] = (
                    temp["time"]
                    - temp["time"].iloc[
                        np.argwhere(np.array(temp["type"].astype(str)) == "STIMULATE")[0][0]
                    ]
                )
                temp["time_sync"] = temp["time_sync"] + eegons
                all_temp_frames.append(temp.copy())

            all_temp_frames = pd.concat(all_temp_frames).reset_index()
        else:
            all_temp_frames = pd.read_csv(
                opj(source_dir, p, "sub-pilot008_SVR_EEG.protocol.csv"),
                header=None,
            )
            all_temp_frames.columns = [
                    "time",
                    "step",
                    "type",
                    "temp1",
                    "temp2",
                    "temp3",
                    "temp4",
                    "temp5",
                ]
            temp_first_trig_time = all_temp_frames["time"].iloc[
                    np.argwhere(np.array(all_temp_frames["type"].astype(str)) == "STIMULATE")[0][0]
                ]
            all_temp_frames["file"] = "sub-pilot008_SVR_EEG.protocol.csv"
            all_temp_frames["time_sync"] = (
                all_temp_frames["time"]
                - all_temp_frames["time"].iloc[
                    np.argwhere(np.array(all_temp_frames["type"].astype(str)) == "STIMULATE")[0][0]
                ]
            )

            all_temp_frames["time_sync"] = all_temp_frames["time_sync"] + first_stim_onset[0]




        
    
        # # Get one row per stim
        all_temp_frames_stim = all_temp_frames[all_temp_frames["type"] == "STIMULATE"]
        

        # Get the idx at wich each step starts
        # Loop files
        low_temp = events_frame["low"][0]
        high_temp = events_frame["high"][0]
        time_shift = []
        for temp_file in all_temp_frames_stim["file"].unique():
            # Loop steps
            all_temp_frames_stim_file = all_temp_frames_stim[all_temp_frames_stim["file"] == temp_file].reset_index(drop=True)
            for s in all_temp_frames_stim_file["step"].unique():
                # Get the time of the start of the step
                step_file = all_temp_frames_stim_file.loc[
                    (all_temp_frames_stim_file["file"] == temp_file)
                    & (all_temp_frames_stim_file["step"] == s), :]

                t0 = step_file["time"].values[0]
                
                # Get the temperature of the step
                temps = np.array(
                    step_file[["temp1", "temp2", "temp3", "temp4", "temp5"]].values
                )
                # Check if a low or high temperature is present
                
                
                # Get the first time the temperature of any zone is at 0.2 from target
                type = np.argmin(
                    [np.abs(np.max(temps) - low_temp).min(),
                        np.abs(np.max(temps) - high_temp).min(),
                        np.abs(np.max(temps)- 35).min(),
                    ]
                )


                if type == 0:
                    temp = low_temp
                elif type == 1:
                    temp = high_temp
                else:
                    temp = np.max(temps)  # If no low or high temp, use max temp

                t1_idx = np.where(temps >= temp-0.2)[0][0]  # Get the index of the temperature in the step
                t1 = step_file["time"].values[t1_idx]

                time_shift.append(t1 - t0)  # Time shift to apply to the step


        if "012" in p:
            time_shift.insert(44, 0)

        time_shift = 0.75 # Set a fixed time shift for all participants
        # assert len(time_shift) == 160
        assert np.all(np.array(time_shift) < 2.0)  # Make sure no time shift is larger than 2 s
                    



        all_temp_frames_stim = (
            all_temp_frames_stim.groupby(["file", "step"])
            .max()
            .reset_index()
            .sort_values(by="time_sync")
        ).reset_index(drop=True)

        # Fix time
        all_temp_frames_stim_2 = (
            all_temp_frames_stim.groupby(["file", "step"])
            .min()
            .reset_index()
            .sort_values(by="time_sync")
        ).reset_index(drop=True)

        all_temp_frames_stim["time_sync"] = all_temp_frames_stim_2["time_sync"]

        if "012" in p:
            col_names = all_temp_frames_stim.columns.tolist()

            # For participant 012, this stim was not sent, insert dummy rows
            all_temp_frames_stim = pd.DataFrame(np.insert(all_temp_frames_stim.values, 44, values=['trigger_not_sent']*11, axis=0))
            all_temp_frames_stim.columns = col_names
            # Set the temperature to 35 for the dummy rows
            all_temp_frames_stim['temp1'][all_temp_frames_stim['temp1'] == 'trigger_not_sent'] = 35
            all_temp_frames_stim['temp2'][all_temp_frames_stim['temp2'] == 'trigger_not_sent'] = 35
            all_temp_frames_stim['temp3'][all_temp_frames_stim['temp3'] == 'trigger_not_sent'] = 35
            all_temp_frames_stim['temp4'][all_temp_frames_stim['temp4'] == 'trigger_not_sent'] = 35
            all_temp_frames_stim['temp5'][all_temp_frames_stim['temp5'] == 'trigger_not_sent'] = 35
        all_temp_frames_stim_merge = pd.DataFrame(
            np.repeat(all_temp_frames_stim.values, 3, axis=0),
            columns=all_temp_frames_stim.columns,
        )


        events_frame = pd.concat([events_frame, all_temp_frames_stim_merge], axis=1)

        # Assing stim based on temperature
        stim = []
        for j in range(len(all_temp_frames_stim_merge)):
            type = np.argmin(
                [
                    np.abs(
                        all_temp_frames_stim_merge["temp1"].iloc[j]
                        - events_frame["low"][0]
                    ),
                    np.abs(
                        all_temp_frames_stim_merge["temp1"].iloc[j]
                        - events_frame["high"][0]
                    ),
                    np.abs(all_temp_frames_stim_merge["temp1"].iloc[j] - 35),
                ]
            )
            if type == 0:
                stim.append("low_pain")
            elif type == 1:
                stim.append("high_pain")
            else:
                stim.append("drop")


        events_frame["temp_condition"] = stim
        
        

        trial_type = []
        trial = [9999]
        for i in range(len(events_frame)):
            row = events_frame.iloc[[i]]
            wait_name = "wait"
            trial.append(row["trial"].iloc[0])
            if row["temp_condition"].iloc[0] == "low_pain":
                suffix = "Lo"
            elif row["temp_condition"].iloc[0] == "high_pain":
                suffix = "Hi"
            if row["Hz_condition"].iloc[0] == "controle":
                prefix = "CN"
            else:
                prefix = str(row["Hz_condition"].iloc[0])[0:2]

            if row["temp_condition"].iloc[0] == "drop":
                wait_name = "drop"
                prefix = "drop"
                suffix = ""

            if trial[i] != trial[-1]:
                trial_type.append(wait_name)
                trial_type.append(prefix +  "hz")
                trial_type.append(prefix + '/' + suffix)



        # # Make sure temp condition is assigned correctly
        # assert list(events_frame["temp_condition"]) == stim
        events_frame["trial_type"] = trial_type

        # Drop trials with no stim recorded
        # events_frame = events_frame[events_frame["trial_type"] != "drop"]
        # events_frame = events_frame[events_frame["trial_type"] != "drophz"]

        # Shift pain trigger forward by 0.75 s to align with temperature plateau
        onsets = events_frame["onset"].values
        # onsets =  np.where(events_frame["trial_type"].str.contains("Lo") + events_frame["trial_type"].str.contains("Hi"), onsets + np.repeat(time_shift, 3), onsets)
        onsets =  np.where(events_frame["trial_type"].str.contains("Lo") + events_frame["trial_type"].str.contains("Hi"), onsets + time_shift, onsets)


        events_frame["onset"] = onsets
        events_frame["sample"] = [int(i * raw.info["sfreq"]) for i in onsets]


        # Add annot to EEG file and remove stim channels
        annot_fix = mne.Annotations(
            onset=[
                dict(events_frame.iloc[i])["onset"] for i in range(len(events_frame))
            ],
            description=[
                dict(events_frame.iloc[i])["trial_type"]
                for i in range(len(events_frame))
            ],
            duration=[
                dict(events_frame.iloc[i])["duration"] for i in range(len(events_frame))
            ],
            ch_names=[raw.ch_names for i in range(len(events_frame))],
        )

        raw.set_annotations(annot_fix)
        # Remove stim channels
        raw.pick_types(eeg=True)

        # Drop channels not in new system
        raw.drop_channels(["FCz", "Iz"])

        # Export to brainvision format
        mne.export.export_raw(
            opj(bids_dir, p_out, "eeg", outname), raw, add_ch_type=True, overwrite=True
        )

        # Plot temperature and triggers to check alignment
        plt.figure(figsize=(20, 4))
        plt.plot(
            all_temp_frames["time_sync"],
            all_temp_frames["temp1"],
            label="temperature",
            linewidth=2,
        )
        count = 0
        count_high = 0
        count_low = 0
        for e in range(len(events_frame)):
            # Only label the first 3 triggers
            count += 1

            if "Hi" in events_frame.iloc[e]["trial_type"]:
                plt.axvline(
                    events_frame.iloc[e]["onset"],
                    color="red",
                    linestyle="--",
                    alpha=0.5,
                    label="trigger thermode high" if count_high == 0 else "",
                )
                count_high += 1
            elif "Lo" in events_frame.iloc[e]["trial_type"]:
                plt.axvline(
                    events_frame.iloc[e]["onset"],
                    color="green",
                    linestyle="--",
                    alpha=0.5,
                    label="trigger thermode low" if count_low == 0 else "",
                )
                count_low += 1
            elif "drop" in events_frame.iloc[e]["trial_type"]:
                plt.axvline(
                    events_frame.iloc[e]["onset"],
                    color="black",
                    linestyle="--",
                    alpha=0.5,
                    label="trigger drop",
                )
            elif "hz" in events_frame.iloc[e]["trial_type"]:
                plt.axvline(
                    events_frame.iloc[e]["onset"],
                    color="orange",
                    linestyle="--",
                    alpha=0.5,
                    label="trigger vrs" if count < 4 else "",
                )
            elif "wait" in events_frame.iloc[e]["trial_type"]:
                plt.axvline(
                    events_frame.iloc[e]["onset"],
                    color="gray",
                    linestyle="--",
                    alpha=0.2,
                    label="trigger wait" if count < 4 else "",
                )
            else:
                plt.axvline(
                    events_frame.iloc[e]["onset"],
                    color="purple",
                    linestyle="--",
                    alpha=0.2,
                    label="trigger unknown" if count < 4 else "",
                )
        plt.axhline(
            events_frame["low"][0], linestyle="--", color="green", label="low pain"
        )
        plt.axhline(
            events_frame["high"][0], linestyle="--", color="red", label="high pain"
        )
        plt.xlabel("Time (s)", fontsize=20)
        plt.ylabel("Temperature (C)", fontsize=20)
        plt.legend()
        plt.title(p_out, fontsize=20)
        plt.savefig(
            opj(
                bids_dir,
                "derivatives",
                "eeg_import_figs",
                p_out + "_temp_vs_eegtrig2.png",
            ),
            dpi=600,
        )
        plt.close()

        # Save temperature and events frame
        all_temp_frames.to_csv(
            opj(bids_dir, p_out, "eeg", outname.replace("_eeg.vhdr", "_stim.tsv")),
            sep="\t",
            index=False,
        )

        events_frame = events_frame.drop(columns=["value"])
        events_frame.to_csv(
            opj(bids_dir, p_out, "eeg", outname.replace("_eeg.vhdr", "_events.tsv")),
            sep="\t",
            index=False,
        )



# For other participants
part = [
    p
    for p in os.listdir(source_dir)
    if os.path.isdir(opj(source_dir, p))
    and "sub-" in opj(source_dir, p)
    and int(p[-3:]) > 12
]


# Process in order
part.sort()

# Loop participants
for p in part:
    # Initialize/reset frames
    behav, events_frame = [], []
    # Remove pilot from name if present
    p_out = p.replace("pilot", "")
    # Create output folder
    if not os.path.exists(opj(bids_dir, p_out)):
        os.mkdir(opj(bids_dir, p_out))
        os.mkdir(opj(bids_dir, p_out, "eeg"))
    # EEG files
    eeg_files = [f for f in os.listdir(opj(source_dir, p)) if ".mff" in f]
    # Check if vhdr files
    vhdr = False

    # If no mff files, try vhdr
    if len(eeg_files) == 0:
        eeg_files = [f for f in os.listdir(opj(source_dir, p)) if ".vhdr" in f]
        vhdr = True
    # Check if only one EEG file
    assert len(eeg_files) == 1
    # Loop EEG files
    for f in eeg_files:
        if not vhdr:  # Read raw datafor EGI
            raw = mne.io.read_raw_egi(opj(source_dir, p, f), preload=False, events_as_annotations=True)

            # Rename channels according to acticap template
            raw.rename_channels(elec_list)

            # Find events
            events, events_desc = mne.events_from_annotations(raw)
            annot = raw.annotations
            part_frame.loc[p_out, "eeg_amp"] = "egi - na300"
        else:
            # Read raw data for Brainvision
            raw = mne.io.read_raw_brainvision(opj(source_dir, p, f), preload=False)
            # Find events and annotations
            events, events_desc = mne.events_from_annotations(raw)
            annot = raw.annotations
            part_frame.loc[p_out, "eeg_amp"] = "brainvision - actichamp"

        # Get task name and output name
        taskname = "eegsvr"
        outname = "%s_task-%s_eeg.vhdr" % (p_out, taskname)

        # Load behavioral data
        behav = pd.read_csv(
            opj(
                source_dir,
                p,
                [
                    i
                    for i in os.listdir(opj(source_dir, p))
                    if "-EEG_SVR_O" in i and ".csv" in i
                ][0],
            )
        )
        # Get wide info for participant
        part_frame.loc[p_out, "date"] = behav["date"].iloc[0]
        part_frame.loc[p_out, "temp_low"] = behav["low"].iloc[0]
        part_frame.loc[p_out, "temp_high"] = behav["high"].iloc[0]
        part_frame.loc[p_out, "brightness"] = behav["brightness"].iloc[0]


        # Drop rows for practice trials and pauses
        behav = behav[~behav["reps.thisRepN"].isna()].reset_index(drop=True)

        # Make sure no missing trials in behav
        assert len(behav) == 160

        # Create trial type list combining Hz and pain conditions
        trial_type = []
        behav["temp_condition"]
        for i in range(len(behav)):
            row = behav.iloc[[i]]
            if row["temp_condition"].iloc[0] == "low_pain":
                suffix = "Lo"
            elif row["temp_condition"].iloc[0] == "high_pain":
                suffix = "Hi"
            if row["Hz_condition"].iloc[0] == "controle":
                prefix = "CN"
            else:
                prefix = str(row["Hz_condition"].iloc[0])[0:2]
            trial_type.append("wait")
            trial_type.append(prefix + "hz")
            trial_type.append(prefix + '/' + suffix)

        # Crete events frame from annotations
        events_frame = pd.DataFrame(
            data=dict(
                onset=[dict(annot[i])["onset"] for i in range(len(annot))],
                duration=0,
                sample=[
                    int(dict(annot[i])["onset"] * raw.info["sfreq"])
                    for i in range(len(annot))
                ],
                trial_type=[dict(annot[i])["description"] for i in range(len(annot))],
                value=[events_desc[annot[i]["description"]] for i in range(len(annot))],
            )
        )

        # Keep only task relevant events in the events frame
        keep_list = ["wait", "CNhz", "CNLo", "CNHi", "10Lo", "10Hi", "10hz", "20hz", "20Lo", "20Hi", "40hz", "40Lo", "40Hi", "Pain_start/P  1", "Svr_start/S  1", "Wait_start/W  1"]
        events_frame = events_frame[events_frame["trial_type"].isin(keep_list)].reset_index(drop=True)


        # Add trial type to events frame
        events_frame["trial_type"] = events_frame["trial_type"].astype(str)
        # Remove unwanted triggers in events frame for brainvision
        events_frame = events_frame[events_frame["trial_type"] != "New Segment/"]
        events_frame = events_frame[events_frame["trial_type"] != "Rec_start/R  1"]
        events_frame = events_frame[events_frame["trial_type"] != "Photo_sensor/P  1"]
        # Reset index
        events_frame = events_frame.reset_index(drop=True)

        # Repeat each trial three times to fit with eeg data (has one row per trigger (3 per trial)
        behav_merge = pd.DataFrame(
            np.repeat(behav.values, 3, axis=0), columns=behav.columns
        )
        raw.info["sfreq"]
        assert len(events_frame) == len(behav_merge)

        # Merge behav and events frame
        events_frame = pd.concat([events_frame, behav_merge], axis=1)
        # Add distance from previous event for sanity check
        events_frame["distance_from_previous"] = [events_frame["onset"][0]] + list(
            np.diff(events_frame["onset"])
        )

        # Add duration of each event as required by BIDS
        events_frame["duration"] = 0

        # Make sure no missing triggers in frame
        assert len(events_frame) == 480

        # TEMPERATURE recordings
        # Find time of first heat stim of each block in eeg
        first_stim_onset = []
        for blocks in range(10):
            bframe = events_frame[events_frame["block.thisN"] == blocks].reset_index()
            first_stim_onset.append(bframe.iloc[2]["onset"])

        # Create a list of list by pairing the values in first_stim_onset
        # To create pairs since two blocs were recorded in each temperature file
        new_first_stim_onset = []
        for i in range(0, len(first_stim_onset), 2):
            new_first_stim_onset.append([first_stim_onset[i], first_stim_onset[i + 1]])

        # Load temperature files for each segment and center on eeg trigger
        all_temp_files = [i for i in os.listdir(opj(source_dir, p)) if "protocol" in i]

        # Load temperature files
        all_temp_frames = []
        # Loop through temperature files, load and center on eeg trigger
        for idx, (temp_files, eegons) in enumerate(
            zip(["1-2", "3-4", "5-6", "7-8", "9-10"], new_first_stim_onset)
        ):
            # Load temperature file
            temp = pd.read_csv(
                opj(source_dir, p, [i for i in all_temp_files if temp_files in i][0]),
                header=None,
            )
            # Rename columns
            temp.columns = [
                "time",
                "step",
                "type",
                "temp1",
                "temp2",
                "temp3",
                "temp4",
                "temp5",
            ]

            # Get numeric step number to split blocks
            temp_steps_mum = []
            for t in range(len(temp)):
                temp_steps_mum.append(int(temp["step"].iloc[t][4:]))
            temp["step_num"] = temp_steps_mum

            # Add file name
            temp["file"] = (
                str(idx) + "_" + [i for i in all_temp_files if temp_files in i][0]
            )
            # Create a list of eegons for each row to get the time of the first trigger
            # for each block
            eegons_list = np.where(temp["step_num"] > 33, eegons[1], eegons[0])
            time_first_temp0 = temp["time"].iloc[
                np.argwhere(np.array(temp["type"].astype(str)) == "STIMULATE")[0][0]
            ]
            block2 = temp[temp["step_num"] > 33]
            time_first_temp1 = block2["time"].iloc[
                np.argwhere(np.array(block2["type"].astype(str)) == "STIMULATE")[0][0]
            ]
            time_first_temp = np.asarray(
                np.where(temp["step_num"] > 33, time_first_temp1, time_first_temp0)
            )

            # Center on eeg trigger of first stim in each block
            temp["time_sync"] = temp["time"] - time_first_temp

            # Add the time of the first eeg trigger for each block to get continuous time
            temp["time_sync"] = np.asarray(temp["time_sync"]) + np.asarray(eegons_list)
            # Append to list of frames
            all_temp_frames.append(temp.copy())

        # Concatenate all temp frames
        all_temp_frames = (
            pd.concat(all_temp_frames).reset_index().sort_values("time_sync")
        )

        # Get one row per stim
        all_temp_frames_stim = all_temp_frames[all_temp_frames["type"] == "STIMULATE"]

        # Get the idx at wich each step starts
        # Loop files
        low_temp = events_frame["low"][0]
        high_temp = events_frame["high"][0]
        time_shift = []
        for temp_file in all_temp_frames_stim["file"].unique():
            # Loop steps
            all_temp_frames_stim_file = all_temp_frames_stim[all_temp_frames_stim["file"] == temp_file].reset_index(drop=True)
            for s in all_temp_frames_stim_file["step"].unique():
                # Get the time of the start of the step
                step_file = all_temp_frames_stim_file.loc[
                    (all_temp_frames_stim_file["file"] == temp_file)
                    & (all_temp_frames_stim_file["step"] == s), :]

                t0 = all_temp_frames_stim_file.loc[
                    (all_temp_frames_stim_file["file"] == temp_file)
                    & (all_temp_frames_stim_file["step"] == s),
                    "time"].values[0]
                
                # Get the temperature of the step
                temps = np.array(
                    step_file[["temp1", "temp2", "temp3", "temp4", "temp5"]].values
                )
                # Check if a low or high temperature is present
                
                
                # Get the first time the temperature of any zone is at 0.1 from target
                type = np.argmin(
                    [np.abs(np.max(temps) - low_temp).min(),
                        np.abs(np.max(temps) - high_temp).min(),
                        np.abs(np.max(temps)- 35).min(),
                    ]
                )


                if type == 0:
                    temp = low_temp
                elif type == 1:
                    temp = high_temp
                else:
                    temp = np.max(temps)  # If no low or high temp, use max temp

                t1_idx = np.where(temps >= temp-0.3)[0][0]  # Get the index of the temperature plateau start in the step
                t1 = step_file["time"].values[t1_idx]

                time_shift.append(t1 - t0)  # Time shift to apply to the step

        time_shift = 0.75  # Set a fixed time shift for all participants

        # assert len(time_shift) == 160
        assert np.all(np.array(time_shift) < 2.0)  # Make sure no time shift is 

        # Get max time for each step
        all_temp_frames_stim = (
            all_temp_frames_stim.groupby(["file", "step"])
            .max()
            .reset_index()
            .sort_values(by="time_sync")
        ).reset_index(drop=True)

        # Fix time (need onset, min time for each step)
        all_temp_frames_stim_2 = (
            all_temp_frames_stim.groupby(["file", "step"])
            .min()
            .reset_index()
            .sort_values(by="time_sync")
        ).reset_index(drop=True)

        all_temp_frames_stim["time_sync"] = all_temp_frames_stim_2["time_sync"]

        all_temp_frames_stim_merge = pd.DataFrame(
            np.repeat(all_temp_frames_stim.values, 3, axis=0),
            columns=all_temp_frames_stim.columns,
        )

        assert len(all_temp_frames_stim_merge) == 480

        events_frame = pd.concat([events_frame, all_temp_frames_stim_merge], axis=1)
        

        # Assing stim based on temperature
        stim = []
        for j in range(len(all_temp_frames_stim_merge)):
            type = np.argmin(
                [
                    np.abs(
                        all_temp_frames_stim_merge["temp1"].iloc[j]
                        - events_frame["low"][0]
                    ),
                    np.abs(
                        all_temp_frames_stim_merge["temp1"].iloc[j]
                        - events_frame["high"][0]
                    ),
                ]
            )
            if type == 0:
                stim.append("low_pain")
            else:
                stim.append("high_pain")
        
        # Make sure temp condition is assigned correctly
        if "042" not in p:
            assert list(events_frame["temp_condition"]) == stim
        else:
            events_frame["temp_condition"] = stim
            # Fix the trial_type for participant 042,
            # mixup in the temperature condition
            trial_type = []
            value = []
            for i in range(len(events_frame)):
                row = events_frame.iloc[[i]]
                if row["temp_condition"].iloc[0] == "low_pain":
                    suffix = "Lo"
                elif row["temp_condition"].iloc[0] == "high_pain":
                    suffix = "Hi"
                if row["Hz_condition"].iloc[0] == "controle":
                    prefix = "CN"
                else:
                    prefix = str(row["Hz_condition"].iloc[0])[0:2]
                if row['trial_type'].iloc[0] == 'wait':
                    trial_type.append("wait")
                    value.append(events_desc[trial_type[-1].replace('/', '')])
                    trial_type.append(prefix + "hz")
                    value.append(events_desc[trial_type[-1].replace('/', '')])
                    trial_type.append(prefix + '/' +  suffix)
                    value.append(events_desc[trial_type[-1].replace('/', '')])
            events_frame['value'] = value
        # # Add stim to events frame
        # events_frame["temp_condition"] = stim

        # Rename trial type so all files have the triggers
        events_frame["trial_type"] = trial_type


        # # Make sure temp condition is assigned correctly
        # assert list(events_frame["temp_condition"]) == stim
        events_frame["trial_type"] = trial_type

        # Drop trials with no stim recorded
        # events_frame = events_frame[events_frame["trial_type"] != "drop"]
        # events_frame = events_frame[events_frame["trial_type"] != "drophz"]

        # Shift pain trigger forward by 0.75 s to align with temperature plateau
        onsets = events_frame["onset"].values
        onsets =  np.where(events_frame["trial_type"].str.contains("Lo") + events_frame["trial_type"].str.contains("Hi"), onsets + time_shift, onsets)
        # onsets =  np.where(events_frame["trial_type"].str.contains("Lo") + events_frame["trial_type"].str.contains("Hi"), onsets + np.repeat(time_shift, 3), onsets)



        events_frame["onset"] = onsets
        events_frame["sample"] = [int(i * raw.info["sfreq"]) for i in onsets]


        # Add annot to EEG file and remove stim channels
        annot_fix = mne.Annotations(
            onset=[
                dict(events_frame.iloc[i])["onset"] for i in range(len(events_frame))
            ],
            description=[
                dict(events_frame.iloc[i])["trial_type"]
                for i in range(len(events_frame))
            ],
            duration=[
                dict(events_frame.iloc[i])["duration"] for i in range(len(events_frame))
            ],
            ch_names=[raw.ch_names for i in range(len(events_frame))],
        )

        raw = raw.set_annotations(annot_fix)
        # Remove stim channels
        raw = raw.pick_types(eeg=True)

        # Drop channels not in all participants (and empty reference in EGI)
        if vhdr == False:
            raw.drop_channels(["FCz", "Iz"])

        # Export to brainvision format
        mne.export.export_raw(
            opj(bids_dir, p_out, "eeg", outname), raw, add_ch_type=True, overwrite=True
        )

        # Save channels file
        channels_file(raw.ch_names).to_csv(
            opj(bids_dir, p_out, "eeg", outname.replace("_eeg.vhdr", "_channels.tsv")),
            index=False,
            sep="\t",
        )

        # Save json file
        eeg_json_out = eeg_json()
        eeg_json_out["TaskName"] = "eegsvr"
        eeg_json_out["TaskDescription"] = (
            "Thermal stimulation with visual rhytmic stimulation at different frequencies"
        )

        writetojson(
            opj(bids_dir, p_out, "eeg", outname.replace(".vhdr", ".json")), eeg_json_out
        )

        # Plot temperature and triggers to check alignment
        plt.figure(figsize=(20, 4))
        plt.plot(
            all_temp_frames["time_sync"],
            all_temp_frames["temp1"],
            label="temperature",
            linewidth=2,
        )
        count = 0
        count_high = 0
        count_low = 0
        for e in range(len(events_frame)):
            # Only label the first 3 triggers
            count += 1

            if "Hi" in events_frame.iloc[e]["trial_type"]:
                plt.axvline(
                    events_frame.iloc[e]["onset"],
                    color="red",
                    linestyle="--",
                    alpha=0.5,
                    label="trigger thermode high" if count_high == 0 else "",
                )
                count_high += 1
            elif "Lo" in events_frame.iloc[e]["trial_type"]:
                plt.axvline(
                    events_frame.iloc[e]["onset"],
                    color="green",
                    linestyle="--",
                    alpha=0.5,
                    label="trigger thermode low" if count_low == 0 else "",
                )
                count_low += 1
            elif "hz" in events_frame.iloc[e]["trial_type"]:
                plt.axvline(
                    events_frame.iloc[e]["onset"],
                    color="orange",
                    linestyle="--",
                    alpha=0.5,
                    label="trigger vrs" if count < 4 else "",
                )
            else:
                plt.axvline(
                    events_frame.iloc[e]["onset"],
                    color="gray",
                    linestyle="--",
                    alpha=0.2,
                    label="trigger wait" if count < 4 else "",
                )
        plt.axhline(
            events_frame["low"][0], linestyle="--", color="green", label="low pain"
        )
        plt.axhline(
            events_frame["high"][0], linestyle="--", color="red", label="high pain"
        )
        plt.xlabel("Time (s)", fontsize=20)
        plt.ylabel("Temperature (C)", fontsize=20)
        plt.legend()
        plt.title(p_out, fontsize=20)
        plt.savefig(
            opj(
                bids_dir,
                "derivatives",
                "eeg_import_figs",
                p_out + "_temp_vs_eegtrig2.png",
            ),
            dpi=600,
        )
        plt.close()

        # Save temperature and events frame
        all_temp_frames.to_csv(
            opj(bids_dir, p_out, "eeg", outname.replace("_eeg.vhdr", "_stim.tsv")),
            sep="\t",
            index=False,
        )

        events_frame.to_csv(
            opj(bids_dir, p_out, "eeg", outname.replace("_eeg.vhdr", "_events.tsv")),
            sep="\t",
            index=False,
        )


# Questionnaires
iastay2 = pd.read_csv(opj(source_dir, 'iasta_y2.csv'))
iastay2.index = iastay2['#Participant']

iastay1 = pd.read_csv(opj(source_dir, 'iasta_y1.csv'))
iastay1.index = iastay1['#Participant']

socio = pd.read_csv(opj(source_dir, 'socio.csv'))
socio.index = socio['  # Participant  ']

pcs = pd.read_csv(opj(source_dir, 'pcs.csv'))
pcs.index = pcs['# du participant:']

part = list(part_frame.index)

for p in part:

    part_frame.loc[p, "age"] = int(socio.loc[p, "Quel est votre âge en années? "])
    if str(socio.loc[p, "Quel sexe vous a été assigné à la naissance? "]) == "Masculin":
        part_frame.loc[p, "sex"] = "m"
        part_frame.loc[p, "ismale"] = 1
    elif str(socio.loc[p, "Quel sexe vous a été assigné à la naissance? "]) == "Féminin":
        part_frame.loc[p, "sex"] = "f"
        part_frame.loc[p, "ismale"] = 0
    else:
        part_frame.loc[p, "sex"] = "other"
        part_frame.loc[p, "ismale"] = "nan"

    part_frame.loc[p, "gender"] = socio.loc[p, "Quel est votre genre? "]

    part_frame.loc[p, "handedness"] = socio.loc[p, "Quelle est votre main dominante? "]
    if str(socio.loc[p, "Quelle est votre main dominante? "]) == "Droite":
        part_frame.loc[p, "right_handed"] = 1
    elif str(socio.loc[p, "Quelle est votre main dominante? "]) == "Gauche":
        part_frame.loc[p, "right_handed"] = 0
    else:
        part_frame.loc[p, "right_handed"] = "nan"

    # Add all other data to the frame
    for c in range(len(socio.columns)):
        part_frame.loc[p, "qsocio_" + list(socio.columns)[c]] = socio.loc[
            p, list(socio.columns)[c]
        ]

    # Add IASTA-Y2 and IASTA-Y1 scores
    all_iasta2 = []
    for c in range(2, len(iastay2.columns)):
        try:
            part_frame.loc[p, "qiastay2_" + list(iastay2.columns)[c]] = int(
                str(iastay2.loc[p, list(iastay2.columns)[c]])[0]
            )
        except:
            part_frame.loc[p, "qiastay2_" + list(iastay2.columns)[c]] = "nan"
        all_iasta2.append(int(str(iastay2.loc[p, list(iastay2.columns)[c]])[0]))
    assert len(all_iasta2) == 20
    # Invert scores for some columns [0, 2, 5, 6, 9, 12, 13, 15, 18]
    all_iasta2 = np.asarray(all_iasta2)
    all_iasta2[[0, 2, 5, 6, 9, 12, 13, 15, 18]] = (
        5 - all_iasta2[[0, 2, 5, 6, 9, 12, 13, 15, 18]]
    )
    # Add total
    part_frame.loc[p, "iastay2_total"] = np.sum(all_iasta2)

    all_iasta1 = []
    for c in range(2, len(iastay1.columns)):
        try:
            part_frame.loc[p, "qiastay1_" + list(iastay1.columns)[c]] = int(
                str(iastay1.loc[p, list(iastay1.columns)[c]])[0]
            )
        except:
            part_frame.loc[p, "qiastay1_" + list(iastay1.columns)[c]] = "nan"
        all_iasta1.append(int(str(iastay1.loc[p, list(iastay1.columns)[c]])[0]))
    assert len(all_iasta1) == 20
    # Invert scores for some columns [0,  1,  4,  7,  9, 10, 14, 15, 18, 19]
    all_iasta1 = np.asarray(all_iasta1)
    all_iasta1[[0, 1, 4, 7, 9, 10, 14, 15, 18, 19]] = (
        5 - all_iasta1[[0, 1, 4, 7, 9, 10, 14, 15, 18, 19]]
    )
    # Add total
    part_frame.loc[p, "iastay1_total"] = np.sum(all_iasta1)
    # Add PCS scores
    all_pcs = []
    for c in range(2, len(pcs.columns)):
        try:
            part_frame.loc[p, "qpcs_" + list(pcs.columns)[c]] = int(
                str(pcs.loc[p, list(pcs.columns)[c]])[0]
            )
            all_pcs.append(int(str(pcs.loc[p, list(pcs.columns)[c]])[0]))
        except:
            part_frame.loc[p, "qpcs_" + list(pcs.columns)[c]] = "nan"

    if len(all_pcs) == 13:
        # Add total
        part_frame.loc[p, "pcs_total"] = np.sum(all_pcs)
    else:
        part_frame.loc[p, "pcs_total"] = "nan"


# Add journal data
journal = pd.read_csv(opj(source_dir, "journal.csv"), sep=",")
journal.index = journal["Participant"]
for p in journal.index:
    for c in range(1, len(journal.columns)):
        part_frame.loc[p, "journal_" + journal.columns[c]] = journal.loc[
            p, journal.columns[c]
        ]


# Fill empty values with "nan"
part_frame = part_frame.fillna("nan")

# # Create participants.tsv file
part_frame.reset_index(drop=False).to_csv(
    opj(bids_dir, "participants_full.tsv"), sep="\t", index=False
)

# Create a simple participants.tsv file, mne-bids does not like the full one
part_frame_simple = part_frame.copy()
part_frame_simple = part_frame_simple[
    [   "sex",
        "age"]]
part_frame_simple.reset_index(drop=False).to_csv(
    opj(bids_dir, "participants.tsv"), sep="\t", index=False
)


# Data set level file
dataset_description = {
    "Name": "EEG pain markers",
    "BIDSVersion": "1.9.0",
    "Authors": ["Roy, N.", "Coll, MP", "Coll LAB"],
    "EthicsApprovals": ["CIUSS-CN 2023-2487"],
    "License": "CC-BY-4.0",
}
writetojson(opj(bids_dir, "dataset_description.json"), dataset_description)
