"""author: mpcoll.

Perform TFR group-level analyses for the EEG SVR study with no channel flipping for left-handed participants.

"""

import mne
import pandas as pd
import numpy as np
import os
from os.path import join as opj
from mne.report import Report
import matplotlib.pyplot as plt
from mne.baseline import rescale
from mne.stats import bootstrap_confidence_interval
import seaborn as sns
from coll_lab_eeg_pipeline import (
    plot_tfr_nice_spectro,
    plot_tfr_nice_topo,
    rm_ttest_tfr,
    plot_clusters,
)
import pingouin as pg

import matplotlib.font_manager as fm
import matplotlib


# Use arial narrow font
font_path = "arialnarrow.ttf"
font_prop = fm.FontProperties(fname=font_path)
matplotlib.rc("font", family=font_prop.get_name())
plt.rcParams["font.family"] = "Arial Narrow"

###############################
# Parameters
###############################
bidsroot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Output folder
derivpath = opj(bidsroot, "derivatives")

fig_out_fold = opj(derivpath, "figures")
stats_out_fold = opj(derivpath, "stats")
if not os.path.exists(fig_out_fold):
    os.makedirs(fig_out_fold)
if not os.path.exists(stats_out_fold):
    os.makedirs(stats_out_fold)

# Frequency bands definitions
freq_bands = {
    "theta": [4, 8],
    "alpha": [8, 13],
    "beta": [13, 30],
    "gamma": [30, 80],
}

colormap = "RdBu_r"  # Colormap for TFR plots

# Number of permutations for cluster-based permutation tests
n_perms = 2000
n_jobs = 20 # Number of jobs for permutation test

# Get participants
part = sorted([s for s in os.listdir(derivpath) if "sub-" in s and "._" not in s])


# read participatns.tsv to get handedness info
participants_frame = pd.read_csv(opj(bidsroot, "participants_full.tsv"), sep="\t")
participants_frame.index = participants_frame["participant_id"]

# Channels to plot
chans_to_plot = [
    [
        "Cz",
        "CPz",
        "C1",
        "CP1",
        "C2",
        "CP2",
        "C3",
        "CP3",
        "C4",
        "CP4",
        "C5",
        "CP5",
        "C6",
        "CP6",
    ]
]
# Channels for bar plots and statistical tests in ROIs
chans_bar_plots = [
    "Cz",
    "CPz",
    "C1",
    "CP1",
    "C2",
    "CP2",
    "C3",
    "CP3",
    "C4",
    "CP4",
    "C5",
    "CP5",
    "C6",
    "CP6",
]


chans_to_plot_flat = []
for c in chans_to_plot:
    if type(c) is list:
        chans_to_plot_flat.extend(c)
    else:
        chans_to_plot_flat.append(c)
# Get unique channels
chans_to_plot_flat = list(set(chans_to_plot_flat))


##############################
# Load condition files
###############################

# Initialize a dictionary to hold TFR data for each condition
tfr_dict = dict()
tfrpain_all = dict()

# Initialize dictionaries for each condition
(
    tfr_dict["High"],
    tfr_dict["Low"],
    tfr_dict["20"],
    tfr_dict["40"],
    tfr_dict["10"],
    tfr_dict["CN"],
) = (dict(), dict(), dict(), dict(), dict(), dict())

n_left_handed = 0
ch_names = None
for p in part:
    tfr_dict["High"][p] = []
    tfr_dict["Low"][p] = []
    tfr_dict["20"][p] = []
    tfr_dict["40"][p] = []
    tfr_dict["10"][p] = []
    tfr_dict["CN"][p] = []
    for cond in [
        "20Hi",
        "20Lo",
        "10Hi",
        "10Lo",
        "40Hi",
        "40Lo",
        "CNHi",
        "CNLo",
    ]:

        # Load averaged TFR for each condition
        evoked = mne.time_frequency.read_tfrs(
            opj(derivpath, p, "eeg", f"{p}_task-eegsvr_power+{cond}_avg-tfr.h5")
        )

        # # Rename channels if left-handed because stimululation was done on the right side
        # if participants_frame.loc[p, "handedness"] == "Gauche":
        #     if cond == "20Hi":
        #         n_left_handed += 1
        #     print("Flipping channels for left-handed participant:", p)
        #     mne.channels.rename_channels(
        #         evoked.info,
        #         {
        #             "Fp1": "Fp2",
        #             "Fp2": "Fp1",
        #             "F3": "F4",
        #             "F4": "F3",
        #             "F7": "F8",
        #             "F8": "F7",
        #             "FT9": "FT10",
        #             "FT10": "FT9",
        #             "FC5": "FC6",
        #             "FC6": "FC5",
        #             "FC1": "FC2",
        #             "FC2": "FC1",
        #             "C3": "C4",
        #             "C4": "C3",
        #             "T7": "T8",
        #             "T8": "T7",
        #             "TP9": "TP10",
        #             "TP10": "TP9",
        #             "CP5": "CP6",
        #             "CP6": "CP5",
        #             "CP1": "CP2",
        #             "CP2": "CP1",
        #             "P3": "P4",
        #             "P4": "P3",
        #             "P7": "P8",
        #             "P8": "P7",
        #             "O1": "O2",
        #             "O2": "O1",
        #             "AF7": "AF8",
        #             "AF8": "AF7",
        #             "AF3": "AF4",
        #             "AF4": "AF3",
        #             "F1": "F2",
        #             "F2": "F1",
        #             "F5": "F6",
        #             "F6": "F5",
        #             "FT7": "FT8",
        #             "FT8": "FT7",
        #             "FC3": "FC4",
        #             "FC4": "FC3",
        #             "C1": "C2",
        #             "C2": "C1",
        #             "C5": "C6",
        #             "C6": "C5",
        #             "TP7": "TP8",
        #             "TP8": "TP7",
        #             "CP3": "CP4",
        #             "CP4": "CP3",
        #             "P1": "P2",
        #             "P2": "P1",
        #             "P5": "P6",
        #             "P6": "P5",
        #             "PO7": "PO8",
        #             "PO8": "PO7",
        #             "PO3": "PO4",
        #             "PO4": "PO3",
        #         },
        #     )

        #     # Reorder channels to match the original order
        #     evoked.reorder_channels(ch_names)
        #     # Set the montage to EasyCap M1 to reposition the channels
        #     evoked.info.set_montage("easycap-M1")

        # else:
        if ch_names is None:
            # Set the montage to EasyCap M1 to reposition the channels
            ch_names = evoked.info["ch_names"]

        # Apply baseline at the condition level
        evoked.apply_baseline(mode="logratio", baseline=(-1.75, -0.750))

        # Crop the TFR to the desired time window
        evoked.crop(tmin=-1, tmax=5)

        # Append to the appropriate condition list
        if "Hi" in cond:
            tfr_dict["High"][p].append(evoked.copy())
        elif "Lo" in cond:
            tfr_dict["Low"][p].append(evoked.copy())
        if "20" in cond:
            tfr_dict["20"][p].append(evoked.copy())
        elif "40" in cond:
            tfr_dict["40"][p].append(evoked.copy())
        elif "10" in cond:
            tfr_dict["10"][p].append(evoked.copy())
        elif "CN" in cond:
            tfr_dict["CN"][p].append(evoked.copy())

    # Average across conditions for each participant
    tfr_dict["High"][p] = mne.grand_average(tfr_dict["High"][p])
    tfr_dict["Low"][p] = mne.grand_average(tfr_dict["Low"][p])
    tfr_dict["20"][p] = mne.grand_average(tfr_dict["20"][p])
    tfr_dict["40"][p] = mne.grand_average(tfr_dict["40"][p])
    tfr_dict["10"][p] = mne.grand_average(tfr_dict["10"][p])
    tfr_dict["CN"][p] = mne.grand_average(tfr_dict["CN"][p])

# Assert all files in the dict have the same channels order
for cond in ["High", "Low", "20", "40", "10", "CN"]:
    for p in part:
        if tfr_dict[cond][p].info["ch_names"] != ch_names:
            raise ValueError(
                f"Channels for participant {p} in condition {cond} do not match the expected channels order."
            )

##################################
# High vs Low pain comparison
##################################

# Grand average and plot TFRs
tfr_avg_high = mne.grand_average([f for f in tfr_dict["High"].values()])
tfr_avg_low = mne.grand_average([f for f in tfr_dict["Low"].values()])
# Difference High - Low
tfr_diff = mne.combine_evoked([tfr_avg_high, tfr_avg_low], weights=[1, -1])


##################################
# Plot TFRs for High vs Low pain conditions
##################################

for avg_tfr, cond in zip(
    [tfr_avg_high, tfr_avg_low, tfr_diff], ["High", "Low", "HighvsLow"]
):
    for c in chans_to_plot:
        # Show the ylim and only for the high pain condition
        if "High" in cond and "vs" not in cond:
            show_colorbar = False
            hide_ylabel = False
            hide_yticks = False
            title = "High pain"
        elif "vs" in cond:
            show_colorbar = True
            hide_ylabel = True
            hide_yticks = True
            title = "Difference (High - Low)"
        else:
            show_colorbar = False
            hide_ylabel = True
            title = "Low pain"
            hide_yticks = True

        plot_tfr_nice_spectro(
            avg_tfr.copy(),
            c,
            title=title,
            show=False,
            vlim=[-0.1, 0.1],
            figsize=(2, 1),
            save_path=fig_out_fold,
            nameout=f"tfr_spectro_{cond}_{c}",
            extension="svg",
            fontsize=10,
            cbar=show_colorbar,
            hide_ylabel=hide_ylabel,
            cbar_label="Power (log ratio)",
            remove_yticklabels=hide_yticks,
            bbox_inches="tight",
            cmap=colormap,
            custom_yticks=np.arange(10, 90, 10),
            custom_xticks=np.arange(0, 6, 1),
        )
    for key, val in freq_bands.items():
        if "High" in cond and "vs" not in cond:
            if key == "gamma":
                ylabel = "Gamma"
            elif key == "beta":
                ylabel = "Beta"
            elif key == "alpha":
                ylabel = "Alpha"
            elif key == "theta":
                ylabel = "Theta"
        else:
            ylabel = ""

        if "vs" in cond and "theta" in key:
            title = "Difference"
        elif "Low" in cond and "theta" in key:
            title = "Low pain"
        elif "High" in cond and "vs" not in cond and "theta" in key:
            title = "High pain"
        else:
            title = ""

        if "vs" in cond and "alpha" in key:
            cbar = True
        else:
            cbar = False

        plot_tfr_nice_topo(
            avg_tfr,
            val[0],
            val[1],
            tmin=0,
            tmax=5,
            save_path=fig_out_fold,
            nameout=f"tfr_topo_{cond}_{key}",
            title=title,
            vlim=[-0.1, 0.1],
            figsize=(0.75, 0.75),
            ylabel=ylabel,
            cbar=cbar,
            cmap=colormap,
            title_offset=0.0,
            fontsize=10,
            extension="svg",
            cbar_label="Power (log ratio)",
            mask=np.asarray([1 if c in chans_bar_plots else 0 for c in ch_names]),
            mask_params=dict(
                marker="o",
                markerfacecolor="w",
                markeredgecolor="k",
                linewidth=0,
                markersize=1.5,
            ),
        )


##################################
# Plot average power for High vs Low pain conditions (bar graph)
##################################
#

# Get data for bar graph. Average across time and frequency for each condition and each frequency band and channel and put everything in a dataframe
all_means_frame = []
for hi, lo in zip(tfr_dict["High"].values(), tfr_dict["Low"].values()):
    for key, val in freq_bands.items():
        # Loop chans to plot but only non list items of it
        for chan in chans_bar_plots:

            times = [0, 5]

            # Get the data for each condition
            hi_data = (
                hi.copy()
                .crop(tmin=times[0], tmax=times[1], fmin=val[0], fmax=val[1])
                .pick(chan)
                .data.mean(axis=2)
                .mean(axis=1)
            )  # Average across time and frequency
            lo_data = (
                lo.copy()
                .crop(tmin=times[0], tmax=times[1], fmin=val[0], fmax=val[1])
                .pick(chan)
                .data.mean(axis=2)
                .mean(axis=1)
            )  # Average across time and frequency

            # Create a DataFrame with the data
            df = pd.DataFrame(
                {
                    "participant": [hi.info["subject_info"]["his_id"]] * len(hi_data),
                    "condition": ["High"] * len(hi_data),
                    "channel": chan,
                    "frequency_band": key,
                    "power": hi_data,
                }
            )
            df_low = pd.DataFrame(
                {
                    "participant": [lo.info["subject_info"]["his_id"]] * len(lo_data),
                    "condition": ["Low"] * len(lo_data),
                    "channel": chan,
                    "frequency_band": key,
                    "power": lo_data,
                }
            )
            # Append the DataFrame to the list
            all_means_frame.append(df.copy())
            all_means_frame.append(df_low.copy())
# Concatenate all DataFrames into a single DataFrame
all_means_frame = pd.concat(all_means_frame, ignore_index=True)


# Select centro-parietal channels for bar graph

all_means_frame = all_means_frame[all_means_frame["channel"].isin(chans_bar_plots)]

# Average across channels
all_means_frame = (
    all_means_frame.reset_index()
    .groupby(["participant", "condition", "frequency_band"])
    .mean(numeric_only=True)
    .reset_index()
)


# Create a bar graph for each frequency band and channel
fig, ax = plt.subplots(figsize=(2, 1.5))
sns.boxplot(
    data=all_means_frame,
    x="frequency_band",
    y="power",
    hue="condition",
    ax=ax,
    palette="Reds",
    hue_order=["Low", "High"],
    order=["theta", "alpha", "beta", "gamma"],
    showfliers=False,
    linewidth=0.5,
)  # Use standard deviation as error bars
sns.stripplot(
    data=all_means_frame,
    x="frequency_band",
    y="power",
    hue="condition",
    ax=ax,
    palette="Reds",
    hue_order=["Low", "High"],
    order=["theta", "alpha", "beta", "gamma"],
    dodge=True,
    alpha=0.9,
    size=2,
    linewidth=0.5,
    edgecolor="black",
)
plt.tick_params(axis="both", which="major", labelsize=6)
plt.legend(loc="upper left")
plt.xlabel("Frequency band", fontsize=7)
plt.ylabel("Power centro-parietal sites (log ratio)", fontsize=7)
# Change legend labels and font size and title

# Change legend handles
handles, labels = plt.gca().get_legend_handles_labels()
plt.legend(
    handles[:2], ["Low", "High"], loc="lower right", fontsize=4, frameon=False
).set_title(
    "Pain intensity",
    prop={"size": 5},
)

plt.xticks([0, 1, 2, 3], ["Theta", "Alpha", "Beta", "Gamma"])
plt.savefig(
    opj(fig_out_fold, "tfr_bar_graph_high_vs_low.svg"),
    bbox_inches="tight",
    transparent=True,
)

##################################
# T-test between High and Low pain for each frequency band
##################################

# Do t-test between High and Low pain for each frequency band, save in a frame
stats_frame = []
for key, val in freq_bands.items():
    hi_data = all_means_frame[
        (all_means_frame["condition"] == "High")
        & (all_means_frame["frequency_band"] == key)
    ]["power"].values
    lo_data = all_means_frame[
        (all_means_frame["condition"] == "Low")
        & (all_means_frame["frequency_band"] == key)
    ]["power"].values

    # Perform t-test
    pg_results = pg.ttest(hi_data, lo_data, paired=True)
    pg_results["frequency_band"] = key
    pg_results["pval_bonferroni"] = pg_results["p-val"] * len(freq_bands)
    pg_results.index = ["Paired t-test High vs Low in " + key]
    # Add the results to the DataFrame
    stats_frame.append(pg_results.copy())
stats_frame = pd.concat(stats_frame)
stats_frame.to_csv(opj(stats_out_fold, "tfr_stats_high_vs_low_ttests.csv"))

# ##############################
# # Permutation t-test to compare High and Low pain
# ##############################
# Permutation test for High vs Low pain
results_dict = rm_ttest_tfr(
    tfr_dict["High"],
    tfr_dict["Low"],
    clusters=True,
    decimate=None,
    that_correction=True,
    n_permutations=n_perms,
    n_jobs=n_jobs,
)


# Save clusters stats to csv
results_dict["cluster_frame"].sort_values("p-values", inplace=True)
results_dict["cluster_frame"].to_csv(
    opj(stats_out_fold, "tfr_stats_high_vs_low_clusters.csv")
)
# Extract the t-values and p-values from the results
t_vals = results_dict["t_stat_evoked"]
p_vals = results_dict["p_val_evoked"]

# Save the t-values and p-values as .h5 files
t_vals.save(opj(stats_out_fold, "tfr_high_vs_low_tvals-ave.h5"), overwrite=True)
p_vals.save(opj(stats_out_fold, "tfr_high_vs_low_pvals-ave.h5"), overwrite=True)
# Save the results dict as a .npy file
np.save(opj(stats_out_fold, f"high_vs_low_clusters.npy"), results_dict)

# Plot the clusters summary
plot_clusters(
    results_dict,
    tvals=t_vals,
    test_name="High vs Low pain ",
    figures_path=stats_out_fold,
    alpha=0.2, # Alpha level for cluster significance to plot. Make it higher to see more clusters
    x_ticks=np.arange(0, 6, 1),
    y_ticks=np.arange(10, 90, 10),
)

# Plot the results from the permutation test at each channel
for c in chans_to_plot_flat:
    plot_tfr_nice_spectro(
        t_vals,
        c,
        title=c,
        show=False,
        save_path=fig_out_fold,
        nameout=f"tfr_spectro_{cond}_{c}_tvals_high_vs_low",
        extension="svg",
        cbar_label="t-values",
        vlim=[-5, 5],
        cmap=colormap,
        mask=p_vals.copy().pick(c).data.squeeze() < 0.05,
        mask_style="mask",
    )
# ------------------------------------------------------------------------------
###########################
# Hz Conditions
###########################
# Grand Average TFRs for each frequency condition and plot
tfr_10 = mne.grand_average([f for f in tfr_dict["10"].values()])
tfr_20 = mne.grand_average([f for f in tfr_dict["20"].values()])
tfr_40 = mne.grand_average([f for f in tfr_dict["40"].values()])
tfr_cn = mne.grand_average([f for f in tfr_dict["CN"].values()])


###########################
# Plot TFRs for each frequency condition
###########################

for avg_tfr, cond in zip([tfr_10, tfr_20, tfr_40, tfr_cn], ["10", "20", "40", "CN"]):
    for c in chans_to_plot:
        # Show the ylim and only for the high pain condition
        if "CN" in cond:
            show_colorbar = False
            hide_ylabel = False
            hide_yticks = False
            title = "Control"
        elif "10" in cond:
            show_colorbar = False
            hide_ylabel = True
            hide_yticks = True
            title = "10 Hz RVS"
        elif "20" in cond:
            show_colorbar = False
            hide_ylabel = True
            hide_yticks = True
            title = "18 Hz RVS"
        elif "40" in cond:
            show_colorbar = True
            hide_ylabel = True
            hide_yticks = True
            title = "42 Hz RVS"

        plot_tfr_nice_spectro(
            avg_tfr.copy(),
            c,
            title=title,
            show=False,
            vlim=[-0.1, 0.1],
            figsize=(2, 1),
            save_path=fig_out_fold,
            nameout=f"tfr_spectro_{cond}_{c}",
            cbar_label="Power (log ratio)",
            extension="svg",
            fontsize=10,
            cbar=show_colorbar,
            hide_ylabel=hide_ylabel,
            cmap=colormap,
            remove_yticklabels=hide_yticks,
            bbox_inches="tight",
            custom_yticks=np.arange(10, 90, 10),
            custom_xticks=np.arange(0, 6, 1),
        )
    for key, val in freq_bands.items():
        if "CN" in cond:
            if key == "gamma":
                ylabel = "Gamma"
            elif key == "beta":
                ylabel = "Beta"
            elif key == "alpha":
                ylabel = "Alpha"
            elif key == "theta":
                ylabel = "Theta"
        else:
            ylabel = ""

        times = [0, 5]

        if "40" in cond and "theta" in key:
            title = "42 Hz"
        elif "20" in cond and "theta" in key:
            title = "18 Hz"
        elif "10" in cond and "theta" in key:
            title = "10 Hz"
        elif "CN" in cond and "theta" in key:
            title = "Control"
        else:
            title = ""

        if "40" in cond and "alpha" in key:
            cbar = True
        else:
            cbar = False

        plot_tfr_nice_topo(
            avg_tfr,
            val[0],
            val[1],
            tmin=times[0],
            tmax=times[1],
            save_path=fig_out_fold,
            nameout=f"tfr_topo_{cond}_{key}",
            title=title,
            vlim=[-0.1, 0.1],
            figsize=(0.75, 0.75),
            ylabel=ylabel,
            cbar=cbar,
            cbar_label="Power (log ratio)",
            title_offset=0.0,
            fontsize=10,
            cmap=colormap,
            extension="svg",
            mask=np.asarray([1 if c in chans_bar_plots else 0 for c in ch_names]),
            mask_params=dict(
                marker="o",
                markerfacecolor="w",
                markeredgecolor="k",
                linewidth=0,
                markersize=1.5,
            ),
        )


###########################
# Plot average power for each frequency condition (bar graph)
###########################

# Get data for bar graph. Average across time and frequency for each condition and each frequency band and channel and put everything in a dataframe
all_means_frame = []
for hz10, hz20, hz40, hzCN in zip(
    tfr_dict["10"].values(),
    tfr_dict["20"].values(),
    tfr_dict["40"].values(),
    tfr_dict["CN"].values(),
):
    for key, val in freq_bands.items():
        for chan in chans_bar_plots:
            times = [0, 5]

            # Get the data for each condition
            hz10_data = (
                hz10.copy()
                .crop(tmin=times[0], tmax=times[1], fmin=val[0], fmax=val[1])
                .pick(chan)
                .data.mean(axis=2)
                .mean(axis=1)
            )  # Average across time and frequency
            hz20_data = (
                hz20.copy()
                .crop(tmin=times[0], tmax=times[1], fmin=val[0], fmax=val[1])
                .pick(chan)
                .data.mean(axis=2)
                .mean(axis=1)
            )  # Average across time and frequency
            hz40_data = (
                hz40.copy()
                .crop(tmin=times[0], tmax=times[1], fmin=val[0], fmax=val[1])
                .pick(chan)
                .data.mean(axis=2)
                .mean(axis=1)
            )  # Average across time and frequency
            hzCN_data = (
                hzCN.copy()
                .crop(tmin=times[0], tmax=times[1], fmin=val[0], fmax=val[1])
                .pick(chan)
                .data.mean(axis=2)
                .mean(axis=1)
            )  # Average across time and frequency

            # Create a DataFrame with the data
            df = pd.DataFrame(
                {
                    "participant": [hz10.info["subject_info"]["his_id"]]
                    * len(hz10_data),
                    "condition": ["10 Hz"] * len(hz10_data),
                    "channel": chan,
                    "frequency_band": key,
                    "power": hz10_data,
                }
            )
            df20 = pd.DataFrame(
                {
                    "participant": [hz20.info["subject_info"]["his_id"]]
                    * len(hz20_data),
                    "condition": ["18 Hz"] * len(hz20_data),
                    "channel": chan,
                    "frequency_band": key,
                    "power": hz20_data,
                }
            )
            df40 = pd.DataFrame(
                {
                    "participant": [hz40.info["subject_info"]["his_id"]]
                    * len(hz40_data),
                    "condition": ["42 Hz"] * len(hz40_data),
                    "channel": chan,
                    "frequency_band": key,
                    "power": hz40_data,
                }
            )
            dfCN = pd.DataFrame(
                {
                    "participant": [hzCN.info["subject_info"]["his_id"]]
                    * len(hzCN_data),
                    "condition": ["Control"] * len(hzCN_data),
                    "channel": chan,
                    "frequency_band": key,
                    "power": hzCN_data,
                }
            )

            # Append the DataFrame to the list
            all_means_frame.append(df.copy())
            all_means_frame.append(df20.copy())
            all_means_frame.append(df40.copy())
            all_means_frame.append(dfCN.copy())
# Concatenate all DataFrames into a single DataFrame
all_means_frame = pd.concat(all_means_frame, ignore_index=True)


# Select centro-parietal channels for bar graph
all_means_frame = all_means_frame[all_means_frame["channel"].isin(chans_bar_plots)]

# Average across channels
all_means_frame = (
    all_means_frame.groupby(["participant", "condition", "frequency_band"])
    .mean(numeric_only=True)
    .reset_index()
)

# Create a bar graph for each frequency band and channel
fig, ax = plt.subplots(figsize=(2, 1.5))
palette = sns.color_palette("viridis", 4)

sns.boxplot(
    data=all_means_frame,
    x="frequency_band",
    y="power",
    hue="condition",
    ax=ax,
    palette=palette,
    hue_order=["Control", "10 Hz", "18 Hz", "42 Hz"],
    order=["theta", "alpha", "beta", "gamma"],
    showfliers=False,
    linewidth=0.5,
)  # Use standard deviation as error bars
sns.stripplot(
    data=all_means_frame,
    x="frequency_band",
    y="power",
    hue="condition",
    ax=ax,
    palette=palette,
    hue_order=["Control", "10 Hz", "18 Hz", "42 Hz"],
    order=["theta", "alpha", "beta", "gamma"],
    dodge=True,
    alpha=0.9,
    size=2,
    linewidth=0.5,
    edgecolor="black",
)
plt.tick_params(axis="both", which="major", labelsize=6)
plt.legend(loc="upper left", frameon=False, fontsize=6)
plt.xlabel("Frequency band", fontsize=7)
plt.ylabel("Power centro-parietal sites (log ratio)", fontsize=7)
# Change legend labels and font size and title

# Change legend handles
handles, labels = plt.gca().get_legend_handles_labels()
plt.legend(
    handles[:4],
    ["Control", "10 Hz", "18 Hz", "42 Hz"],
    loc="lower right",
    fontsize=5,
    frameon=False,
    ncols=1,
    bbox_to_anchor=(1.4, 0.25),
).set_title("RVS condition", prop={"size": 5})

plt.xticks([0, 1, 2, 3], ["Theta", "Alpha", "Beta", "Gamma"], fontsize=7)
plt.savefig(
    opj(fig_out_fold, "tfr_bar_graph_hzconditions.svg"),
    bbox_inches="tight",
    transparent=True,
)

# Do rm_anova for each frequency band
for key, val in freq_bands.items():
    test_dat = all_means_frame.loc[all_means_frame["frequency_band"] == key]
    out = pg.rm_anova(
        data=test_dat,
        dv="power",
        within=["condition"],
        subject="participant",
        correction=True,
        detailed=True,
    )
    out["frequency_band"] = key
    out.to_csv(opj(stats_out_fold, f"tfr_stats_{key}_hzconditions_rm_anova.csv"))


##############################
# Permutation t-test to compare each condition against CN
##############################

for tests in [["10", "CN"], ["20", "CN"], ["40", "CN"]]:
    results_dict = rm_ttest_tfr(
        tfr_dict[tests[0]],
        tfr_dict[tests[1]],
        clusters=True,
        decimate=None,
        that_correction=True,
        n_permutations=n_perms,
        n_jobs=n_jobs,
        adjacency_name="easycapM1",
    )

    # Save clusters stats to csv
    results_dict["cluster_frame"].sort_values("p-values", inplace=True)
    results_dict["cluster_frame"].to_csv(
        opj(stats_out_fold, f"tfr_stats_{tests[0]}_vs_{tests[1]}_clusters.csv")
    )
    # Extract the t-values and p-values from the results
    t_vals = results_dict["t_stat_evoked"]
    p_vals = results_dict["p_val_evoked"]

    np.save(
        opj(stats_out_fold, f"tfr_stats_{tests[0]}_vs_{tests[1]}_clusters.npy"),
        results_dict,
    )

    # Save the t-values and p-values as .h5 files
    t_vals.save(
        opj(stats_out_fold, f"tfr_stats_{tests[0]}_vs_{tests[1]}_tvals-ave.h5"),
        overwrite=True,
    )
    p_vals.save(
        opj(stats_out_fold, f"tfr_stats_{tests[0]}_vs_{tests[1]}_pvals-ave.h5"),
        overwrite=True,
    )

    t_vals = results_dict["t_stat_evoked"]
    # Plot the clusters summary
    if tests[0] == "10":
        cond_name = "10Hz"
    elif tests[0] == "20":
        cond_name = "18Hz"
    elif tests[0] == "40":
        cond_name = "42Hz"
    

    plot_clusters(
        results_dict,
        tvals=t_vals,
        test_name=f"{cond_name} vs Ctl. ",
        figures_path=stats_out_fold,
        alpha=0.2,
        x_ticks=np.arange(0, 6, 1),
        y_ticks=np.arange(10, 90, 10),
    )

    # Plot the results from the permutation test
    for c in chans_to_plot_flat:
        plot_tfr_nice_spectro(
            t_vals,
            c,
            title=c,
            show=False,
            save_path=fig_out_fold,
            nameout=f"tfr_spectro_{cond}_{c}_tvals_{tests[0]}_vs_{tests[1]}",
            extension="svg",
            cbar_label="t-values",
            vlim=[-0.1, 0.1],
            cmap=colormap,
            mask=p_vals.copy().pick(c).data.squeeze() < 0.05,
            mask_style="mask",
        )






