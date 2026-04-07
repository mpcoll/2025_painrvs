"""author: mpcoll."""

import os
from os.path import join as opj

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from coll_lab_eeg_pipeline import (
    plot_clusters,
    plot_tfr_nice_spectro,
    rm_ttest_tfr,
)


font_path = "arialnarrow.ttf"
font_prop = fm.FontProperties(fname=font_path)
matplotlib.rc("font", family=font_prop.get_name())
plt.rcParams["font.family"] = "Arial Narrow"

###############################################################################
# Parameters
###############################################################################
bidsroot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
derivpath = opj(bidsroot, "derivatives")
supp_derivpath = opj(bidsroot, "derivatives_suppmat")
out_root = opj(supp_derivpath, "trf_suppmat")
fig_out_fold = opj(out_root, "figures")
stats_out_fold = opj(out_root, "stats")

for folder in [out_root, fig_out_fold, stats_out_fold]:
    os.makedirs(folder, exist_ok=True)

freq_bands = {
    "theta": [4, 8],
    "alpha": [8, 13],
    "beta": [13, 30],
    "gamma": [30, 80],
}
colormap = "RdBu_r"
n_perms = 2000
n_jobs = 20

ROI_CHANNELS = [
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

CONDITION_KEYS = ["High", "Low", "10", "20", "40", "CN"]
COND_SOURCES = ["20Hi", "20Lo", "10Hi", "10Lo", "40Hi", "40Lo", "CNHi", "CNLo"]
SPECTRO_ROI_GROUPS = [ROI_CHANNELS]
CHANNELS_CLUSTER_PLOT = ROI_CHANNELS
COND_LABELS = {
    "High": "High pain",
    "Low": "Low pain",
    "10": "10 Hz RVS",
    "20": "18 Hz RVS",
    "40": "42 Hz RVS",
    "CN": "Control",
}
COND_SHORT = {"10": "10", "20": "18", "40": "42", "CN": "Control"}

flip_map = {
    "Fp1": "Fp2",
    "Fp2": "Fp1",
    "F3": "F4",
    "F4": "F3",
    "F7": "F8",
    "F8": "F7",
    "FT9": "FT10",
    "FT10": "FT9",
    "FC5": "FC6",
    "FC6": "FC5",
    "FC1": "FC2",
    "FC2": "FC1",
    "C3": "C4",
    "C4": "C3",
    "T7": "T8",
    "T8": "T7",
    "TP9": "TP10",
    "TP10": "TP9",
    "CP5": "CP6",
    "CP6": "CP5",
    "CP1": "CP2",
    "CP2": "CP1",
    "P3": "P4",
    "P4": "P3",
    "P7": "P8",
    "P8": "P7",
    "O1": "O2",
    "O2": "O1",
    "AF7": "AF8",
    "AF8": "AF7",
    "AF3": "AF4",
    "AF4": "AF3",
    "F1": "F2",
    "F2": "F1",
    "F5": "F6",
    "F6": "F5",
    "FT7": "FT8",
    "FT8": "FT7",
    "FC3": "FC4",
    "FC4": "FC3",
    "C1": "C2",
    "C2": "C1",
    "C5": "C6",
    "C6": "C5",
    "TP7": "TP8",
    "TP8": "TP7",
    "CP3": "CP4",
    "CP4": "CP3",
    "P1": "P2",
    "P2": "P1",
    "P5": "P6",
    "P6": "P5",
    "PO7": "PO8",
    "PO8": "PO7",
    "PO3": "PO4",
    "PO4": "PO3",
}

participants_frame = pd.read_csv(opj(bidsroot, "participants.tsv"), sep="\t")
participants_frame.index = participants_frame["participant_id"]
part = sorted([s for s in os.listdir(derivpath) if "sub-" in s and "._" not in s])


def rename_left_handed_channels(evoked):
    mne.channels.rename_channels(evoked.info, flip_map)


def prepare_tfr(evoked):
    evoked.apply_baseline(mode="logratio", baseline=(-1.75, -0.750))
    evoked.crop(tmin=-1, tmax=5)
    return evoked


def load_participant_tfrs():
    tfr_roi = {key: {} for key in CONDITION_KEYS}
    ch_names = None

    for p in part:
        for key in CONDITION_KEYS:
            tfr_roi[key][p] = []

        for cond in COND_SOURCES:
            evoked = mne.time_frequency.read_tfrs(
                opj(derivpath, p, "eeg", f"{p}_task-eegsvr_power+{cond}_avg-tfr.h5")
            )

            evoked.info.set_montage("easycap-M1")
            if ch_names is None:
                ch_names = evoked.info["ch_names"]

            if participants_frame.loc[p, "handedness"] == "left":
                print("Flipping channels for left-handed participant:", p)
                rename_left_handed_channels(evoked)

            evoked.reorder_channels(ch_names)

            evoked = prepare_tfr(evoked)
            evoked_roi = evoked.copy().pick(ROI_CHANNELS)

            if "Hi" in cond:
                tfr_roi["High"][p].append(evoked_roi.copy())
            if "Lo" in cond:
                tfr_roi["Low"][p].append(evoked_roi.copy())
            if "20" in cond:
                tfr_roi["20"][p].append(evoked_roi.copy())
            elif "40" in cond:
                tfr_roi["40"][p].append(evoked_roi.copy())
            elif "10" in cond:
                tfr_roi["10"][p].append(evoked_roi.copy())
            elif "CN" in cond:
                tfr_roi["CN"][p].append(evoked_roi.copy())

        for key in CONDITION_KEYS:
            tfr_roi[key][p] = mne.grand_average(tfr_roi[key][p])

    return tfr_roi, ch_names


def run_pipeline():
    tfr_roi, _ = load_participant_tfrs()

    # High vs Low
    tfr_roi_avg_high = mne.grand_average([f for f in tfr_roi["High"].values()])
    tfr_roi_avg_low = mne.grand_average([f for f in tfr_roi["Low"].values()])
    tfr_roi_diff = mne.combine_evoked(
        [tfr_roi_avg_high, tfr_roi_avg_low], weights=[1, -1]
    )

    for avg_tfr, cond in zip(
        [tfr_roi_avg_high, tfr_roi_avg_low, tfr_roi_diff], ["High", "Low", "HighvsLow"]
    ):
        for c in SPECTRO_ROI_GROUPS:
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
                hide_yticks = True
                title = "Low pain"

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
    # Cluster permutation for High vs Low ROI time-frequency data
    results_dict = rm_ttest_tfr(
        tfr_roi["High"],
        tfr_roi["Low"],
        clusters=True,
        decimate=None,
        that_correction=True,
        n_permutations=n_perms,
        n_jobs=n_jobs,
    )
    results_dict["cluster_frame"].sort_values("p-values", inplace=True)
    results_dict["cluster_frame"].to_csv(
        opj(stats_out_fold, "tfr_stats_high_vs_low_clusters.csv")
    )
    t_vals = results_dict["t_stat_evoked"]
    p_vals = results_dict["p_val_evoked"]
    t_vals.save(opj(stats_out_fold, "tfr_high_vs_low_tvals-ave.h5"), overwrite=True)
    p_vals.save(opj(stats_out_fold, "tfr_high_vs_low_pvals-ave.h5"), overwrite=True)
    np.save(opj(stats_out_fold, "high_vs_low_clusters.npy"), results_dict)
    plot_clusters(
        results_dict,
        tvals=t_vals,
        test_name="High vs Low pain ",
        figures_path=stats_out_fold,
        alpha=0.2,
        x_ticks=np.arange(0, 6, 1),
        y_ticks=np.arange(10, 90, 10),
    )
    for c in CHANNELS_CLUSTER_PLOT:
        plot_tfr_nice_spectro(
            t_vals,
            c,
            title=c,
            show=False,
            save_path=fig_out_fold,
            nameout=f"tfr_spectro_{c}_tvals_high_vs_low",
            extension="svg",
            cbar_label="t-values",
            vlim=[-5, 5],
            cmap=colormap,
            mask=p_vals.copy().pick(c).data.squeeze() < 0.05,
            mask_style="mask",
        )

    # RVS conditions
    tfr_10_roi = mne.grand_average([f for f in tfr_roi["10"].values()])
    tfr_20_roi = mne.grand_average([f for f in tfr_roi["20"].values()])
    tfr_40_roi = mne.grand_average([f for f in tfr_roi["40"].values()])
    tfr_cn_roi = mne.grand_average([f for f in tfr_roi["CN"].values()])

    for avg_tfr, cond in zip(
        [tfr_10_roi, tfr_20_roi, tfr_40_roi, tfr_cn_roi], ["10", "20", "40", "CN"]
    ):
        for c in SPECTRO_ROI_GROUPS:
            if cond == "CN":
                show_colorbar = False
                hide_ylabel = False
                hide_yticks = False
                title = "Control"
            elif cond == "10":
                show_colorbar = False
                hide_ylabel = True
                hide_yticks = True
                title = "10 Hz RVS"
            elif cond == "20":
                show_colorbar = False
                hide_ylabel = True
                hide_yticks = True
                title = "18 Hz RVS"
            else:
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
            if cond == "CN":
                ylabel = key.capitalize()
            else:
                ylabel = ""

            times = [0, 5]
            if cond == "40" and key == "theta":
                title = "42 Hz"
            elif cond == "20" and key == "theta":
                title = "18 Hz"
            elif cond == "10" and key == "theta":
                title = "10 Hz"
            elif cond == "CN" and key == "theta":
                title = "Control"
            else:
                title = ""

    for tests in [["10", "CN"], ["20", "CN"], ["40", "CN"]]:
        results_dict = rm_ttest_tfr(
            tfr_roi[tests[0]],
            tfr_roi[tests[1]],
            clusters=True,
            decimate=None,
            that_correction=True,
            n_permutations=n_perms,
            n_jobs=n_jobs,
            adjacency_name="easycapM1",
        )
        results_dict["cluster_frame"].sort_values("p-values", inplace=True)
        results_dict["cluster_frame"].to_csv(
            opj(stats_out_fold, f"tfr_stats_{tests[0]}_vs_{tests[1]}_clusters.csv")
        )
        t_vals = results_dict["t_stat_evoked"]
        p_vals = results_dict["p_val_evoked"]
        np.save(
            opj(stats_out_fold, f"tfr_stats_{tests[0]}_vs_{tests[1]}_clusters.npy"),
            results_dict,
        )
        t_vals.save(
            opj(stats_out_fold, f"tfr_stats_{tests[0]}_vs_{tests[1]}_tvals-ave.h5"),
            overwrite=True,
        )
        p_vals.save(
            opj(stats_out_fold, f"tfr_stats_{tests[0]}_vs_{tests[1]}_pvals-ave.h5"),
            overwrite=True,
        )
        cond_name = COND_SHORT[tests[0]]
        plot_clusters(
            results_dict,
            tvals=t_vals,
            test_name=f"{cond_name} vs Ctl. ",
            figures_path=stats_out_fold,
            alpha=0.2,
            x_ticks=np.arange(0, 6, 1),
            y_ticks=np.arange(10, 90, 10),
        )
    for c in CHANNELS_CLUSTER_PLOT:
            plot_tfr_nice_spectro(
                t_vals,
                c,
                title=c,
                show=False,
                save_path=fig_out_fold,
                nameout=f"tfr_spectro_{c}_tvals_{tests[0]}_vs_{tests[1]}",
                extension="svg",
                cbar_label="t-values",
                vlim=[-0.1, 0.1],
                cmap=colormap,
                mask=p_vals.copy().pick(c).data.squeeze() < 0.05,
                mask_style="mask",
            )


if __name__ == "__main__":
    run_pipeline()
