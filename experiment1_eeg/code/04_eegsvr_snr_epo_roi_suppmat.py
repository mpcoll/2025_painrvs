"""author: mpcoll."""

import os
from os.path import join as opj

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import find_peaks


# Use arial narrow font
font_path = "arialnarrow.ttf"
font_prop = fm.FontProperties(fname=font_path)
matplotlib.rc("font", family=font_prop.get_name())
plt.rcParams["font.family"] = "Arial Narrow"

###############################
# Parameters
###############################
bidsroot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Get participants
part = sorted([s for s in os.listdir(bidsroot) if "sub-" in s])


# Output folder
derivpath = opj(bidsroot, "derivatives")
supp_derivpath = opj(bidsroot, "derivatives_suppmat")
figures_out = opj(supp_derivpath, "figures_suppmat")
if not os.path.exists(figures_out):
    os.makedirs(figures_out)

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

CONDITIONS = ["10", "20", "40", "CN"]
CONDITION_LABELS = ["10 Hz", "18 Hz", "42 Hz", "Control"]


def snr_spectrum(psd, noise_n_neighbor_freqs=1, noise_skip_neighbor_freqs=1):
    """Compute SNR spectrum from PSD spectrum using convolution."""
    averaging_kernel = np.concatenate(
        (
            np.ones(noise_n_neighbor_freqs),
            np.zeros(2 * noise_skip_neighbor_freqs + 1),
            np.ones(noise_n_neighbor_freqs),
        )
    )
    averaging_kernel /= averaging_kernel.sum()

    mean_noise = np.apply_along_axis(
        lambda psd_: np.convolve(psd_, averaging_kernel, mode="valid"),
        axis=-1,
        arr=psd,
    )

    edge_width = noise_n_neighbor_freqs + noise_skip_neighbor_freqs
    pad_width = [(0, 0)] * (mean_noise.ndim - 1) + [(edge_width, edge_width)]
    mean_noise = np.pad(mean_noise, pad_width=pad_width, constant_values=np.nan)
    return psd / mean_noise


def compute_snr_block(epochs):
    epochs = epochs.copy().pick(ROI_CHANNELS)

    pad_s = 1 / 0.1
    epo_dur = epochs.get_data().shape[2] / epochs.info["sfreq"]
    n_pad = int(int((pad_s - epo_dur) * epochs.info["sfreq"]) / 2)
    epochs_padded = mne.EpochsArray(
        np.pad(
            epochs.get_data(),
            pad_width=((0, 0), (0, 0), (n_pad, n_pad)),
            mode="constant",
            constant_values=0,
        ),
        info=epochs.info,
        tmin=-pad_s / 2,
        verbose=False,
    )

    psd = epochs_padded.compute_psd(fmin=1, fmax=60)
    snr = snr_spectrum(psd, noise_n_neighbor_freqs=10, noise_skip_neighbor_freqs=1)
    snr = np.mean(snr, axis=0)
    psd_data = np.mean(psd.get_data(), axis=0)
    return psd, snr, psd_data, epochs.info


all_snrs_parts = []
all_psd_parts = []
for p in part:
    epo = mne.read_epochs(
        opj(
            derivpath,
            p,
            "eeg",
            p + "_task-eegsvr_proc-clean_epo.fif",
        ),
        preload=True,
    )

    epo.interpolate_bads(reset_bads=True)

    all_snrs = []
    all_psd = []
    for condition in CONDITIONS:
        epochs = epo[condition]
        psd, snr, psd_data, roi_info = compute_snr_block(epochs)

        snr_avg = np.mean(snr, axis=0)
        peaks, _ = find_peaks(snr_avg, height=1.2)
        fig = plt.figure()
        plt.plot(psd.freqs, snr_avg)
        plt.scatter(psd.freqs[peaks], snr_avg[peaks], color="r")
        for x in peaks:
            plt.text(
                psd.freqs[x], snr_avg[x], s=str(np.round(psd.freqs[x], 2)), fontsize=8
            )
        plt.title(p + " " + condition)
        plt.close(fig)

        plt.figure()
        avg_psd = np.mean(psd.get_data(), axis=(0, 1))
        peaks, _ = find_peaks(snr_avg, height=1.2)
        plt.scatter(psd.freqs[peaks], avg_psd[peaks], color="r")
        for x in peaks:
            plt.text(
                psd.freqs[x], avg_psd[x], s=str(np.round(psd.freqs[x], 2)), fontsize=8
            )
        plt.plot(psd.freqs, avg_psd, label="Average PSD")
        plt.close()

        all_snrs.append(snr)
        all_psd.append(psd_data)

    all_snrs_parts.append(all_snrs)
    all_psd_parts.append(all_psd)


# Average SNR across participants
fig, ax = plt.subplots(2, 2, figsize=(5, 4), sharex=True, sharey=True)
ax = ax.flatten()
for idx, condition_index in enumerate(range(len(CONDITIONS))):
    plot_snr = []
    for participant_index in range(len(all_snrs_parts)):
        plot_snr.append(all_snrs_parts[participant_index][condition_index])

    ax[idx].plot(psd.freqs, np.nanmean(np.nanmean(plot_snr, axis=0), axis=0))
    ax[idx].set_title(CONDITION_LABELS[condition_index])
    ax[idx].set_ylim((0.5, 2.5))
    if idx in [2, 3]:
        ax[idx].set_xlabel("Frequency (Hz)", fontsize=12)
    if idx in [0, 2]:
        ax[idx].set_ylabel("Signal to\nnoise ratio (SNR)", fontsize=12)
        ax[idx].set_xticks([0, 10, 20, 30, 40, 50, 60])

plt.tight_layout()
plt.savefig(opj(figures_out, "group_snr_average.svg"), dpi=800)
plt.close(fig)


# Individual plots for montage
for idx, condition_index in enumerate(range(len(CONDITIONS))):
    fig, ax = plt.subplots(1, 1, figsize=(2, 2))
    plot_snr = []
    for participant_index in range(len(all_snrs_parts)):
        plot_snr.append(all_snrs_parts[participant_index][condition_index])

    ax.plot(psd.freqs, np.nanmean(np.nanmean(plot_snr, axis=0), axis=0))
    ax.set_title(CONDITION_LABELS[condition_index], fontsize=12)
    ax.set_ylim((0.5, 2.5))
    ax.set_xlabel("Frequency (Hz)", fontsize=10)
    ax.set_ylabel("Signal to noise ratio (SNR)", fontsize=10)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=8)
    if idx != 0:
        ax.set_yticks([])
        ax.set_ylabel("")
        ax.get_yaxis().set_visible(False)
        ax.spines["left"].set_visible(False)

    fig.savefig(
        opj(figures_out, f"group_snr_{CONDITION_LABELS[condition_index]}.svg"),
        bbox_inches="tight",
        dpi=800,
        transparent=True,
    )

    intervals = [10, 18, 42]
    avg_snr = np.nanmean(plot_snr, axis=0)
    for idx2, interval in enumerate(intervals):
        avg_snr_topo = avg_snr[:, np.argmin(np.abs(psd.freqs - interval))]
        topo_fig, topo_ax = plt.subplots(figsize=(0.5, 0.5))
        im, _ = mne.viz.plot_topomap(
            avg_snr_topo,
            roi_info,
            vlim=[0.5, 3],
            cmap="RdBu_r",
            contours=False,
            axes=topo_ax,
        )

        if idx2 == idx:
            topo_ax.set_title(
                f"{interval} Hz", fontsize=5, y=0.8, weight="bold"
            )
        else:
            topo_ax.set_title(
                f"{interval} Hz", fontsize=5, y=0.8, weight="normal"
            )

        topo_fig.savefig(
            opj(
                figures_out,
                f"group_snr_topo{CONDITION_LABELS[condition_index]}_{interval}.svg",
            ),
            transparent=True,
            dpi=800,
        )
        _, cax = plt.subplots(figsize=(0.1, 0.7))
        clb = topo_fig.colorbar(im, cax=cax)
        clb.ax.set_title("SNR", fontsize=10)
        plt.tight_layout()
        plt.savefig(
            opj(figures_out, "cbar_topo_snr_rsb.svg"),
            dpi=800,
            bbox_inches="tight",
            transparent=True,
        )
        plt.close(topo_fig)


# Same but for psd
for idx, condition_index in enumerate(range(len(CONDITIONS))):
    fig, ax = plt.subplots(1, 1, figsize=(2, 2))
    plot_psd = []
    for participant_index in range(len(all_psd_parts)):
        plot_psd.append(all_psd_parts[participant_index][condition_index])

    ax.plot(psd.freqs, np.nanmean(np.nanmean(plot_psd, axis=0), axis=0))
    ax.set_title(CONDITION_LABELS[condition_index], fontsize=12)
    ax.set_xlabel("Frequency (Hz)", fontsize=10)
    ax.set_ylabel("Power", fontsize=10)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=8)
    if idx != 0:
        ax.set_yticks([])
        ax.set_ylabel("")
        ax.get_yaxis().set_visible(False)
        ax.spines["left"].set_visible(False)

    fig.savefig(
        opj(figures_out, f"group_psd_{CONDITION_LABELS[condition_index]}.svg"),
        bbox_inches="tight",
        dpi=800,
        transparent=True,
    )
    plt.close(fig)

    intervals = [10, 18, 42]
    avg_psd = np.nanmean(plot_psd, axis=0)
    for idx2, interval in enumerate(intervals):
        avg_psd_topo = avg_psd[:, np.argmin(np.abs(psd.freqs - interval))]
        topo_fig, topo_ax = plt.subplots(figsize=(0.5, 0.5))
        im, _ = mne.viz.plot_topomap(
            avg_psd_topo,
            roi_info,
            cmap="RdBu_r",
            contours=False,
            axes=topo_ax,
        )

        if idx2 == idx:
            topo_ax.set_title(
                f"{interval} Hz", fontsize=5, y=0.8, weight="bold"
            )
        else:
            topo_ax.set_title(
                f"{interval} Hz", fontsize=5, y=0.8, weight="normal"
            )

        topo_fig.savefig(
            opj(
                figures_out,
                f"group_psd_topo{CONDITION_LABELS[condition_index]}_{interval}.svg",
            ),
            transparent=True,
            dpi=800,
        )
        _, cax = plt.subplots(figsize=(0.1, 0.7))
        clb = topo_fig.colorbar(im, cax=cax)
        clb.ax.set_title("Power", fontsize=10)
        plt.tight_layout()
        plt.savefig(
            opj(figures_out, "cbar_topo_rsb.svg"),
            dpi=800,
            bbox_inches="tight",
            transparent=True,
        )
        plt.close(topo_fig)
