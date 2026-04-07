"""author: mpcoll."""

import mne
import pandas as pd
import numpy as np
import os
from os.path import join as opj
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import matplotlib.font_manager as fm
import matplotlib as mpl


# Use arial narrow font
font_path = "arialnarrow.ttf"
fm.fontManager.addfont(font_path)
font_prop = fm.FontProperties(fname=font_path)
mpl.rcParams["font.family"] = font_prop.get_name()
mpl.rcParams["font.sans-serif"] = [font_prop.get_name()]

###############################
# Parameters
###############################
bidsroot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Get participants
part = sorted([s for s in os.listdir(bidsroot) if "sub-" in s])


# Output folder
derivpath = opj(bidsroot, "derivatives")


# Create a data frame to collect stats
# Helper function to calculate SNR spectrum
def snr_spectrum(psd, noise_n_neighbor_freqs=1, noise_skip_neighbor_freqs=1):
    """Compute SNR spectrum from PSD spectrum using convolution.

    Parameters
    ----------
    psd : ndarray, shape ([n_trials, n_channels,] n_frequency_bins)
        Data object containing PSD values. Works with arrays as produced by
        MNE's PSD functions or channel/trial subsets.
    noise_n_neighbor_freqs : int
        Number of neighboring frequencies used to compute noise level.
        increment by one to add one frequency bin ON BOTH SIDES
    noise_skip_neighbor_freqs : int
        set this >=1 if you want to exclude the immediately neighboring
        frequency bins in noise level calculation

    Returns
    -------
    snr : ndarray, shape ([n_trials, n_channels,] n_frequency_bins)
        Array containing SNR for all epochs, channels, frequency bins.
        NaN for frequencies on the edges, that do not have enough neighbors on
        one side to calculate SNR.
    """
    # Construct a kernel that calculates the mean of the neighboring
    # frequencies
    averaging_kernel = np.concatenate(
        (
            np.ones(noise_n_neighbor_freqs),
            np.zeros(2 * noise_skip_neighbor_freqs + 1),
            np.ones(noise_n_neighbor_freqs),
        )
    )
    averaging_kernel /= averaging_kernel.sum()

    # Calculate the mean of the neighboring frequencies by convolving with the
    # averaging kernel.
    mean_noise = np.apply_along_axis(
        lambda psd_: np.convolve(psd_, averaging_kernel, mode="valid"), axis=-1, arr=psd
    )

    # The mean is not defined on the edges so we will pad it with nas. The
    # padding needs to be done for the last dimension only so we set it to
    # (0, 0) for the other ones.
    edge_width = noise_n_neighbor_freqs + noise_skip_neighbor_freqs
    pad_width = [(0, 0)] * (mean_noise.ndim - 1) + [(edge_width, edge_width)]
    mean_noise = np.pad(mean_noise, pad_width=pad_width, constant_values=np.nan)

    return psd / mean_noise


# Loop participants
all_snrs_parts = []
all_psd_parts = []  # Store all psd objects for later use
for p in part:

    # get the header to extract events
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

    # Loop frequencies
    all_snrs = []
    all_psd = [] 
    for condition in ["10", "20", "40", "CN"]:
        gfp_freq_list = []  # Init empty list

        # epoch
        epochs = epo[condition] # Select both Hi and Lo pain

        # Pad epochs to 10 s to get 0.1 Hz resolution
        pad_s = (
            1 / 0.1
        )  # Duration necessary to get the desired frequency resolution

        # Get current duration
        epo_dur = epochs.get_data().shape[2] / epochs.info["sfreq"]
        # Get padding samples
        n_pad = int(int((pad_s - epo_dur) * epochs.info["sfreq"]) / 2)
        # Pad epochs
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


        # Get spectrum
        psd = epochs_padded.compute_psd(fmin=1, fmax=60)

        # Calculate SNR
        snr = snr_spectrum(psd, noise_n_neighbor_freqs=10, noise_skip_neighbor_freqs=1)

        # average across epochs
        snr = np.mean(snr, axis=0)
        # Average across channels
        snr_avg = np.mean(snr, axis=0)
        peaks, height = find_peaks(snr_avg, height=1.2)
        fig = plt.figure()
        plt.plot(psd.freqs, snr_avg)
        plt.scatter(psd.freqs[peaks], snr_avg[peaks], color="r")
        for x in peaks:
            plt.text(
                psd.freqs[x], snr_avg[x], s=str(np.round(psd.freqs[x], 2)), fontsize=8
            )
        plt.title(p + ' ' + condition)

        # Plot average PSD
        # plt.figure()
        # avg_psd = np.mean(psd.get_data(), axis=(0, 1))
        # peaks, height = find_peaks(snr_avg, height=1.2)
        # plt.scatter(psd.freqs[peaks], avg_psd[peaks], color="r")
        # for x in peaks:
        #     plt.text(
        #         psd.freqs[x], avg_psd[x], s=str(np.round(psd.freqs[x], 2)), fontsize=8
        #     )

        # plt.plot(psd.freqs, avg_psd, label="Average PSD")
        psd_data = np.mean(psd.get_data(), axis=(0))
        all_snrs.append(snr)
        all_psd.append(psd_data)

    all_snrs_parts.append(all_snrs)
    all_psd_parts.append(all_psd)

plt.close("all")


# Average SNR all channels
fig, ax = plt.subplots(2, 2, figsize=(5, 4), sharex=True, sharey=True)
ax = ax.flatten()
for idx, i in enumerate(range(len(["10 hz", "20hz", "40hz", "CNhz"]))):
    plot_snr = []
    for p in range(len(all_snrs_parts)):
        plot_snr.append(all_snrs_parts[p][i])

    ax[idx].plot(psd.freqs, np.nanmean(np.nanmean(plot_snr, axis=0), axis=0))
    ax[idx].set_title(["10 Hz", "18 Hz", "42 Hz", "Control"][i], fontsize=12)
    ax[idx].set_ylim((0.5, 2.5))
    if idx in [2, 3]:
        ax[idx].set_xlabel("Frequency (Hz)", fontsize=12)
    if idx in [0, 2]:
        ax[idx].set_ylabel("Signal to\nnoise ratio (SNR)", fontsize=12)
        ax[idx].set_xticks([0, 10, 20, 30, 40, 50, 60])

plt.tight_layout()
plt.savefig(opj(derivpath, "figures", "group_snr_average.svg"), dpi=800)


# Individual plots for montage
for idx, i in enumerate(range(len(["10hz", "20hz", "40hz", "CNhz"]))):
    fig, ax = plt.subplots(1, 1, figsize=(2, 2))
    plot_snr = []
    # Extract condition
    for p in range(len(all_snrs_parts)):
        plot_snr.append(all_snrs_parts[p][i])

    ax.plot(psd.freqs, np.nanmean(np.nanmean(plot_snr, axis=0), axis=0))
    ax.set_title(["10 Hz", "18 Hz", "42 Hz", "Control"][i], fontsize=12)
    ax.set_ylim((0.5, 2.5))
    ax.set_xlabel("Frequency (Hz)", fontsize=12)
    ax.set_ylabel("Signal to noise ratio (SNR)", fontsize=12)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=8)
    if idx != 0:
        # Remove y axis
        ax.set_yticks([])
        ax.set_ylabel("")
        ax.get_yaxis().set_visible(False)
        ax.spines["left"].set_visible(False)

    fig.savefig(
        opj(
            derivpath,
            "figures",
            "group_snr_" + ["10 Hz", "20 Hz", "40 Hz", "Control"][i] + ".svg",
        ),
        bbox_inches="tight",
        dpi=800,
        transparent=True,
    )

    intervals = [10, 18, 42]
    avg_snr = np.nanmean(plot_snr, axis=0)
    for idx2, i2 in enumerate(range(len(intervals))):
        avg_snr_topo = avg_snr[:, np.argmin(np.abs(psd.freqs - intervals[idx2]))]
        fig, ax = plt.subplots(figsize=(0.5, 0.5))
        im, cm = mne.viz.plot_topomap(
            avg_snr_topo,
            epochs.info,
            vlim=[0.5, 3],
            cmap="RdBu_r",
            contours=False,
            axes=ax,
        )

        if idx2 == idx:
            ax.set_title(str(intervals[idx2]) + " Hz", fontsize=8, y=0.8, weight="bold")
        else:
            ax.set_title(
                str(intervals[idx2]) + " Hz", fontsize=8, y=0.8, weight="normal"
            )

        fig.savefig(
            opj(
                derivpath,
                "figures",
                "group_snr_topo"
                + ["10 Hz", "20 Hz", "42 Hz", "Control"][idx]
                + "_"
                + str(intervals[idx2])
                + ".svg",
            ),
            transparent=True,
            dpi=800,
        )
        _, cax = plt.subplots(figsize=(0.1, 0.7))
        clb = fig.colorbar(im, cax=cax)
        clb.ax.set_title("SNR", fontsize=10)  # title on top of colorbar
        plt.tight_layout()
        plt.savefig(
            opj(derivpath, "figures", "cbar_topo_snr_rsb.svg"),
            dpi=800,
            bbox_inches="tight",
            transparent=True,
        )
        plt.close("all")


# Same but for psd
for idx, i in enumerate(range(len(["10hz", "20hz", "40hz", "CNhz"]))):
    fig, ax = plt.subplots(1, 1, figsize=(2, 2))
    plot_psd = []
    # Extract condition
    for p in range(len(all_psd_parts)):
        plot_psd.append(all_psd_parts[p][i])

    ax.plot(psd.freqs, np.nanmean(np.nanmean(plot_psd, axis=0), axis=0))
    ax.set_title(["10 Hz", "18 Hz", "42 Hz", "Control"][i], fontsize=12)
    ax.set_xlabel("Frequency (Hz)", fontsize=10)
    ax.set_ylabel("Power", fontsize=10)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=8)
    if idx != 0:
        # Remove y axis
        ax.set_yticks([])
        ax.set_ylabel("")
        ax.get_yaxis().set_visible(False)
        ax.spines["left"].set_visible(False)

    fig.savefig(
        opj(
            derivpath,
            "figures",
            "group_psd_" + ["10 Hz", "20 Hz", "40 Hz", "Control"][i] + ".svg",
        ),
        bbox_inches="tight",
        dpi=800,
        transparent=True,
    )
    plt.close("all")


    intervals = [10, 18, 42]
    avg_psd = np.nanmean(plot_psd, axis=0)
    for idx2, i2 in enumerate(range(len(intervals))):
        avg_psd_topo = avg_psd[:, np.argmin(np.abs(psd.freqs - intervals[idx2]))]
        fig, ax = plt.subplots(figsize=(0.5, 0.5))
        im, cm = mne.viz.plot_topomap(
            avg_psd_topo,
            epochs.info,
            cmap="RdBu_r",
            contours=False,
            axes=ax,
        )

        if idx2 == idx:
            ax.set_title(str(intervals[idx2]) + " Hz", fontsize=5, y=0.8, weight="bold")
        else:
            ax.set_title(
                str(intervals[idx2]) + " Hz", fontsize=5, y=0.8, weight="normal"
            )

        fig.savefig(
            opj(
                derivpath,
                "figures",
                "group_psd_topo"
                + ["10 Hz", "20 Hz", "42 Hz", "Control"][idx]
                + "_"
                + str(intervals[idx2])
                + ".svg",
            ),
            transparent=True,
            dpi=800,
        )
        _, cax = plt.subplots(figsize=(0.1, 0.7))
        clb = fig.colorbar(im, cax=cax)
        clb.ax.set_title("Power", fontsize=10)  # title on top of colorbar
        plt.tight_layout()
        plt.savefig(
            opj(derivpath, "figures", "cbar_topo_rsb.svg"),
            dpi=800,
            bbox_inches="tight",
            transparent=True,
        )

plt.close("all")
