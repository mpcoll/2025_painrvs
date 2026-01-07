"""author: mpcoll."""

import pandas as pd
import numpy as np
import os
from os.path import join as opj
import matplotlib.pyplot as plt
import seaborn as sns
import pingouin as pg
from mne.report import Report
import matplotlib as mpl
import matplotlib.font_manager as fm

###############################
# Parameters
###############################

# Get the bids root relative to code folder
bidsroot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Load arial narrow font for nice plots
# Use arial narrow font
font_path = "arialnarrow.ttf"
fm.fontManager.addfont(font_path)
font_prop = fm.FontProperties(fname=font_path)
mpl.rcParams["font.family"] = font_prop.get_name()
mpl.rcParams["font.sans-serif"] = [font_prop.get_name()]



# Get participants
part = sorted([s for s in os.listdir(bidsroot) if "sub-" in s])


# Output folder
derivpath = opj(bidsroot, "derivatives")
if not os.path.exists(opj(derivpath, "stats")):
    os.makedirs(opj(derivpath, "stats"))
    os.makedirs(opj(derivpath, "figures"))


# Color palette to use
palette = "viridis"

# Loop participants
all_behav = []
for p in part:

    # Make dir
    if not os.path.exists(opj(derivpath, p, "eeg")):
        os.makedirs(opj(derivpath, p, "eeg"))

    # Load all events from bids folder
    report = Report(verbose=False, subject=p, title="Behavioural report")

    # Load metadata
    metadata = pd.read_csv(
        opj(bidsroot, p, "eeg", p + "_task-eegsvr_events.tsv"), sep="\t"
    )

    # Keep only pain events
    keep = [
        True if "Hi" in row["trial_type"] or "Lo" in row["trial_type"] else False
        for idx, row in metadata.iterrows()
    ]
    metadata = metadata[keep]

    # Remove invalid responses (missed)
    metadata = metadata[~(metadata["subResponse"] > 10)]

    # Plot for this participant
    fig = plt.figure()
    sns.barplot(
        x=metadata["Hz_condition"],
        y=metadata["subResponse"],
        hue=metadata["temp_condition"],
        order=["controle", "10hz", "20hz", "40hz"],
        hue_order=["low_pain", "high_pain"],
        palette=palette,
    )
    sns.stripplot(
        x=metadata["Hz_condition"],
        y=metadata["subResponse"],
        hue=metadata["temp_condition"],
        legend=False,
        dodge=True,
        linewidth=1,
        edgecolor="black",
        jitter=False,
        alpha=0.8,
        order=["controle", "10hz", "20hz", "40hz"],
        hue_order=["low_pain", "high_pain"],
        palette=palette,
    )
    report.add_figure(fig, title="Pain ratings per condition 1")

    fig = plt.figure()
    sns.barplot(
        x=metadata["Hz_condition"],
        y=metadata["subResponse"],
        palette=palette,
        hue=metadata["Hz_condition"],
        order=["controle", "10hz", "20hz", "40hz"],
    )
    sns.stripplot(
        x=metadata["Hz_condition"],
        y=metadata["subResponse"],
        color="gray",
        linewidth=1,
        edgecolor="black",
        alpha=0.8,
        palette=palette,
        hue=metadata["Hz_condition"],
        order=["controle", "10hz", "20hz", "40hz"],
    )
    report.add_figure(fig, title="Pain ratings per condition 2")
    plt.close("all")
    # Append to all_behav
    all_behav.append(metadata)

    # Save report
    report.save(
        opj(derivpath, p, "eeg", p + "_behav_report.html"),
        overwrite=True,
        open_browser=False,
    )

# Concatenate all participants
all_behav = pd.concat(all_behav)


# Make a wide dataframe for plotting
all_behav_plt1 = (
    all_behav.groupby(["Hz_condition", "temp_condition", "participant"])
    .mean(numeric_only=True)
    .reset_index()
)


###############################
# Beavhioura plots
###############################


# Barplot 0
fig = plt.figure()
g = sns.barplot(
    x=all_behav_plt1["Hz_condition"],
    y=all_behav_plt1["subResponse"],
    hue=all_behav_plt1["temp_condition"],
    order=["controle", "10hz", "20hz", "40hz"],
    hue_order=["low_pain", "high_pain"],
    palette=palette,
)
sns.stripplot(
    x=all_behav_plt1["Hz_condition"],
    y=all_behav_plt1["subResponse"],
    hue=all_behav_plt1["temp_condition"],
    legend=False,
    dodge=True,
    linewidth=1,
    edgecolor="black",
    alpha=0.8,
    order=["controle", "10hz", "20hz", "40hz"],
    hue_order=["low_pain", "high_pain"],
    palette=palette,
)
plt.xlabel("Pain intensity", fontsize=12)
plt.ylabel("Pain rating", fontsize=12)
plt.tick_params(labelsize=10)
plt.xticks([0, 1, 2, 3], ["Control", "10 Hz", "18 Hz", "42 Hz"])
legend_handles, _ = g.get_legend_handles_labels()
plt.legend(title="", handles=legend_handles, labels=["Low", "High"], fontsize=10)

plt.savefig(
    opj(derivpath, "figures", "behav_pain_intensity_v1.svg"),
    dpi=800,
    bbox_inches="tight",
)

all_behav_plt1["Hz_condition"] = np.where(
    all_behav_plt1["Hz_condition"] == "40hz", "42hz", all_behav_plt1["Hz_condition"]
)
all_behav_plt1["Hz_condition"] = np.where(
    all_behav_plt1["Hz_condition"] == "20hz", "18hz", all_behav_plt1["Hz_condition"]
)

palette = sns.color_palette("viridis", 4)

# Barplot 1
fig = plt.figure(figsize=(4, 2))
sns.barplot(
    x=all_behav_plt1["temp_condition"],
    y=all_behav_plt1["subResponse"],
    hue=all_behav_plt1["Hz_condition"],
    hue_order=["controle", "10hz", "18hz", "42hz"],
    order=["low_pain", "high_pain"],
    palette=palette,
)
sns.stripplot(
    x=all_behav_plt1["temp_condition"],
    y=all_behav_plt1["subResponse"],
    hue=all_behav_plt1["Hz_condition"],
    dodge=True,
    linewidth=1,
    edgecolor="black",
    alpha=0.4,
    s=3,
    hue_order=["controle", "10hz", "18hz", "42hz"],
    order=["low_pain", "high_pain"],
    palette=palette,
    legend=False,
)
# Remove legend title and change labels
l, _ = plt.gca().get_legend_handles_labels()
plt.legend(
    title="",
    handles=l,
    ncol=2,
    labels=["Control", "10 Hz", "18 Hz", "42 Hz"],
    fontsize=9,
    frameon=False,
)
plt.xlabel("Pain intensity", fontsize=11)
plt.ylabel("Pain rating", fontsize=11)
plt.tick_params(labelsize=9)
plt.xticks([0, 1], ["Low", "High"])
plt.savefig(
    opj(derivpath, "figures", "behav_pain_intensity_v2.svg"),
    dpi=800,
    bbox_inches="tight",
    transparent=True,
)

report.add_figure(fig, title="Pain ratings per condition 3")

all_behav_plt2 = (
    all_behav.groupby(["Hz_condition", "participant"])
    .mean(numeric_only=True)
    .reset_index()
)


# Barplot 2
fig = plt.figure(figsize=(4, 3))
palette = "viridis"
sns.barplot(
    x=all_behav_plt2["Hz_condition"],
    y=all_behav_plt2["subResponse"],
    palette=palette,
    hue=all_behav_plt2["Hz_condition"],
    order=["controle", "10hz", "20hz", "40hz"],
)
sns.stripplot(
    x=all_behav_plt2["Hz_condition"],
    y=all_behav_plt2["subResponse"],
    color="gray",
    linewidth=1,
    edgecolor="black",
    alpha=0.8,
    hue=all_behav_plt2["Hz_condition"],
    order=["controle", "10hz", "20hz", "40hz"],
)
plt.xlabel("Stimulation condition", fontsize=12)
plt.ylabel("Pain rating", fontsize=12)
plt.tick_params(labelsize=10)
plt.savefig(
    opj(derivpath, "figures", "behav_pain_intensity_v3.svg"),
    dpi=800,
    bbox_inches="tight",
)
report.add_figure(fig, title="Pain ratings per condition 3")


# Barplot 3
fig = plt.figure(figsize=(4, 3))
palette = "viridis"
sns.barplot(
    x=all_behav_plt2["Hz_condition"],
    y=all_behav_plt2["subResponse"],
    palette=palette,
    hue=all_behav_plt2["Hz_condition"],
    order=["controle", "10hz", "20hz", "40hz"],
)

plt.xlabel("Stimulation condition", fontsize=12)
plt.ylabel("Pain rating", fontsize=12)
plt.tick_params(labelsize=10)
plt.ylim(4, 6)
plt.savefig(
    opj(derivpath, "figures", "behav_pain_intensity_v4.svg"),
    dpi=800,
    bbox_inches="tight",
)
report.add_figure(fig, title="Pain ratings per condition 4")


# Raincloud plot
palette = sns.color_palette("tab10", 100)
fig, ax = plt.subplots(figsize=(4, 3))
for idx, s in enumerate(all_behav_plt2["participant"].unique()):
    sub_dat = all_behav_plt2[all_behav_plt2["participant"] == s]
    sns.lineplot(
        x="Hz_condition",
        y="subResponse",
        data=sub_dat,
        alpha=0.8,
        color=palette[idx],
        linewidth=1,
        sort=True,
        errorbar=None,
    )
    sns.stripplot(
        x="Hz_condition",
        y="subResponse",
        data=sub_dat,
        jitter=0,
        ax=ax,
        size=4,
        color=palette[idx],
        linewidth=0.5,
        alpha=0.8,
        zorder=20,
    )

sns.boxplot(
    x="Hz_condition",
    y="subResponse",
    data=all_behav_plt2,
    whis=np.inf,
    linewidth=1,
    ax=ax,
    palette="Set2",
    hue="Hz_condition",
    width=0.1,
    boxprops={"zorder": 10, "alpha": 0.9},
    whiskerprops={"zorder": 10, "alpha": 1},
    medianprops={"zorder": 11, "alpha": 0.9},
)
ax.set_xlabel("Stimulation condition", fontsize=12)
ax.set_ylabel("Pain rating", fontsize=12)
ax.tick_params(labelsize=10)
plt.savefig(
    opj(derivpath, "figures", "behav_pain_intensity_v5.svg"),
    dpi=800,
    bbox_inches="tight",
)
report.add_figure(fig, title="Pain ratings per condition 3")


# Plot of difference (average of high pain - average of low pain)
all_behav_plt2 = (
    all_behav_plt1.groupby(["Hz_condition", "participant"])
    .mean(numeric_only=True)
    .reset_index()
)
all_behav_plt2["subResponse"]


behav_cont = all_behav_plt2[all_behav_plt2["Hz_condition"] == "controle"]
behav_10 = all_behav_plt2[all_behav_plt2["Hz_condition"] == "10hz"]
behav_20 = all_behav_plt2[all_behav_plt2["Hz_condition"] == "18hz"]
behav_40 = all_behav_plt2[all_behav_plt2["Hz_condition"] == "42hz"]


assert list(behav_cont["participant"].values) == list(behav_10["participant"].values)
assert list(behav_cont["participant"].values) == list(behav_20["participant"].values)
assert list(behav_cont["participant"].values) == list(behav_40["participant"].values)

# Calculate difference as percentage of the 0-10 scale
contvs10 = (
    (behav_10["subResponse"].values - behav_cont["subResponse"].values) / 10 * 100
)
contvs20 = (
    (behav_20["subResponse"].values - behav_cont["subResponse"].values) / 10 * 100
)
contvs40 = (
    (behav_40["subResponse"].values - behav_cont["subResponse"].values) / 10 * 100
)


all_behav_diff = pd.DataFrame(
    {
        "part": behav_cont["participant"].values,
        "10 Hz": contvs10,
        "18 Hz": contvs20,
        "42 Hz": contvs40,
    }
)

all_behav_diff = all_behav_diff.melt(
    id_vars="part", var_name="Hz_condition", value_name="subResponse"
)

palette = sns.color_palette("viridis", 4)
palette = palette[1:]
# Barplot 1
fig = plt.figure(figsize=(2, 2))
sns.barplot(
    x=all_behav_diff["Hz_condition"],
    y=all_behav_diff["subResponse"],
    hue=all_behav_diff["Hz_condition"],
    hue_order=["10 Hz", "18 Hz", "42 Hz"],
    palette=palette,
    errorbar=("ci", 95),
)
sns.stripplot(
    x=all_behav_diff["Hz_condition"],
    y=all_behav_diff["subResponse"],
    hue=all_behav_diff["Hz_condition"],
    dodge=False,
    linewidth=0.5,
    s=3,
    edgecolor="black",
    alpha=0.4,
    hue_order=["10 Hz", "18 Hz", "42 Hz"],
    palette=palette,
    legend=False,
)
plt.axhline(0, color="black", linestyle="--", lw=1)
plt.xlabel("Frequency vs. control", fontsize=11)
plt.ylabel("Pain rating difference (% of scale)", fontsize=11)
plt.tick_params(labelsize=9)
plt.savefig(
    opj(derivpath, "figures", "behav_pain_intensity_diff.svg"),
    dpi=800,
    bbox_inches="tight",
    transparent=True,
)


#############################
# Statistics on pain ratings
#############################

# 2 x 4 ANOVA on pain ratings
out = pg.rm_anova(
    data=all_behav_plt1,
    dv="subResponse",
    within=["Hz_condition", "temp_condition"],
    subject="participant",
    effsize="np2",
)
# Add greenhouse-geisser corrected df
out["df1_GG"] = np.nan
out["df2_GG"] = np.nan

out["df1_GG"] = out["ddof1"] * out["eps"]
out["df2_GG"] = out["ddof2"] * out["eps"]
out.to_csv(opj(derivpath, "stats", "behav_pain_intensity_anova.csv"))

report.add_html(out.to_html(), title="ANOVA on pain ratings")


# Pairwise comparisons
out = pg.pairwise_tests(
    data=all_behav_plt1,
    dv="subResponse",
    within=["Hz_condition", "temp_condition"],
    subject="participant",
    padjust="bonf",
    return_desc=True,
)
out.to_csv(opj(derivpath, "stats", "behav_pain_intensity_anova_simpleeffects.csv"))
report.add_html(out.to_html(), title="ANOVA simple effects on pain ratings")
report.save(
    opj(derivpath, "stats", "behaviour_report.html"), overwrite=True, open_browser=False
)

##############################
# Descriptive statistics
##############################

part_info = pd.read_csv(opj(bidsroot, "participants.tsv"), sep="\t")

part_info_desc = part_info.describe()

# Add sum for each variable
part_info_desc.loc["sum"] = part_info.sum(numeric_only=True)

part_info_desc.to_csv(opj(derivpath, "stats", "participants_descriptive_stats.csv"))
