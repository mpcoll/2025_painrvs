import seaborn as sns
import numpy as np
import pandas as pd
import os
from os.path import join as opj
import matplotlib.font_manager as fm
import matplotlib
from datetime import datetime
import pingouin as pg
import matplotlib.font_manager as fm
import matplotlib as mpl
import matplotlib.pyplot as plt
import scipy
import scipy.stats
from statsmodels.formula.api import ols as smols


# Use arial narrow font
font_path = "arialnarrow.ttf"
fm.fontManager.addfont(font_path)
font_prop = fm.FontProperties(fname=font_path)
mpl.rcParams["font.family"] = font_prop.get_name()
mpl.rcParams["font.sans-serif"] = [font_prop.get_name()]




# 1 first = 1
# 2 first = 10

# participants to process
# Part label and codition order
part_dict = {
    "sub-001": 1,
    "sub-002": 2,
    "sub-003": 1,
    "sub-004": 2,
    "sub-005": 1,
    "sub-006": 2,
    "sub-007": 1,
    "sub-008": 2,
    "sub-009": 1,
    "sub-010": 2,
    "sub-011": 1,
    "sub-012": 2,
    # "sub-013": 2, # Issue with data - twice 1 Hz
    "sub-014": 2,
    "sub-015": 1,
    "sub-016": 1,
    "sub-017": 1,
    "sub-018": 2,
    "sub-019": 1,
    "sub-020": 2,
    "sub-021": 1,
    "sub-022": 2,
    "sub-023": 1,
    "sub-024": 2,
    "sub-025": 1,
    "sub-026": 2,
    "sub-027": 1,
    "sub-028": 2,
    "sub-029": 1,
    "sub-030": 2,
    "sub-031": 1,
    "sub-032": 2,
    "sub-033": 1,
    "sub-034": 2,
    "sub-035": 1,
    "sub-036": 2,
    "sub-037": 1,
    "sub-038": 2,
    "sub-039": 1,
    "sub-040": 2,
    "sub-041": 1,
    "sub-042": 2,
    "sub-043": 1,
    "sub-044": 2,
    "sub-045": 1,
    "sub-046": 2,
    "sub-047": 1,
    "sub-048": 2,
    "sub-049": 1,
    "sub-050": 2,
}

# Get parts and order
part = [f for f in part_dict.keys()]
order = [f for f in part_dict.values()]

# Get socio data and set index to participant_id
socio_data = pd.read_csv("../data/socio.csv")
socio_data.index = socio_data["participant_id"]


# Create derivatives folder if not exists
if not os.path.exists("../derivatives"):
    os.makedirs("../derivatives")
    os.makedirs("../derivatives/figures")
    os.makedirs("../derivatives/stats")

# Count number in each order
order_count = {1: order.count(1), 2: order.count(2)}

###################################
# Helper function to check assumptions for ANOVA
##################################

def check_rm_anova_postulates(
    data,
    dv,
    within,
    subject,
    save_path=None,
    test_name="anova",
    title=None,
    alpha=0.05,
):
    """Check repeated-measures ANOVA postulates visually and with tests.

    Checks performed:
        1. Normality of residuals (Shapiro-Wilk + Q-Q plot + histogram)
        2. Outlier detection (studentized residuals |z| > 3)
        3. Residuals vs fitted values (homoscedasticity visual check)
        4. Sphericity (Mauchly's test via pingouin, for factors with >2 levels)

    Parameters
    ----------
    data : pd.DataFrame
        Long-format DataFrame with the data.
    dv : str
        Name of the dependent variable column.
    within : str or list of str
        Name(s) of the within-subject factor column(s).
    subject : str
        Name of the subject/participant column.
    save_path : str or Path, optional
        Directory to save figures and summary CSV. If None, figures are
        displayed but not saved.
    test_name : str
        Label used for file names.
    title : str, optional
        Human-readable title for figures and console output. If None,
        defaults to test_name.
    alpha : float
        Significance threshold (default 0.05).

    Returns
    -------
    summary : pd.DataFrame
        Summary table of all postulate checks with status (OK/FAIL).
    """
    from pathlib import Path

    if isinstance(within, str):
        within = [within]

    if title is None:
        title = test_name

    data = data.copy()

    # Build OLS formula
    within_terms = " * ".join([f"C({w})" for w in within])
    formula = f"{dv} ~ C({subject}) + {within_terms}"
    model = smols(formula, data=data).fit()
    influence = model.get_influence()
    residuals = influence.resid_studentized_internal
    fitted = model.fittedvalues

    results = []

    # --- 1. Normality of residuals (Shapiro-Wilk) ---
    shapiro_stat, shapiro_p = scipy.stats.shapiro(residuals)
    results.append({
        "test_name": test_name,
        "check": "Residual normality (Shapiro-Wilk)",
        "statistic": f"W={shapiro_stat:.4f}",
        "p_value": shapiro_p,
        "threshold": f"p > {alpha}",
        "status": "OK" if shapiro_p > alpha else "FAIL",
    })

    # --- 2. Outliers (|studentized residual| > 3.5) ---
    n_outliers = int(np.sum(np.abs(residuals) > 3.5))
    max_abs_resid = float(np.max(np.abs(residuals)))
    results.append({
        "test_name": test_name,
        "check": "Residual outliers (|z| > 3.5)",
        "statistic": f"n={n_outliers}, max|z|={max_abs_resid:.3f}",
        "p_value": np.nan,
        "threshold": "n_outliers <= 3.5",
        "status": "OK" if n_outliers <= 3 else "FAIL",
    })

    # --- 3. Sphericity (Mauchly) for each within factor with >2 levels ---
    for w in within:
        n_levels = data[w].nunique()
        if n_levels <= 2:
            results.append({
                "test_name": test_name,
                "check": f"Sphericity: {w}",
                "statistic": "n/a (2 levels)",
                "p_value": np.nan,
                "threshold": "Automatic with 2 levels",
                "status": "OK",
            })
        else:
            try:
                spher, W, chi2, dof, pval = pg.sphericity(
                    data, dv=dv, subject=subject, within=w,
                )
                results.append({
                    "test_name": test_name,
                    "check": f"Sphericity: {w} (Mauchly)",
                    "statistic": f"W={W:.4f}, chi2={chi2:.3f}, dof={dof}",
                    "p_value": pval,
                    "threshold": f"p > {alpha}",
                    "status": "OK" if bool(spher) else "FAIL",
                })
            except Exception as e:
                results.append({
                    "test_name": test_name,
                    "check": f"Sphericity: {w} (Mauchly)",
                    "statistic": f"Error: {e}",
                    "p_value": np.nan,
                    "threshold": f"p > {alpha}",
                    "status": "SKIP",
                })

    # Interaction sphericity (only if >1 within factor)
    if len(within) > 1:
        try:
            spher, W, chi2, dof, pval = pg.sphericity(
                data, dv=dv, subject=subject, within=within,
            )
            interaction_label = " x ".join(within)
            results.append({
                "test_name": test_name,
                "check": f"Sphericity: {interaction_label} (Mauchly)",
                "statistic": f"W={W:.4f}, chi2={chi2:.3f}, dof={dof}",
                "p_value": pval,
                "threshold": f"p > {alpha}",
                "status": "OK" if bool(spher) else "FAIL",
            })
        except Exception as e:
            interaction_label = " x ".join(within)
            results.append({
                "test_name": test_name,
                "check": f"Sphericity: {interaction_label} (Mauchly)",
                "statistic": f"Error: {e}",
                "p_value": np.nan,
                "threshold": f"p > {alpha}",
                "status": "SKIP",
            })

    summary = pd.DataFrame(results)

    # --- Visual checks ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Postulate checks: {title}", fontsize=14, y=1.02)

    # Q-Q plot
    ax = axes[0]
    scipy.stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title("Q-Q plot of residuals")
    ax.get_lines()[0].set_markerfacecolor("#1f77b4")
    ax.get_lines()[0].set_markeredgecolor("#1f77b4")
    ax.get_lines()[1].set_color("#d62728")
    ax.spines[["top", "right"]].set_visible(False)

    # Histogram of residuals
    ax = axes[1]
    ax.hist(residuals, bins="auto", edgecolor="black", alpha=0.7, color="#1f77b4")
    ax.set_title("Histogram of residuals")
    ax.set_xlabel("Studentized residual")
    ax.set_ylabel("Count")
    ax.spines[["top", "right"]].set_visible(False)

    # Residuals vs fitted
    ax = axes[2]
    ax.scatter(fitted, residuals, alpha=0.5, s=15, color="#1f77b4", edgecolors="black",
               linewidths=0.3)
    ax.axhline(0, color="#d62728", linestyle="--", linewidth=1)
    ax.set_title("Residuals vs Fitted")
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Studentized residual")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            save_path / f"{test_name}_postulate_checks.png",
            dpi=300, bbox_inches="tight",
        )
        summary.to_csv(
            save_path / f"{test_name}_postulate_checks.csv", index=False,
        )

    plt.close(fig)

    # Print summary to console
    print(f"\n{'=' * 60}")
    print(f"Postulate checks: {title}")
    print(f"{'=' * 60}")
    for _, row in summary.iterrows():
        status_marker = "PASS" if row["status"] == "OK" else row["status"]
        p_str = f"p={row['p_value']:.4f}" if pd.notna(row["p_value"]) else ""
        print(f"  [{status_marker:4s}] {row['check']}: {row['statistic']}  {p_str}")
    print(f"{'=' * 60}\n")

    return summary


def check_mixed_anova_postulates(
    data,
    dv,
    within,
    between,
    subject,
    save_path=None,
    test_name="mixed_anova",
    title=None,
    between_labels=None,
    between_title=None,
    alpha=0.05,
):
    """Check mixed ANOVA postulates visually and with tests.

    Extends check_rm_anova_postulates with equality of variance checks
    for the between-subjects factor (Levene's test).

    Parameters
    ----------
    data : pd.DataFrame
        Long-format DataFrame.
    dv : str
        Dependent variable column.
    within : str or list of str
        Within-subject factor(s).
    between : str
        Between-subjects factor.
    subject : str
        Subject column.
    save_path : str or Path, optional
        Directory to save figures and CSV.
    test_name : str
        Label for file names.
    title : str, optional
        Title for figures.
    alpha : float
        Significance threshold.

    Returns
    -------
    summary : pd.DataFrame
        Summary table of all postulate checks.
    """
    from pathlib import Path

    if isinstance(within, str):
        within = [within]

    if title is None:
        title = test_name

    data = data.copy()

    # Build OLS formula including between-subjects factor
    within_terms = " * ".join([f"C({w})" for w in within])
    formula = f"{dv} ~ C({subject}) + {within_terms} * C({between})"
    model = smols(formula, data=data).fit()
    influence = model.get_influence()
    residuals = influence.resid_studentized_internal
    fitted = model.fittedvalues

    results = []

    # --- 1. Normality of residuals (Shapiro-Wilk) ---
    shapiro_stat, shapiro_p = scipy.stats.shapiro(residuals)
    results.append({
        "test_name": test_name,
        "check": "Residual normality (Shapiro-Wilk)",
        "statistic": f"W={shapiro_stat:.4f}",
        "p_value": shapiro_p,
        "threshold": f"p > {alpha}",
        "status": "OK" if shapiro_p > alpha else "FAIL",
    })

    # --- 2. Outliers (|studentized residual| > 3.5) ---
    n_outliers = int(np.sum(np.abs(residuals) > 3.5))
    max_abs_resid = float(np.max(np.abs(residuals)))
    results.append({
        "test_name": test_name,
        "check": "Residual outliers (|z| > 3.5)",
        "statistic": f"n={n_outliers}, max|z|={max_abs_resid:.3f}",
        "p_value": np.nan,
        "threshold": "n_outliers <= 3",
        "status": "OK" if n_outliers <= 3 else "FAIL",
    })

    # --- 3. Sphericity (Mauchly) for each within factor with >2 levels ---
    for w in within:
        n_levels = data[w].nunique()
        if n_levels <= 2:
            results.append({
                "test_name": test_name,
                "check": f"Sphericity: {w}",
                "statistic": "n/a (2 levels)",
                "p_value": np.nan,
                "threshold": "Automatic with 2 levels",
                "status": "OK",
            })
        else:
            try:
                spher, W, chi2, dof, pval = pg.sphericity(
                    data, dv=dv, subject=subject, within=w,
                )
                results.append({
                    "test_name": test_name,
                    "check": f"Sphericity: {w} (Mauchly)",
                    "statistic": f"W={W:.4f}, chi2={chi2:.3f}, dof={dof}",
                    "p_value": pval,
                    "threshold": f"p > {alpha}",
                    "status": "OK" if bool(spher) else "FAIL",
                })
            except Exception as e:
                results.append({
                    "test_name": test_name,
                    "check": f"Sphericity: {w} (Mauchly)",
                    "statistic": f"Error: {e}",
                    "p_value": np.nan,
                    "threshold": f"p > {alpha}",
                    "status": "SKIP",
                })

    # --- 4. Equality of variance (Levene's test) across between-subjects groups ---
    between_groups = [grp[dv].values for _, grp in data.groupby(between)]
    levene_stat, levene_p = scipy.stats.levene(*between_groups)
    results.append({
        "test_name": test_name,
        "check": f"Equality of variance: {between} (Levene)",
        "statistic": f"F={levene_stat:.4f}",
        "p_value": levene_p,
        "threshold": f"p > {alpha}",
        "status": "OK" if levene_p > alpha else "FAIL",
    })

    # Levene's test per within-factor level
    for w in within:
        for level in sorted(data[w].unique()):
            subset = data[data[w] == level]
            grps = [g[dv].values for _, g in subset.groupby(between)]
            lev_s, lev_p = scipy.stats.levene(*grps)
            results.append({
                "test_name": test_name,
                "check": f"Equality of variance: {between} at {w}={level} (Levene)",
                "statistic": f"F={lev_s:.4f}",
                "p_value": lev_p,
                "threshold": f"p > {alpha}",
                "status": "OK" if lev_p > alpha else "FAIL",
            })

    summary = pd.DataFrame(results)

    # --- Visual checks (2x2 panels) ---
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle(f"Postulate checks: {title}", fontsize=14, y=1.02)
    axes = axes.flatten()

    # Q-Q plot
    ax = axes[0]
    scipy.stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title("Q-Q plot of residuals")
    ax.get_lines()[0].set_markerfacecolor("#1f77b4")
    ax.get_lines()[0].set_markeredgecolor("#1f77b4")
    ax.get_lines()[1].set_color("#d62728")
    ax.spines[["top", "right"]].set_visible(False)

    # Histogram of residuals
    ax = axes[1]
    ax.hist(residuals, bins="auto", edgecolor="black", alpha=0.7, color="#1f77b4")
    ax.set_title("Histogram of residuals")
    ax.set_xlabel("Studentized residual")
    ax.set_ylabel("Count")
    ax.spines[["top", "right"]].set_visible(False)

    # Residuals vs fitted
    ax = axes[2]
    ax.scatter(fitted, residuals, alpha=0.5, s=15, color="#1f77b4", edgecolors="black",
               linewidths=0.3)
    ax.axhline(0, color="#d62728", linestyle="--", linewidth=1)
    ax.set_title("Residuals vs Fitted")
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Studentized residual")
    ax.spines[["top", "right"]].set_visible(False)

    # Equality of variance: boxplot of residuals by between-subjects group per within level
    ax = axes[3]
    plot_data = data.copy()
    plot_data["_residual"] = model.resid.values
    plot_data[between] = plot_data[between].astype(str)
    within_col = within[0]
    # Map condition codes to readable labels
    condition_labels = {"0": "Baseline", "1": "1 Hz", "2": "10 Hz"}
    plot_data[within_col] = plot_data[within_col].astype(str).map(
        lambda x: condition_labels.get(x, x)
    )
    cond_order = [condition_labels.get(str(v), str(v)) for v in sorted(data[within_col].unique())]
    # Apply between-subjects labels if provided
    _between_labels = {str(k): v for k, v in between_labels.items()} if between_labels else {}
    if _between_labels:
        plot_data[between] = plot_data[between].map(lambda x: _between_labels.get(x, x))
    _between_title = between_title if between_title else between
    sns.boxplot(
        data=plot_data, x=within_col, y="_residual", hue=between,
        ax=ax, palette="Set2", linewidth=0.8,
        order=cond_order, flierprops={"marker": ""},
    )
    sns.stripplot(
        data=plot_data, x=within_col, y="_residual", hue=between,
        ax=ax, palette="Set2", dodge=True, alpha=0.4, size=3,
        edgecolor="black", linewidth=0.3, legend=False,
        order=cond_order,
    )
    ax.set_title(f"Residual variance by {_between_title}")
    ax.set_xlabel("Condition")
    ax.set_ylabel("Residual")
    ax.legend(title=_between_title, fontsize=8, title_fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            save_path / f"{test_name}_postulate_checks.png",
            dpi=300, bbox_inches="tight",
        )
        summary.to_csv(
            save_path / f"{test_name}_postulate_checks.csv", index=False,
        )

    plt.close(fig)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"Postulate checks: {title}")
    print(f"{'=' * 60}")
    for _, row in summary.iterrows():
        status_marker = "PASS" if row["status"] == "OK" else row["status"]
        p_str = f"p={row['p_value']:.4f}" if pd.notna(row["p_value"]) else ""
        print(f"  [{status_marker:4s}] {row['check']}: {row['statistic']}  {p_str}")
    print(f"{'=' * 60}\n")

    return summary


###################################
# Data handling
###################################


all_files = []
for p, o in zip(part, order):
    # Find folder for this par
    partfold = opj("../data", [f for f in os.listdir("../data") if p in f][0])

    # Find painstim files
    painstimfiles = [f for f in os.listdir(partfold) if "painstim" in f and ".csv" in f]

    # Read base results
    assert len([f for f in painstimfiles if "painstim_base_" in f]) == 1

    base = pd.read_csv(
        opj(partfold, [f for f in painstimfiles if "painstim_base_" in f][0])
    )

    # Depending on participant, the rating column is different and  laser was used for 1-20
    if int(p[4:]) < 21:
        resp = "ratingScale.response"
        laser_flag = 1
    else:
        resp = "rating"
        laser_flag = 0
    # Remove missed trials if any
    base = base[~base[resp].isna()]

    # Read 1Hz results
    assert len([f for f in painstimfiles if "painstim_1_" in f]) == 1
    hz1 = pd.read_csv(
        opj(partfold, [f for f in painstimfiles if "painstim_1_" in f][0])
    )
    # Removed missed trials
    hz1 = hz1[~hz1[resp].isna()]

    # Read 10Hz results
    assert len([f for f in painstimfiles if "painstim_10_" in f]) == 1
    hz10 = pd.read_csv(
        opj(partfold, [f for f in painstimfiles if "painstim_10_" in f][0])
    )
    # Remove missed trials
    hz10 = hz10[~hz10[resp].isna()]

    # Check that time for each file respects the order
    # Get time from filenames
    lightstim_1hz = [f for f in os.listdir(partfold) if "lightstim_1_" in f and ".csv" in f][0]
    assert len([f for f in os.listdir(partfold) if "lightstim_1_" in f and ".csv" in f]) == 1
    lightstim_10hz = [f for f in os.listdir(partfold) if "lightstim_10_" in f and ".csv" in f][0]
    assert len([f for f in os.listdir(partfold) if "lightstim_10_" in f and ".csv" in f]) == 1
    # Extract time and convert to time object
    time_1hz = hz1["date"].values[0].split("_")[-1].split(".")[0]
    time_10hz = hz10["date"].values[0].split("_")[-1].split(".")[0]
    time_base = base["date"].values[0].split("_")[-1].split(".")[0]
    time_light_1hz = lightstim_1hz.split("_")[-1].split(".")[0]
    time_light_10hz = lightstim_10hz.split("_")[-1].split(".")[0]

    if 'h' not in time_1hz:
        time_1hz = time_1hz[:2] + 'h' + time_1hz[2:]
    if 'h' not in time_10hz:
        time_10hz = time_10hz[:2] + 'h' + time_10hz[2:]
    if 'h' not in time_base:
        time_base = time_base[:2] + 'h' + time_base[2:]
    if 'h' not in time_light_1hz:
        time_light_1hz = time_light_1hz[:2] + 'h' + time_light_1hz[2:]
    if 'h' not in time_light_10hz:
        time_light_10hz = time_light_10hz[:2] + 'h' + time_light_10hz[2:]
    # Convert values to time
    time_1hz = datetime.strptime(time_1hz, "%Hh%M").time()
    time_10hz = datetime.strptime(time_10hz, "%Hh%M").time()
    time_base = datetime.strptime(time_base, "%Hh%M").time()
    time_light_1hz = datetime.strptime(time_light_1hz, "%Hh%M").time()
    time_light_10hz = datetime.strptime(time_light_10hz, "%Hh%M").time()
    # Check order
    if o == 1:
        # if o 1 first is 1hz
        assert time_base < time_light_1hz < time_1hz < time_light_10hz < time_10hz
    else:
        # if o 2 first is 10hz
        assert time_base < time_light_10hz < time_10hz < time_light_1hz < time_1hz

    # Check that date in the files is the same as date in socio questionnaire
    try:
        date_base = base["date"].values[0].split("_")[0] + '-' + base["date"].values[0].split("_")[1] + '-' + base["date"].values[0].split("_")[2]
        date_base = datetime.strptime(date_base, "%Y-%b-%d").date()

    except:
        date_base = base["date"].values[0].split("_")[0]
        date_base = datetime.strptime(date_base, "%Y-%m-%d").date()     

    date_socio = socio_data.loc[p, "timestamp"].split(" ")[0]
    # Convert both to datetime object
    date_socio = datetime.strptime(date_socio, "%m/%d/%Y").date()
    assert date_base == date_socio

    # Calculate how many trials
    hz10["ntrials"] = len(hz10)
    hz1["ntrials"] = len(hz1)
    base["ntrials"] = len(base)

    # Put in a "rating" column for easier handling
    base["rating"] = base[resp].copy()
    hz1["rating"] = hz1[resp].copy()
    hz10["rating"] = hz10[resp].copy()

    # Concatenate (base, 1, 10)
    all_part = pd.concat([base, hz1, hz10])
    all_part["participant"] = p
    all_part["ordre"] = o
    all_part["laser_flag"] = laser_flag
    # Divide shock intensity by 10 to get mA
    if not laser_flag:
        all_part["stim_j"] = all_part["stim_j"]/10

    # Add age
    all_part["age"] = socio_data.loc[p, "age"]
    all_part["sex"] = socio_data.loc[p, "sex"]
    all_part["sex_ismale"] = 1 if  socio_data.loc[p, "sex"] == "Masculin" else 0
    all_part["handedness"] = socio_data.loc[p, "handedness"]
    all_part["handedness_isright"] = 1 if socio_data.loc[p, "handedness"] == "Droite" else 0
    all_part["gender_identity"] = socio_data.loc[p, "gender"]
    all_part["test_date"] = str(date_base)
    all_part["avg_baseline"] = base["rating"].mean()


    # Add to list of all participants
    all_files.append(all_part)

# Concatenate all participants
all_files_ = pd.concat(all_files)


# Do a wide format for easier stats in GUI software for students. Seperate ratings for conditions base, 1, and 10 in different columns

# Average ratings and stim_j per condition and participant 
out = all_files_.groupby(["condition", "participant", "stim_j"]).mean(numeric_only=True).reset_index()

# Rename stim_j to stim_intensity to account for laser and shock
out.rename(columns={"stim_j": "stim_intensity"}, inplace=True)

# Keep only relevant columns
out = out[
    [
        "condition",
        "rating",
        "participant",
        "stim_intensity",
        "age",
        "sex_ismale",
        "handedness_isright",
        "laser_flag",
    ]
]


out_wide = out.pivot(index=["participant", "stim_intensity",  "age", "sex_ismale", "handedness_isright", "laser_flag"], columns="condition", values="rating").reset_index()
out_wide.rename(columns={"base": "rating_base", 1: "rating_1", 10: "rating_10"}, inplace=True)

# Add categorical conditions
all_files_['condition_cat'] = all_files_['condition'].astype(str)
all_files_.loc[all_files_["condition"] == "base", "condition"] = 0
all_files_.loc[all_files_["condition"] == 10, "condition"] = 2
all_files_['condition'] = all_files_['condition'].astype(int)
all_files_['condition_cat'] = all_files_['condition_cat'].replace({'base': 'base', '1': '1hz', '10': '10hz', "10.0": '10hz', "1.0": '1hz'})


# Save data
out_wide.to_csv("../derivatives/painentrainment_wide_data.csv", index=False)
all_files_.to_csv("../derivatives/painentrainment_long_data.csv", index=False)

# Save descriptive statistics
desc_stats = out_wide.describe()
count_stats = out_wide.sum()
desc_stats.loc["sum", "sex_ismale"] = count_stats["sex_ismale"]
desc_stats.loc["sum", "handedness_isright"] = count_stats["handedness_isright"]
desc_stats.loc["sum", "laser_flag"] = count_stats["laser_flag"]

desc_stats.to_csv("../derivatives/stats/descriptive_stats.csv")

# Fro stim intensity, seperate according to laser or shock
desc_stats_laser = out_wide[out_wide["laser_flag"] == 1]["stim_intensity"].describe()
desc_stats_shock = out_wide[out_wide["laser_flag"] == 0]["stim_intensity"].describe()
desc_stats_laser.to_csv("../derivatives/stats/descriptive_stats_laser.csv")
desc_stats_shock.to_csv("../derivatives/stats/descriptive_stats_shock.csv")

###################################
# FIGURES 
###################################

# Dot plot of all participants

plt_dat = all_files_.groupby(["condition", "participant"]).mean(numeric_only=True).reset_index()


palette = sns.color_palette("Blues", 52)
fig, ax = plt.subplots(figsize=(4, 3))
for s in plt_dat["participant"].unique():
    sub_dat = plt_dat[plt_dat["participant"] == s]
    sns.lineplot(
        x="condition",
        y="rating",
        data=sub_dat,
        alpha=0.8,
        color=palette[int(s[4:])],
        linewidth=1,
        sort=True,
        errorbar=None,
    )
    sns.stripplot(
        x="condition",
        y="rating",
        data=sub_dat,
        jitter=0,
        ax=ax,
        size=4,
        color=palette[int(s[4:])],
        linewidth=0.5,
        alpha=0.8,
        zorder=20,
    )

sns.boxplot(
    x="condition",
    y="rating",
    data=plt_dat,
    whis=np.inf,
    linewidth=1,
    ax=ax,
    legend=False,
    palette="viridis",
    hue="condition",    
    width=0.4,
    boxprops={"zorder": 10, "alpha": 0.9},
    whiskerprops={"zorder": 10, "alpha": 1},
    medianprops={"zorder": 11, "alpha": 0.9},
)

ax.set_ylim((0, 100))
ax.set_ylabel("Pain rating", fontsize=12)
ax.set_xlabel("Condition", fontsize=12)
ax.tick_params(axis="both", labelsize=10)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["Base", "1 Hz", "10 Hz"])
fig.savefig(opj("../derivatives/figures/dot_plot_bycondition_participant.svg"), dpi=800, transparent=True, bbox_inches="tight")



# Bar plot according to condition and order

pal = [sns.color_palette("viridis")[1], sns.color_palette("viridis")[4]]

plt_dat["ordre"] = order * 3

plt_dat["ordre_lab"] = np.where(plt_dat["ordre"] == 1, "1 Hz -> 10 Hz", "10 Hz -> 1 Hz")

f, (ax_top, ax_bottom) = plt.subplots(
    figsize=(4, 3),
    ncols=1,
    nrows=2,
    sharex=True,
    gridspec_kw={"hspace": 0.05, "height_ratios": [20, 1]},
)
sns.barplot(
    x="condition",
    y="rating",
    hue="ordre_lab",
    ax=ax_top,
    data=plt_dat,
    palette=pal,
    edgecolor="k",
    linewidth=1,
    errorbar=("ci", 95),
    err_kws={'linewidth': 1},
    capsize=0.15,
)
sns.barplot(
    x="condition",
    y="rating",
    hue="ordre_lab",
    ax=ax_bottom,
    data=plt_dat,
    palette=pal,
    edgecolor="k",
    linewidth=1,
    errorbar=("ci", 95),
)
ax_top.set_ylim(20, 70)  # those limits are fake
ax_bottom.set_ylim(0, 3)

sns.despine(ax=ax_bottom)
sns.despine(ax=ax_top, bottom=True)


ax_bottom.set_yticks([0])
ax_bottom.set_ylabel("")
ax_top.set_yticks(np.arange(20, 80, 10))

ax_top.tick_params(labelsize=12)
ax_bottom.tick_params(labelsize=12)

ax_top.legend(
    fontsize=10,
    title="Order",
    loc=(0.45, 0.8),
    frameon=False,
    title_fontsize=10,
)
ax_top.set_ylabel("Pain rating", fontsize=12)
ax_bottom.set_xlabel("Condition", fontsize=12)
ax_top.set_xticks([])
ax_top.set_xlabel("")

d = 0.01  # how big to make the diagonal lines in axes coordinates
# arguments to pass to plot, just so we don't keep repeating them
kwargs = dict(transform=ax_top.transAxes, color="k", linewidth=0.9, clip_on=False)
ax_top.plot((-d, +d), (d - 0.01, d - 0.01), **kwargs)  # top-left diagonal

kwargs.update(transform=ax_bottom.transAxes)  # switch to the bottom axes
ax_bottom.plot((-d, +d), (1 - d, 1 + d), **kwargs)  # bottom-left diagonal
ax_top.set_xticks([])
# remove one of the legend

ax_bottom.set_xticks([0, 1, 2])
ax_bottom.set_xticklabels(["Baseline", "1Hz", "10Hz"], fontsize=10)
ax_top.tick_params(axis="x", which="both", length=0)
ax_bottom.legend_.remove()

f.savefig(opj("../derivatives/figures/bar_plot_order.svg"), dpi=800, transparent=True, bbox_inches="tight")

# Bar plot according to condition only, with dots of all participants
# and gray lines connecting them
pal = ["#CCCCCC", "#3C879C", "#2F9178"]
fig = plt.figure(figsize=(3, 3))
sns.barplot(
    x="condition",
    y="rating",
    data=plt_dat,
    palette=pal,
    edgecolor="k",
    linewidth=1,
    errorbar=("ci", 95),
)
sns.stripplot(
    x="condition",
    y="rating",
    data=plt_dat,
    jitter=0, 
    hue="condition",
    alpha=0.3,
    palette=pal,
    legend=False,
    linewidth=0.5,
    edgecolor="k",
)
for s in plt_dat["participant"].unique():
    sub_dat = plt_dat[plt_dat["participant"] == s]
    sns.lineplot(
        x="condition",
        y="rating",
        data=sub_dat,
        alpha=0.5,
        color="gray",
        linewidth=0.7,
        sort=True,
        errorbar=None,
    )
plt.xticks([0, 1, 2], ["Baseline", "1 Hz", "10 Hz"])
plt.ylim((0, 100))
plt.ylabel("Pain rating", fontsize=12)
plt.xlabel("Condition", fontsize=12)
plt.tick_params(labelsize=10)
plt.savefig(
    opj("../derivatives/figures/bar_plot_bycondition_participant.svg"),
    dpi=800,
    bbox_inches="tight",
)



# Bar plot according to condition only, with dots of all participants
# and gray lines connecting them, but split by laser vs shock
plt_dat["laser_flag"] = np.where(plt_dat["laser_flag"] == 1, "Laser", "Shock")

pal = 'cividis'
fig = plt.figure(figsize=(4, 3))
sns.barplot(
    x="condition",
    y="rating",
    data=plt_dat,
    palette=pal,
    edgecolor="k",
    linewidth=1,
    hue="laser_flag",   
    errorbar=("ci", 95),
)
sns.stripplot(
    x="condition",
    y="rating",
    data=plt_dat,
    jitter=0.1, 
    hue="laser_flag",
    alpha=0.3,
    palette=pal,
    linewidth=0.5,
    dodge=True,
    legend=False,
    edgecolor="k",
)

plt.xticks([0, 1, 2], ["Baseline", "1 Hz", "10 Hz"])
plt.ylim((0, 100))
plt.ylabel("Pain rating", fontsize=12)
plt.xlabel("Condition", fontsize=12)
plt.tick_params(labelsize=10)
plt.legend(title="Stimulus type", fontsize=10, title_fontsize=10, loc='upper left', frameon=False)
plt.savefig(
    opj("../derivatives/figures/bar_plot_bycondition_participant_lasershock.svg"),
    dpi=800,
    bbox_inches="tight",
)

# Difference vs baseline plot



# Do difference vs baseline
out_wide["rating1_vs_base"] = out_wide["rating_1"] - out_wide["rating_base"]
out_wide["rating10_vs_base"] = out_wide["rating_10"] - out_wide["rating_base"]

out_wide["laser_flag_string"] = np.where(out_wide["laser_flag"] == 1, "Laser", "Shock")

diff_frame_melt = pd.melt(
    out_wide, 
    value_vars=["rating1_vs_base", "rating10_vs_base"], 
    id_vars=["participant", "laser_flag_string"],
    var_name="condition"  # Add this!
)



# Do difference vs baseline
out_wide["rating1_vs_base"] = out_wide["rating_1"] - out_wide["rating_base"]
out_wide["rating10_vs_base"] = out_wide["rating_10"] - out_wide["rating_base"]

out_wide["laser_flag_string"] = np.where(out_wide["laser_flag"] == 1, "Laser", "Shock")

diff_frame_melt = pd.melt(
    out_wide, 
    value_vars=["rating1_vs_base", "rating10_vs_base"], 
    id_vars=["participant", "laser_flag_string"],
    var_name="condition"  # Add this!
)

# Do same two figures as before, but add laser vs shock as hue
pal = ["#3C879C", "#2F9178"]
fig = plt.figure(figsize=(3, 3))
sns.barplot(
    x="condition",
    y="value",
    data=diff_frame_melt,
    palette=pal,
    edgecolor="k",
    linewidth=1,
    errorbar=("ci", 95),
    order=["rating1_vs_base", "rating10_vs_base"],
)
sns.stripplot(
    x="condition",
    y="value",
    data=diff_frame_melt,
    jitter=0.1,
    alpha=0.5,
    palette=pal,
    linewidth=0.5,
    dodge=False,
    legend=False,
    edgecolor="k",
    order=["rating1_vs_base", "rating10_vs_base"],
)
plt.xticks([0, 1], ["1 Hz - Baseline", "10 Hz - Baseline"])
plt.xlabel("Entrainment vs. Baseline", fontsize=12)
plt.axhline(0, color="k", linestyle="--", linewidth=1)
plt.ylabel("Pain rating difference", fontsize=12)

plt.savefig(
    opj("../derivatives/figures/bar_plot_diff_vs_base.svg"),
    dpi=800,
    bbox_inches="tight",
)

# Do same two figures as before, but add laser vs shock as hue
pal = 'cividis'
fig = plt.figure(figsize=(3, 3))
sns.barplot(
    x="condition",
    y="value",
    data=diff_frame_melt,
    palette=pal,
    edgecolor="k",
    linewidth=1,
    hue="laser_flag_string",
    errorbar=("ci", 95),
    order=["rating1_vs_base", "rating10_vs_base"],
)
sns.stripplot(
    x="condition",
    y="value",
    data=diff_frame_melt,
    jitter=0.1,
    hue="laser_flag_string",
    alpha=0.3,
    palette=pal,
    linewidth=0.5,
    dodge=True,
    legend=False,
    edgecolor="k",
    order=["rating1_vs_base", "rating10_vs_base"],
)
plt.xticks([0, 1], ["1 Hz - Baseline", "10 Hz - Baseline"])
plt.xlabel("Entrainment vs. Baseline", fontsize=12)
plt.axhline(0, color="k", linestyle="--", linewidth=1)
plt.ylabel("Rating difference", fontsize=12)

plt.legend(title="Stimulus type", fontsize=10, title_fontsize=10, loc='upper left', frameon=False)
plt.savefig(
    opj("../derivatives/figures/bar_plot_diff_vs_base_lasershock.svg"),
    dpi=800,
    bbox_inches="tight",
)

##############################
# STATS
##############################

# Do a  2 (Order) x 3 (Condition) mixed ANOVA
anova_data = all_files_.groupby(["participant", "condition", "ordre"]).mean(numeric_only=True).reset_index()


out = pg.mixed_anova(
    data=anova_data, dv="rating", within="condition", between="ordre", subject="participant", effsize="np2"
)
out.to_csv("../derivatives/stats/2Order_3Condition_mixed_anova.csv", index=False)

# Check postulates for 2 Order x 3 Condition mixed ANOVA
check_mixed_anova_postulates(
    data=anova_data,
    dv="rating",
    within="condition",
    between="ordre",
    subject="participant",
    save_path="../derivatives/stats",
    test_name="2Order_3Condition_mixed_anova",
    title="2 (Order) x 3 (Condition) Mixed ANOVA",
    between_labels={1: "1 Hz → 10 Hz", 2: "10 Hz → 1 Hz"},
    between_title="Order",
)

# Check postulates for the within-subjects condition effect (RM ANOVA)
check_rm_anova_postulates(
    data=anova_data,
    dv="rating",
    within="condition",
    subject="participant",
    save_path="../derivatives/stats",
    test_name="3Condition_rm_anova",
    title="3 (Condition) RM ANOVA",
)

# DO ttests for difference vs baseline
out = pg.ttest(out_wide['rating10_vs_base'], 0)
out.to_csv("../derivatives/stats/rating10_vs_base_ttest.csv", index=False)
out = pg.ttest(out_wide['rating1_vs_base'], 0)
out.to_csv("../derivatives/stats/rating1_vs_base_ttest.csv", index=False)
out = pg.ttest(out_wide['rating10_vs_base'], out_wide['rating1_vs_base'], paired=True)
out.to_csv("../derivatives/stats/rating10vsbase_vs_1vsbase_ttest.csv", index=False)



# Additional analyses comparing intensity between laser and shock and interaction with condition and order
anova_data_laser = all_files_.groupby(["participant", "condition", "laser_flag"]).mean(numeric_only=True).reset_index()

out = pg.mixed_anova(
    data=anova_data_laser, dv="rating", within="condition", between="laser_flag", subject="participant")
out.to_csv("../derivatives/stats/2LaserShock_3Condition_mixed_anova.csv", index=False)

# Check postulates for 2 LaserShock x 3 Condition mixed ANOVA
check_mixed_anova_postulates(
    data=anova_data_laser,
    dv="rating",
    within="condition",
    between="laser_flag",
    subject="participant",
    save_path="../derivatives/stats",
    test_name="2LaserShock_3Condition_mixed_anova",
    title="2 (Laser/Shock) x 3 (Condition) Mixed ANOVA",
    between_labels={0: "Shock", 1: "Laser"},
    between_title="Stimulus type",
)



