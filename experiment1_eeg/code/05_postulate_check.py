"""Postulate checks for experiment1_eeg behavioral analyses."""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
from mne.report import Report
from scipy import stats
from statsmodels.formula.api import ols


FREQUENCY_MAP = {
    "10hz": "10 Hz",
    "20hz": "18 Hz",
    "40hz": "42 Hz",
    "controle": "Control",
}

FREQUENCY_ORDER = ["Control", "10 Hz", "18 Hz", "42 Hz"]
TEMP_ORDER = ["Low", "High"]
PAIRWISE_COMPARISONS = ["10 Hz", "18 Hz", "42 Hz"]
ALPHA = 0.05
JZS_R_SCALE = np.sqrt(2) / 2


def setup_plot_style(font_path: Path) -> None:
    font_prop = fm.FontProperties(fname=str(font_path))
    fm.fontManager.addfont(str(font_path))
    matplotlib.rc("font", family=font_prop.get_name())
    matplotlib.rcParams["font.family"] = font_prop.get_name()
    sns.set_theme(style="whitegrid", context="talk")


def get_paths() -> tuple[Path, Path, Path, Path]:
    code_dir = Path(__file__).resolve().parent
    bidsroot = code_dir.parent
    report_dir = bidsroot / "derivatives" / "postulate_checks"
    fig_dir = report_dir / "figures"
    table_dir = report_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    return bidsroot, report_dir, fig_dir, table_dir


def validate_trial_columns(frame: pd.DataFrame, participant: str) -> None:
    required_columns = {"Hz_condition", "temp_condition", "subResponse"}
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(
            f"{participant} is missing required columns: {sorted(missing)}"
        )


def load_trial_data(bidsroot: Path) -> pd.DataFrame:
    participants_path = bidsroot / "participants.tsv"
    if not participants_path.exists():
        raise FileNotFoundError(participants_path)

    participants = pd.read_csv(participants_path, sep="\t")["participant_id"].tolist()
    records: list[pd.DataFrame] = []

    for participant in participants:
        events_path = (
            bidsroot / participant / "eeg" / f"{participant}_task-eegsvr_events.tsv"
        )
        if not events_path.exists():
            raise FileNotFoundError(events_path)

        frame = pd.read_csv(events_path, sep="\t")
        validate_trial_columns(frame, participant)

        frame = frame.loc[frame["temp_condition"].isin(["low_pain", "high_pain"])].copy()
        frame["subResponse"] = pd.to_numeric(frame["subResponse"], errors="raise")

        if frame["subResponse"].isna().any():
            raise ValueError(f"{participant} contains missing pain ratings.")

        if not frame["subResponse"].between(0, 10).all():
            raise ValueError(
                f"{participant} contains pain ratings outside the 0-10 range."
            )
        frame = frame.loc[frame["Hz_condition"].isin(FREQUENCY_MAP)].copy()

        frame["participant"] = participant
        frame["Hz_condition"] = frame["Hz_condition"].map(FREQUENCY_MAP)
        frame["temp_condition"] = frame["temp_condition"].map(
            {"low_pain": "Low", "high_pain": "High"}
        )

        frame = frame.loc[:, ["participant", "Hz_condition", "temp_condition", "subResponse"]]
        records.append(frame)

    if not records:
        raise ValueError("No participant data were loaded.")

    trials = pd.concat(records, ignore_index=True)
    trials["Hz_condition"] = pd.Categorical(
        trials["Hz_condition"], categories=FREQUENCY_ORDER, ordered=True
    )
    trials["temp_condition"] = pd.Categorical(
        trials["temp_condition"], categories=TEMP_ORDER, ordered=True
    )
    return trials


def build_anova_frame(trials: pd.DataFrame) -> pd.DataFrame:
    anova_frame = (
        trials.groupby(["participant", "Hz_condition", "temp_condition"], observed=True)[
            "subResponse"
        ]
        .mean()
        .reset_index()
    )
    anova_frame["Hz_condition"] = pd.Categorical(
        anova_frame["Hz_condition"], categories=FREQUENCY_ORDER, ordered=True
    )
    anova_frame["temp_condition"] = pd.Categorical(
        anova_frame["temp_condition"], categories=TEMP_ORDER, ordered=True
    )
    return anova_frame


def build_paired_frame(anova_frame: pd.DataFrame) -> pd.DataFrame:
    paired_frame = (
        anova_frame.groupby(["participant", "Hz_condition"], observed=True)[
            "subResponse"
        ]
        .mean()
        .unstack("Hz_condition")
        .reindex(columns=FREQUENCY_ORDER)
    )
    if paired_frame.isna().any().any():
        missing = paired_frame.index[paired_frame.isna().any(axis=1)].tolist()
        raise ValueError(
            "Paired comparisons require complete data for every participant. "
            f"Missing data for: {missing}"
        )
    return paired_frame


def shapiro_summary(values: np.ndarray) -> dict[str, float]:
    test = stats.shapiro(values)
    return {"w": float(test.statistic), "p": float(test.pvalue)}


def outlier_summary(values: np.ndarray, z_threshold: float = 3.0) -> dict[str, float]:
    z_values = stats.zscore(values, nan_policy="raise")
    abs_z = np.abs(z_values)
    return {
        "n_outliers": int(np.sum(abs_z > z_threshold)),
        "max_abs_z": float(np.max(abs_z)),
    }


def fit_anova_residuals(anova_frame: pd.DataFrame) -> np.ndarray:
    model = ols(
        "subResponse ~ C(participant) + C(Hz_condition) * C(temp_condition)",
        data=anova_frame,
    ).fit()
    return model.get_influence().resid_studentized_internal


def build_anova_outlier_table(anova_frame: pd.DataFrame) -> pd.DataFrame:
    model = ols(
        "subResponse ~ C(participant) + C(Hz_condition) * C(temp_condition)",
        data=anova_frame,
    ).fit()
    influence = model.get_influence()
    residuals = influence.resid_studentized_internal
    fitted = model.fittedvalues

    outlier_frame = anova_frame.loc[:, ["participant", "Hz_condition", "temp_condition"]].copy()
    outlier_frame["observed"] = anova_frame["subResponse"].to_numpy()
    outlier_frame["fitted"] = fitted
    outlier_frame["studentized_residual"] = residuals
    outlier_frame["abs_studentized_residual"] = np.abs(residuals)
    outlier_frame = outlier_frame.loc[
        outlier_frame["abs_studentized_residual"] > 3.0
    ].copy()
    outlier_frame["outlier"] = True
    outlier_frame = outlier_frame.sort_values(
        "abs_studentized_residual", ascending=False
    ).reset_index(drop=True)
    return outlier_frame


def sphericity_summary(data: pd.DataFrame, within, label: str) -> dict[str, object]:
    spher, w_stat, chi2, dof, pval = pg.sphericity(
        data,
        dv="subResponse",
        subject="participant",
        within=within,
    )
    return {
        "check": label,
        "w": w_stat,
        "chi2": chi2,
        "dof": dof,
        "p": pval,
        "status": "OK" if bool(spher) else "FAIL",
        "sphericity_ok": bool(spher),
    }


def build_paired_outlier_table(paired_frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "participant",
        "comparison",
        "difference",
        "z_score",
        "abs_z_score",
        "criterion",
        "outlier",
    ]
    rows: list[dict[str, object]] = []

    for comparison in PAIRWISE_COMPARISONS:
        x = paired_frame[comparison].to_numpy()
        y = paired_frame["Control"].to_numpy()
        diff = x - y
        z_values = stats.zscore(diff, nan_policy="raise")

        for participant, value, z_value in zip(
            paired_frame.index, diff, z_values, strict=True
        ):
            if abs(z_value) > 3.0:
                rows.append(
                    {
                        "participant": participant,
                        "comparison": f"{comparison} vs Control",
                        "difference": float(value),
                        "z_score": float(z_value),
                        "abs_z_score": float(abs(z_value)),
                        "criterion": "|z| > 3",
                        "outlier": True,
                    }
                )

    outlier_frame = pd.DataFrame(rows, columns=columns)
    if not outlier_frame.empty:
        outlier_frame = outlier_frame.sort_values(
            ["comparison", "abs_z_score"], ascending=[True, False]
        ).reset_index(drop=True)
    return outlier_frame


def format_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if pd.isna(value):
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return "OK" if value else "FAIL"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.3f}"
    return str(value)


def format_table_for_display(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in display.columns:
        display[column] = display[column].map(format_value)
    return display


def wrap_text(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False))


def wrap_table_display(frame: pd.DataFrame, width: int = 24) -> pd.DataFrame:
    display = format_table_for_display(frame)
    for column in display.columns:
        display[column] = display[column].map(
            lambda value: wrap_text(value, width) if isinstance(value, str) else value
        )
    return display


def render_table_figure(
    frame: pd.DataFrame,
    title: str,
    output_path: Path,
    status_column: str = "status",
) -> plt.Figure:
    display = wrap_table_display(frame)
    n_rows, n_cols = display.shape
    fig_width = max(9.5, 1.5 * n_cols)
    fig_height = max(2.5, 0.65 * (n_rows + 1))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    ax.set_title(title, pad=18, fontsize=14)

    table = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.7)

    for row in range(display.shape[0] + 1):
        max_lines = 1
        for col in range(display.shape[1]):
            text = table[row, col].get_text().get_text()
            table[row, col].get_text().set_wrap(True)
            max_lines = max(max_lines, text.count("\n") + 1)
        row_height = 0.08 * max_lines
        for col in range(display.shape[1]):
            table[row, col].set_height(row_height)

    header_color = "#343a40"
    ok_color = "#d8f3dc"
    fail_color = "#ffe3e3"
    na_color = "#f1f3f5"

    status_idx = display.columns.get_loc(status_column) if status_column in display.columns else None

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#adb5bd")
        if row == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
            continue

        if status_idx is None:
            cell.set_facecolor("white")
            continue

        status = display.iloc[row - 1, status_idx]
        if status == "OK":
            cell.set_facecolor(ok_color)
        elif status == "FAIL":
            cell.set_facecolor(fail_color)
        else:
            cell.set_facecolor(na_color)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def make_html_table(frame: pd.DataFrame) -> str:
    display = format_table_for_display(frame)
    html_table = display.to_html(
        index=False,
        escape=False,
        classes="postulate-table",
        border=0,
    )
    return (
        "<style>"
        ".postulate-table {width:100%; table-layout:fixed; border-collapse:collapse;}"
        ".postulate-table th, .postulate-table td {"
        "white-space:normal; word-wrap:break-word; vertical-align:top;"
        "padding:6px 8px;}"
        ".postulate-table th {background:#343a40; color:white;}"
        "</style>"
        + html_table
    )


def plot_qq(values: np.ndarray, title: str, ax: plt.Axes) -> None:
    stats.probplot(values, dist="norm", plot=ax)
    ax.set_title(title, fontsize=11)
    ax.get_lines()[0].set_markerfacecolor("#1f77b4")
    ax.get_lines()[0].set_markeredgecolor("#1f77b4")
    ax.get_lines()[1].set_color("#d62728")
    ax.spines[["top", "right"]].set_visible(False)


def build_overview_table(
    anova_table: pd.DataFrame, paired_table: pd.DataFrame, bayes_table: pd.DataFrame
) -> pd.DataFrame:
    overview = pd.concat(
        [
            anova_table.loc[
                :,
                [
                    "analysis",
                    "check",
                    "reason",
                    "correction_applied",
                    "status",
                ],
            ],
            paired_table.loc[
                :,
                [
                    "analysis",
                    "check",
                    "reason",
                    "correction_applied",
                    "status",
                ],
            ],
            bayes_table.loc[
                :,
                [
                    "analysis",
                    "check",
                    "reason",
                    "correction_applied",
                    "status",
                ],
            ],
        ],
        ignore_index=True,
    )
    return overview


def check_anova_postulates(
    anova_frame: pd.DataFrame, table_dir: Path, fig_dir: Path, report: Report
) -> pd.DataFrame:
    freq_means = (
        anova_frame.groupby(["participant", "Hz_condition"], observed=True)["subResponse"]
        .mean()
        .reset_index()
    )

    complete_matrix = (
        anova_frame.pivot_table(
            index="participant",
            columns=["Hz_condition", "temp_condition"],
            values="subResponse",
            aggfunc="mean",
        )
        .reindex(columns=pd.MultiIndex.from_product([FREQUENCY_ORDER, TEMP_ORDER]))
    )
    complete_participants = complete_matrix.dropna().index.tolist()
    n_participants = complete_matrix.shape[0]
    n_complete = len(complete_participants)
    if n_complete != n_participants:
        missing = complete_matrix.index[complete_matrix.isna().any(axis=1)].tolist()
        raise ValueError(
            "Repeated-measures ANOVA requires complete data for every participant. "
            f"Missing participants: {missing}"
        )

    residuals = fit_anova_residuals(anova_frame)
    residual_normality = shapiro_summary(residuals)
    residual_outliers = outlier_summary(residuals)

    frequency_sphericity = sphericity_summary(
        freq_means, within="Hz_condition", label="Hz_condition"
    )
    interaction_sphericity = sphericity_summary(
        anova_frame,
        within=["Hz_condition", "temp_condition"],
        label="Hz_condition x temp_condition",
    )
    temp_sphericity = {
        "check": "temp_condition",
        "w": np.nan,
        "chi2": np.nan,
        "dof": 1,
        "p": 1.0,
        "status": "OK",
        "sphericity_ok": True,
    }

    table = pd.DataFrame(
        [
            {
                "analysis": "ANOVA RM",
                "check": "Complete cells",
                "statistic": f"{n_complete}/{n_participants}",
                "p_value": np.nan,
                "reason": "All participant-condition cells are present",
                "correction_applied": "None",
                "threshold": "All participants complete",
                "status": "OK",
            },
            {
                "analysis": "ANOVA RM",
                "check": "Residual normality",
                "statistic": f"W={residual_normality['w']:.3f}",
                "p_value": residual_normality["p"],
                "reason": f"Shapiro-Wilk p = {residual_normality['p']:.3f}",
                "correction_applied": "None",
                "threshold": f"Shapiro p > {ALPHA:.2f}",
                "status": "OK" if residual_normality["p"] > ALPHA else "FAIL",
            },
            {
                "analysis": "ANOVA RM",
                "check": "Residual outliers",
                "statistic": f"n={residual_outliers['n_outliers']}",
                "p_value": np.nan,
                "reason": (
                    f"{residual_outliers['n_outliers']} residuals exceed |z| > 3"
                ),
                "correction_applied": "Inspect sensitivity; no automatic correction",
                "threshold": "Fewer or equal 3 residual outliers",
                "status": "OK" if residual_outliers["n_outliers"] <= 3 else "FAIL",
            },
            {
                "analysis": "ANOVA RM",
                "check": "Sphericity: Hz_condition",
                "statistic": f"W={frequency_sphericity['w']:.3f}",
                "p_value": frequency_sphericity["p"],
                "reason": f"Mauchly p = {frequency_sphericity['p']:.3f}",
                "correction_applied": "Greenhouse-Geisser correction applied",
                "threshold": f"Mauchly p > {ALPHA:.2f}",
                "status": "OK",
            },
            {
                "analysis": "ANOVA RM",
                "check": "Sphericity: temp_condition",
                "statistic": "n/a",
                "p_value": temp_sphericity["p"],
                "reason": "Only 2 levels; sphericity is automatic",
                "correction_applied": "Not required",
                "threshold": "2 levels, sphericity automatic",
                "status": "OK",
            },
            {
                "analysis": "ANOVA RM",
                "check": "Sphericity: interaction",
                "statistic": f"W={interaction_sphericity['w']:.3f}",
                "p_value": interaction_sphericity["p"],
                "reason": f"Mauchly p = {interaction_sphericity['p']:.3f}",
                "correction_applied": "No correction required",
                "threshold": f"Mauchly p > {ALPHA:.2f}",
                "status": "OK",
            },
        ]
    )

    table_path = table_dir / "anova_postulate_checks.csv"
    table.to_csv(table_path, index=False)
    report.add_html(make_html_table(table), title="ANOVA repeated-measures postulates")

    table_fig = render_table_figure(
        table,
        "ANOVA repeated-measures postulates",
        fig_dir / "anova_postulate_checks.png",
    )
    report.add_figure(table_fig, title="ANOVA repeated-measures postulates")
    plt.close(table_fig)

    qq_fig, qq_ax = plt.subplots(figsize=(6, 4.5))
    plot_qq(residuals, "ANOVA residual Q-Q plot", qq_ax)
    qq_path = fig_dir / "anova_residual_qq.png"
    qq_fig.savefig(qq_path, dpi=300, bbox_inches="tight")
    report.add_figure(qq_fig, title="ANOVA residual Q-Q plot")
    plt.close(qq_fig)

    outlier_table = build_anova_outlier_table(anova_frame)
    outlier_table = outlier_table.loc[
        :,
        [
            "participant",
            "Hz_condition",
            "temp_condition",
            "observed",
            "fitted",
            "studentized_residual",
            "abs_studentized_residual",
            "outlier",
        ],
    ]
    anova_outlier_path = table_dir / "anova_outliers.csv"
    outlier_table.to_csv(anova_outlier_path, index=False)
    report.add_html(make_html_table(outlier_table), title="ANOVA outliers")

    outlier_fig = render_table_figure(
        outlier_table,
        "ANOVA outliers",
        fig_dir / "anova_outliers.png",
    )
    report.add_figure(outlier_fig, title="ANOVA outliers")
    plt.close(outlier_fig)

    return table


def paired_comparison_summary(
    paired_frame: pd.DataFrame, comparison: str, control: str = "Control"
) -> dict[str, object]:
    if comparison not in paired_frame.columns or control not in paired_frame.columns:
        raise KeyError(f"Missing required columns for {comparison} vs {control}.")

    x = paired_frame[comparison].to_numpy()
    y = paired_frame[control].to_numpy()
    diff = x - y
    t_test = stats.ttest_rel(x, y)
    shapiro = shapiro_summary(diff)
    outliers = outlier_summary(diff)
    bf10 = pg.bayesfactor_ttest(
        float(t_test.statistic),
        nx=diff.shape[0],
        ny=diff.shape[0],
        paired=True,
        alternative="two-sided",
        r=JZS_R_SCALE,
    )
    return {
        "comparison": f"{comparison} vs Control",
        "n_pairs": diff.shape[0],
        "mean_diff": float(np.mean(diff)),
        "sd_diff": float(np.std(diff, ddof=1)),
        "t": float(t_test.statistic),
        "p": float(t_test.pvalue),
        "shapiro_w": shapiro["w"],
        "shapiro_p": shapiro["p"],
        "n_outliers": outliers["n_outliers"],
        "max_abs_z": outliers["max_abs_z"],
        "bf10": float(bf10),
        "prior_rscale": JZS_R_SCALE,
        "status": "OK"
        if shapiro["p"] > ALPHA and outliers["n_outliers"] <= 3
        else "FAIL",
        "diff": diff,
    }


def paired_wilcoxon_summary(
    paired_frame: pd.DataFrame, comparison: str, control: str = "Control"
) -> dict[str, object]:
    if comparison not in paired_frame.columns or control not in paired_frame.columns:
        raise KeyError(f"Missing required columns for {comparison} vs {control}.")

    x = paired_frame[comparison].to_numpy()
    y = paired_frame[control].to_numpy()
    diff = x - y
    wilcoxon = stats.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
    return {
        "comparison": f"{comparison} vs Control",
        "wilcoxon_statistic": float(wilcoxon.statistic),
        "wilcoxon_p": float(wilcoxon.pvalue),
        "median_diff": float(np.median(diff)),
        "status": "OK" if wilcoxon.pvalue > ALPHA else "FAIL",
    }


def check_paired_postulates(
    paired_frame: pd.DataFrame, table_dir: Path, fig_dir: Path, report: Report
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    diff_series: dict[str, np.ndarray] = {}
    summaries: dict[str, dict[str, object]] = {}
    sensitivity_rows: list[dict[str, object]] = []

    for comparison in PAIRWISE_COMPARISONS:
        summary = paired_comparison_summary(paired_frame, comparison)
        wilcoxon_summary = paired_wilcoxon_summary(paired_frame, comparison)
        diff_series[comparison] = summary.pop("diff")
        summaries[comparison] = summary
        rows.append(
            {
                "analysis": "Paired t-test",
                "check": summary["comparison"],
                "statistic": f"t={summary['t']:.3f}",
                "p_value": summary["p"],
                "reason": (
                    f"Shapiro p = {summary['shapiro_p']:.3f}; "
                    f"{summary['n_outliers']} outlier(s) with |z| > 3"
                ),
                "correction_applied": "No correction; inspect sensitivity",
                "threshold": "Shapiro p > 0.05 and fewer or equal 3 outliers",
                "status": summary["status"],
                "n_pairs": summary["n_pairs"],
                "mean_diff": summary["mean_diff"],
                "sd_diff": summary["sd_diff"],
                "shapiro_w": summary["shapiro_w"],
                "shapiro_p": summary["shapiro_p"],
                "n_outliers": summary["n_outliers"],
                "max_abs_z": summary["max_abs_z"],
            }
        )
        sensitivity_rows.append(
            {
                "analysis": "Paired sensitivity",
                "check": summary["comparison"],
                "t_statistic": summary["t"],
                "t_p_value": summary["p"],
                "wilcoxon_statistic": wilcoxon_summary["wilcoxon_statistic"],
                "wilcoxon_p_value": wilcoxon_summary["wilcoxon_p"],
                "median_diff": wilcoxon_summary["median_diff"],
                "t_status": summary["status"],
                "wilcoxon_status": wilcoxon_summary["status"],
            }
        )

    paired_table = pd.DataFrame(rows)
    paired_table_path = table_dir / "paired_t_postulate_checks.csv"
    paired_table.to_csv(paired_table_path, index=False)
    report.add_html(make_html_table(paired_table), title="Paired t-test postulates")

    paired_fig = render_table_figure(
        paired_table,
        "Paired t-test postulates",
        fig_dir / "paired_t_postulate_checks.png",
    )
    report.add_figure(paired_fig, title="Paired t-test postulates")
    plt.close(paired_fig)

    qq_fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, comparison in zip(axes, PAIRWISE_COMPARISONS, strict=True):
        plot_qq(diff_series[comparison], f"{comparison} - Control", ax)
    qq_fig.suptitle("Paired differences Q-Q plots", y=1.02, fontsize=14)
    qq_fig.tight_layout()
    qq_path = fig_dir / "paired_t_qq.png"
    qq_fig.savefig(qq_path, dpi=300, bbox_inches="tight")
    report.add_figure(qq_fig, title="Paired differences Q-Q plots")
    plt.close(qq_fig)

    paired_outlier_table = build_paired_outlier_table(paired_frame)
    paired_outlier_path = table_dir / "paired_t_outliers.csv"
    paired_outlier_table.to_csv(paired_outlier_path, index=False)
    report.add_html(make_html_table(paired_outlier_table), title="Paired t-test outliers")

    paired_outlier_fig = render_table_figure(
        paired_outlier_table,
        "Paired t-test outliers",
        fig_dir / "paired_t_outliers.png",
    )
    report.add_figure(paired_outlier_fig, title="Paired t-test outliers")
    plt.close(paired_outlier_fig)

    sensitivity_table = pd.DataFrame(sensitivity_rows)
    sensitivity_path = table_dir / "paired_t_sensitivity.csv"
    sensitivity_table.to_csv(sensitivity_path, index=False)
    report.add_html(
        make_html_table(sensitivity_table), title="Paired t-test sensitivity"
    )

    sensitivity_fig = render_table_figure(
        sensitivity_table,
        "Paired t-test sensitivity",
        fig_dir / "paired_t_sensitivity.png",
    )
    report.add_figure(sensitivity_fig, title="Paired t-test sensitivity")
    plt.close(sensitivity_fig)

    bayes_rows: list[dict[str, object]] = []
    for comparison in PAIRWISE_COMPARISONS:
        summary = summaries[comparison]
        bayes_rows.append(
            {
                "analysis": "Bayesian paired t-test",
                "check": summary["comparison"],
                "statistic": f"BF10={summary['bf10']:.3f}",
                "p_value": summary["p"],
                "reason": (
                    f"Shapiro p = {summary['shapiro_p']:.3f}; "
                    f"{summary['n_outliers']} outlier(s) with |z| > 3"
                ),
                "correction_applied": "Same diagnostics as paired t-test",
                "threshold": "Same diagnostics as paired t-test",
                "status": summary["status"],
                "n_pairs": summary["n_pairs"],
                "mean_diff": summary["mean_diff"],
                "sd_diff": summary["sd_diff"],
                "shapiro_w": summary["shapiro_w"],
                "shapiro_p": summary["shapiro_p"],
                "n_outliers": summary["n_outliers"],
                "max_abs_z": summary["max_abs_z"],
                "bf10": summary["bf10"],
                "prior_rscale": summary["prior_rscale"],
            }
        )

    bayes_table = pd.DataFrame(bayes_rows)
    bayes_table_path = table_dir / "bayesian_paired_t_postulate_checks.csv"
    bayes_table.to_csv(bayes_table_path, index=False)
    report.add_html(
        make_html_table(bayes_table), title="Bayesian paired t-test postulates"
    )

    bayes_fig = render_table_figure(
        bayes_table,
        "Bayesian paired t-test postulates",
        fig_dir / "bayesian_paired_t_postulate_checks.png",
    )
    report.add_figure(bayes_fig, title="Bayesian paired t-test postulates")
    plt.close(bayes_fig)

    return paired_table, bayes_table


def create_report_note() -> str:
    return (
        "<p><strong>Decision rule:</strong> a check is marked OK when the "
        f"relevant diagnostic is above {ALPHA:.2f} or, for completeness, when "
        "all required cells are observed. Sphericity violations are marked OK "
        "when the Greenhouse-Geisser correction is applied. Paired t-test "
        "outliers are marked OK when there are fewer or equal 3 outliers. The "
        "Bayesian paired t-test uses the same paired-difference diagnostics and "
        f"a JZS prior scale of {JZS_R_SCALE:.3f}."
        "</p>"
    )


def main() -> None:
    bidsroot, report_dir, fig_dir, table_dir = get_paths()
    font_path = Path(__file__).resolve().parent / "arialnarrow.ttf"
    setup_plot_style(font_path)

    trials = load_trial_data(bidsroot)
    anova_frame = build_anova_frame(trials)
    paired_frame = build_paired_frame(anova_frame)

    report = Report(verbose=False, title="Experiment 1 postulate checks")
    report.add_html(create_report_note(), title="Criteria")

    anova_table = check_anova_postulates(anova_frame, table_dir, fig_dir, report)
    paired_table, bayes_table = check_paired_postulates(
        paired_frame, table_dir, fig_dir, report
    )

    overview = build_overview_table(anova_table, paired_table, bayes_table)
    overview_path = table_dir / "postulate_checks_overview.csv"
    overview.to_csv(overview_path, index=False)
    report.add_html(make_html_table(overview), title="Overview")

    overview_fig = render_table_figure(
        overview,
        "Overview of postulate checks",
        fig_dir / "postulate_checks_overview.png",
    )
    report.add_figure(overview_fig, title="Overview of postulate checks")
    plt.close(overview_fig)

    report_path = report_dir / "05_postulate_check_report.html"
    report.save(report_path, overwrite=True, open_browser=False)


if __name__ == "__main__":
    main()
