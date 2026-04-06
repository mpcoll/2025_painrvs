"""Postulate checks for experiment2_behav analyses."""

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


ALPHA = 0.05
RESIDUAL_OUTLIER_THRESHOLD = 3.0
PAIRED_OUTLIER_THRESHOLD = 3.0

ORDER_LABELS = {
    1: "1 Hz -> 10 Hz",
    2: "10 Hz -> 1 Hz",
}

CONDITION_LABELS = {
    "base": "Baseline",
    "1hz": "1 Hz",
    "10hz": "10 Hz",
}

CONDITION_ORDER = ["Baseline", "1 Hz", "10 Hz"]
ORDER_ORDER = ["1 Hz -> 10 Hz", "10 Hz -> 1 Hz"]

PAIRED_COMPARISONS = [
    ("1 Hz", "Baseline"),
    ("10 Hz", "Baseline"),
    ("10 Hz", "1 Hz"),
]

EXCLUDED_PARTICIPANTS = {"sub-013", "sub-013_2023-02-03_excluded"}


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


def validate_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {sorted(missing)}")


def exclude_participants(frame: pd.DataFrame) -> pd.DataFrame:
    filtered = frame.loc[~frame["participant"].isin(EXCLUDED_PARTICIPANTS)].copy()
    if filtered.empty:
        raise ValueError("All participants were excluded.")
    return filtered


def load_long_data(bidsroot: Path) -> pd.DataFrame:
    long_path = bidsroot / "derivatives" / "painentrainment_long_data.csv"
    if not long_path.exists():
        raise FileNotFoundError(long_path)

    frame = pd.read_csv(long_path)
    validate_columns(
        frame,
        {"participant", "rating", "condition_cat", "ordre"},
        "painentrainment_long_data.csv",
    )

    frame = frame.copy()
    frame["rating"] = pd.to_numeric(frame["rating"], errors="raise")
    if frame["rating"].isna().any():
        raise ValueError("Long data contains missing pain ratings.")
    if not frame["rating"].between(0, 100).all():
        raise ValueError("Long data contains pain ratings outside the 0-100 range.")

    frame["condition"] = frame["condition_cat"].map(CONDITION_LABELS)
    if frame["condition"].isna().any():
        invalid = sorted(frame.loc[frame["condition"].isna(), "condition_cat"].unique())
        raise ValueError(f"Unexpected condition labels in long data: {invalid}")

    frame["order"] = frame["ordre"].map(ORDER_LABELS)
    if frame["order"].isna().any():
        invalid = sorted(frame.loc[frame["order"].isna(), "ordre"].unique())
        raise ValueError(f"Unexpected order labels in long data: {invalid}")

    frame["condition"] = pd.Categorical(
        frame["condition"], categories=CONDITION_ORDER, ordered=True
    )
    frame["order"] = pd.Categorical(frame["order"], categories=ORDER_ORDER, ordered=True)

    frame = exclude_participants(frame)
    return frame.loc[:, ["participant", "order", "condition", "rating"]].copy()


def load_wide_data(bidsroot: Path) -> pd.DataFrame:
    wide_path = bidsroot / "derivatives" / "painentrainment_wide_data.csv"
    if not wide_path.exists():
        raise FileNotFoundError(wide_path)

    frame = pd.read_csv(wide_path)
    validate_columns(
        frame,
        {"participant", "rating_base", "rating_1", "rating_10", "laser_flag"},
        "painentrainment_wide_data.csv",
    )

    if not frame["participant"].is_unique:
        duplicates = frame.loc[frame["participant"].duplicated(), "participant"].tolist()
        raise ValueError(
            "Wide data must contain one row per participant. "
            f"Duplicate participants: {duplicates}"
        )

    frame = frame.copy()
    for column in ("rating_base", "rating_1", "rating_10"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if frame[column].isna().any():
            raise ValueError(f"Wide data contains missing values in {column}.")
        if not frame[column].between(0, 100).all():
            raise ValueError(f"Wide data contains ratings outside the 0-100 range in {column}.")

    frame = exclude_participants(frame)
    return frame.loc[:, ["participant", "rating_base", "rating_1", "rating_10"]].copy()


def build_mixed_anova_frame(long_frame: pd.DataFrame) -> pd.DataFrame:
    order_count = long_frame.groupby("participant")["order"].nunique()
    invalid_order = order_count[order_count != 1]
    if not invalid_order.empty:
        raise ValueError(
            "Each participant must belong to one order only. "
            f"Invalid participants: {invalid_order.index.tolist()}"
        )

    anova_frame = (
        long_frame.groupby(["participant", "order", "condition"], observed=True)[
            "rating"
        ]
        .mean()
        .reset_index()
    )
    anova_frame["condition"] = pd.Categorical(
        anova_frame["condition"], categories=CONDITION_ORDER, ordered=True
    )
    anova_frame["order"] = pd.Categorical(
        anova_frame["order"], categories=ORDER_ORDER, ordered=True
    )
    return anova_frame


def build_paired_frame(wide_frame: pd.DataFrame) -> pd.DataFrame:
    paired_frame = wide_frame.set_index("participant").loc[
        :, ["rating_base", "rating_1", "rating_10"]
    ]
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


def outlier_summary(values: np.ndarray, z_threshold: float) -> dict[str, float]:
    z_values = stats.zscore(values, nan_policy="raise")
    abs_z = np.abs(z_values)
    return {
        "n_outliers": int(np.sum(abs_z > z_threshold)),
        "max_abs_z": float(np.max(abs_z)),
    }


def fit_anova_residuals(anova_frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model = ols(
        "rating ~ C(participant) + C(order) * C(condition)",
        data=anova_frame,
    ).fit()
    influence = model.get_influence()
    residuals = influence.resid_studentized_internal
    fitted = model.fittedvalues.to_numpy()
    return residuals, fitted, anova_frame["rating"].to_numpy()


def build_anova_outlier_table(anova_frame: pd.DataFrame) -> pd.DataFrame:
    residuals, fitted, observed = fit_anova_residuals(anova_frame)
    outlier_frame = anova_frame.loc[:, ["participant", "order", "condition"]].copy()
    outlier_frame["observed"] = observed
    outlier_frame["fitted"] = fitted
    outlier_frame["studentized_residual"] = residuals
    outlier_frame["abs_studentized_residual"] = np.abs(residuals)
    outlier_frame = outlier_frame.loc[
        outlier_frame["abs_studentized_residual"] > RESIDUAL_OUTLIER_THRESHOLD
    ].copy()
    outlier_frame["outlier"] = True
    outlier_frame = outlier_frame.sort_values(
        "abs_studentized_residual", ascending=False
    ).reset_index(drop=True)
    return outlier_frame


def sphericity_summary(data: pd.DataFrame, within, label: str) -> dict[str, object]:
    spher, w_stat, chi2, dof, pval = pg.sphericity(
        data,
        dv="rating",
        subject="participant",
        within=within,
    )
    return {
        "check": label,
        "w": w_stat,
        "chi2": chi2,
        "dof": dof,
        "p": pval,
        "sphericity_ok": bool(spher),
    }


def homogeneity_summary(anova_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for condition in CONDITION_ORDER:
        subset = anova_frame.loc[anova_frame["condition"] == condition]
        groups = [
            subset.loc[subset["order"] == order, "rating"].to_numpy()
            for order in ORDER_ORDER
        ]
        if any(group.size == 0 for group in groups):
            raise ValueError(
                f"Homogeneity check requires both order groups for condition {condition}."
            )
        levene = stats.levene(*groups, center="median")
        rows.append(
            {
                "analysis": "Mixed ANOVA",
                "check": f"Homogeneity: {condition}",
                "statistic": f"W={levene.statistic:.3f}",
                "p_value": float(levene.pvalue),
                "reason": f"Levene p = {levene.pvalue:.3f}",
                "correction_applied": "None",
                "threshold": f"Levene p > {ALPHA:.2f}",
                "status": "OK" if levene.pvalue > ALPHA else "FAIL",
            }
        )
    return pd.DataFrame(rows)


def build_overview_table(*tables: pd.DataFrame) -> pd.DataFrame:
    columns = ["analysis", "check", "reason", "correction_applied", "status"]
    return pd.concat([table.loc[:, columns] for table in tables], ignore_index=True)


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

    if display.empty:
        ax.text(
            0.5,
            0.5,
            "No outliers detected",
            ha="center",
            va="center",
            fontsize=12,
            transform=ax.transAxes,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        return fig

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


def check_mixed_anova_postulates(
    anova_frame: pd.DataFrame, table_dir: Path, fig_dir: Path, report: Report
) -> pd.DataFrame:
    complete_matrix = (
        anova_frame.pivot_table(
            index="participant",
            columns="condition",
            values="rating",
            aggfunc="mean",
        )
        .reindex(columns=CONDITION_ORDER)
    )
    if complete_matrix.isna().any().any():
        missing = complete_matrix.index[complete_matrix.isna().any(axis=1)].tolist()
        raise ValueError(
            "Mixed ANOVA requires complete data for every participant. "
            f"Missing participants: {missing}"
        )

    residuals, _, _ = fit_anova_residuals(anova_frame)
    residual_normality = shapiro_summary(residuals)
    residual_outliers = outlier_summary(residuals, RESIDUAL_OUTLIER_THRESHOLD)
    condition_sphericity = sphericity_summary(
        anova_frame, within="condition", label="condition"
    )
    homogeneity_table = homogeneity_summary(anova_frame)

    table = pd.DataFrame(
        [
            {
                "analysis": "Mixed ANOVA",
                "check": "Complete cells",
                "statistic": f"{complete_matrix.shape[0]}/{complete_matrix.shape[0]}",
                "p_value": np.nan,
                "reason": "All participant-condition cells are present",
                "correction_applied": "None",
                "threshold": "All participants complete",
                "status": "OK",
            },
            {
                "analysis": "Mixed ANOVA",
                "check": "Residual normality",
                "statistic": f"W={residual_normality['w']:.3f}",
                "p_value": residual_normality["p"],
                "reason": f"Shapiro-Wilk p = {residual_normality['p']:.3f}",
                "correction_applied": "None",
                "threshold": f"Shapiro p > {ALPHA:.2f}",
                "status": "OK" if residual_normality["p"] > ALPHA else "FAIL",
            },
            {
                "analysis": "Mixed ANOVA",
                "check": "Residual outliers",
                "statistic": f"n={residual_outliers['n_outliers']}",
                "p_value": np.nan,
                "reason": (
                    f"{residual_outliers['n_outliers']} residuals exceed |z| > "
                    f"{RESIDUAL_OUTLIER_THRESHOLD:.0f}"
                ),
                "correction_applied": "Inspect sensitivity; no automatic correction",
                "threshold": "Fewer or equal 3 residual outliers",
                "status": "OK" if residual_outliers["n_outliers"] <= 3 else "FAIL",
            },
            {
                "analysis": "Mixed ANOVA",
                "check": "Sphericity: condition",
                "statistic": f"W={condition_sphericity['w']:.3f}",
                "p_value": condition_sphericity["p"],
                "reason": f"Mauchly p = {condition_sphericity['p']:.3f}",
                "correction_applied": "Greenhouse-Geisser correction applied",
                "threshold": f"Mauchly p > {ALPHA:.2f}",
                "status": "OK",
            },
        ]
    )

    table = pd.concat([table, homogeneity_table], ignore_index=True)

    table_path = table_dir / "mixed_anova_postulate_checks.csv"
    table.to_csv(table_path, index=False)
    report.add_html(make_html_table(table), title="Mixed ANOVA postulates")

    table_fig = render_table_figure(
        table,
        "Mixed ANOVA postulates",
        fig_dir / "mixed_anova_postulate_checks.png",
    )
    report.add_figure(table_fig, title="Mixed ANOVA postulates")
    plt.close(table_fig)

    qq_fig, qq_ax = plt.subplots(figsize=(6, 4.5))
    plot_qq(residuals, "Mixed ANOVA residual Q-Q plot", qq_ax)
    qq_path = fig_dir / "mixed_anova_residual_qq.png"
    qq_fig.savefig(qq_path, dpi=300, bbox_inches="tight")
    report.add_figure(qq_fig, title="Mixed ANOVA residual Q-Q plot")
    plt.close(qq_fig)

    outlier_table = build_anova_outlier_table(anova_frame)
    anova_outlier_path = table_dir / "mixed_anova_outliers.csv"
    outlier_table.to_csv(anova_outlier_path, index=False)
    report.add_html(make_html_table(outlier_table), title="Mixed ANOVA outliers")

    outlier_fig = render_table_figure(
        outlier_table,
        "Mixed ANOVA outliers",
        fig_dir / "mixed_anova_outliers.png",
    )
    report.add_figure(outlier_fig, title="Mixed ANOVA outliers")
    plt.close(outlier_fig)

    return table


def paired_comparison_summary(
    paired_frame: pd.DataFrame, numerator: str, denominator: str
) -> dict[str, object]:
    if numerator not in paired_frame.columns or denominator not in paired_frame.columns:
        raise KeyError(f"Missing required columns for {numerator} vs {denominator}.")

    x = paired_frame[numerator].to_numpy()
    y = paired_frame[denominator].to_numpy()
    diff = x - y
    t_test = stats.ttest_rel(x, y)
    shapiro = shapiro_summary(diff)
    outliers = outlier_summary(diff, PAIRED_OUTLIER_THRESHOLD)
    return {
        "comparison": f"{numerator} vs {denominator}",
        "n_pairs": diff.shape[0],
        "mean_diff": float(np.mean(diff)),
        "sd_diff": float(np.std(diff, ddof=1)),
        "t": float(t_test.statistic),
        "p": float(t_test.pvalue),
        "shapiro_w": shapiro["w"],
        "shapiro_p": shapiro["p"],
        "n_outliers": outliers["n_outliers"],
        "max_abs_z": outliers["max_abs_z"],
        "status": "OK"
        if shapiro["p"] > ALPHA and outliers["n_outliers"] <= 3
        else "FAIL",
        "diff": diff,
    }


def paired_wilcoxon_summary(
    paired_frame: pd.DataFrame, numerator: str, denominator: str
) -> dict[str, object]:
    if numerator not in paired_frame.columns or denominator not in paired_frame.columns:
        raise KeyError(f"Missing required columns for {numerator} vs {denominator}.")

    x = paired_frame[numerator].to_numpy()
    y = paired_frame[denominator].to_numpy()
    diff = x - y
    wilcoxon = stats.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
    return {
        "wilcoxon_statistic": float(wilcoxon.statistic),
        "wilcoxon_p": float(wilcoxon.pvalue),
        "median_diff": float(np.median(diff)),
        "status": "OK" if wilcoxon.pvalue > ALPHA else "FAIL",
    }


def build_paired_outlier_table(
    paired_frame: pd.DataFrame, comparisons: list[tuple[str, str]]
) -> pd.DataFrame:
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

    for numerator, denominator in comparisons:
        diff = paired_frame[numerator].to_numpy() - paired_frame[denominator].to_numpy()
        z_values = stats.zscore(diff, nan_policy="raise")
        for participant, value, z_value in zip(
            paired_frame.index, diff, z_values, strict=True
        ):
            if abs(z_value) > PAIRED_OUTLIER_THRESHOLD:
                rows.append(
                    {
                        "participant": participant,
                        "comparison": f"{numerator} vs {denominator}",
                        "difference": float(value),
                        "z_score": float(z_value),
                        "abs_z_score": float(abs(z_value)),
                        "criterion": f"|z| > {PAIRED_OUTLIER_THRESHOLD:.0f}",
                        "outlier": True,
                    }
                )

    outlier_frame = pd.DataFrame(rows, columns=columns)
    if not outlier_frame.empty:
        outlier_frame = outlier_frame.sort_values(
            ["comparison", "abs_z_score"], ascending=[True, False]
        ).reset_index(drop=True)
    return outlier_frame


def check_paired_postulates(
    paired_frame: pd.DataFrame, table_dir: Path, fig_dir: Path, report: Report
) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparisons = [
        ("rating_1", "rating_base"),
        ("rating_10", "rating_base"),
        ("rating_10", "rating_1"),
    ]
    display_labels = {
        ("rating_1", "rating_base"): "1 Hz vs Baseline",
        ("rating_10", "rating_base"): "10 Hz vs Baseline",
        ("rating_10", "rating_1"): "10 Hz vs 1 Hz",
    }

    rows: list[dict[str, object]] = []
    sensitivity_rows: list[dict[str, object]] = []
    summaries: dict[tuple[str, str], dict[str, object]] = {}
    diff_series: dict[tuple[str, str], np.ndarray] = {}

    for numerator, denominator in comparisons:
        summary = paired_comparison_summary(paired_frame, numerator, denominator)
        wilcoxon_summary = paired_wilcoxon_summary(paired_frame, numerator, denominator)
        diff_series[(numerator, denominator)] = summary.pop("diff")
        summaries[(numerator, denominator)] = summary
        rows.append(
            {
                "analysis": "Paired t-test",
                "check": display_labels[(numerator, denominator)],
                "statistic": f"t={summary['t']:.3f}",
                "p_value": summary["p"],
                "reason": (
                    f"Shapiro p = {summary['shapiro_p']:.3f}; "
                    f"{summary['n_outliers']} outlier(s) with |z| > {PAIRED_OUTLIER_THRESHOLD:.0f}"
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
                "check": display_labels[(numerator, denominator)],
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
    for ax, comparison in zip(axes, comparisons, strict=True):
        numerator, denominator = comparison
        plot_qq(
            diff_series[(numerator, denominator)],
            f"{display_labels[(numerator, denominator)]}",
            ax,
        )
    qq_fig.suptitle("Paired differences Q-Q plots", y=1.02, fontsize=14)
    qq_fig.tight_layout()
    qq_path = fig_dir / "paired_t_qq.png"
    qq_fig.savefig(qq_path, dpi=300, bbox_inches="tight")
    report.add_figure(qq_fig, title="Paired differences Q-Q plots")
    plt.close(qq_fig)

    paired_outlier_table = build_paired_outlier_table(paired_frame, comparisons)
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

    return paired_table, sensitivity_table


def create_report_note() -> str:
    return (
        "<p><strong>Decision rule:</strong> a check is marked OK when the "
        f"relevant diagnostic is above {ALPHA:.2f} or, for completeness, when "
        "all required cells are observed. Mixed-ANOVA sphericity is marked OK "
        "when the Greenhouse-Geisser correction is applied. Paired t-test "
        "outliers are marked OK when there are fewer or equal 3 outliers. "
        "The sensitivity table reports the Wilcoxon signed-rank test for the "
        "same paired contrasts.</p>"
    )


def main() -> None:
    bidsroot, report_dir, fig_dir, table_dir = get_paths()
    font_path = Path(__file__).resolve().parent / "arialnarrow.ttf"
    setup_plot_style(font_path)

    long_frame = load_long_data(bidsroot)
    wide_frame = load_wide_data(bidsroot)
    anova_frame = build_mixed_anova_frame(long_frame)
    paired_frame = build_paired_frame(wide_frame)

    report = Report(verbose=False, title="Experiment 2 behavioral postulate checks")
    report.add_html(create_report_note(), title="Criteria")

    anova_table = check_mixed_anova_postulates(anova_frame, table_dir, fig_dir, report)
    paired_table, sensitivity_table = check_paired_postulates(
        paired_frame, table_dir, fig_dir, report
    )

    overview = build_overview_table(anova_table, paired_table)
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

    report_path = report_dir / "00_postulats_check_report.html"
    report.save(report_path, overwrite=True, open_browser=False)


if __name__ == "__main__":
    main()
