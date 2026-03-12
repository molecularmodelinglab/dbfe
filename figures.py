"""Consolidated figures for the DBFE paper.

Generates two main figures:
  1. DBFE vs Double Decoupling (OBC2) for both mobley and fragment benchmarks
  2. All models (OBC2 DD, TIP3P DD, OBC2 MM/GBSA, DBFE) vs Experimental for both benchmarks

Usage:
    python figures.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, bootstrap
from direct_abfe.utils import CONFIG, git_path
from direct_abfe.benchmarks import benchmarks
from direct_abfe.dbfe_benchmark import get_dbfe_output_filename
from direct_abfe.yank_benchmark import get_yank_output_filename
from openmm import unit
from openmmtools.constants import kB

# --- Config ---
CONFIG.benchmarks.cache_version = "v4"
OUTPUT_VERSION = "default"
N_PROCS = 4

BAD_COMPLEXES = [
    ("CyclophilinD", "27"),
    ("MCL-1", "15"),
    ("PWWP1", "15"),
    ("MCL-1", "65"),
    ("MCL-1", "60"),
    ("acd", "1-s"),
    ("acd", "6-p"),
    ("acd", "s11-s"),
    ("acd", "s13-s"),
    ("acd", "s16-p"),
    ("bcd", "8-s"),
    ("bcd", "s14-s"),
    ("acd", "6-s"),
    ("acd", "s16-s"),
    ("bcd", "8-p"),
]

key2name = {
    "yank_dF": "Double Decoupling (OBC2)",
    "dG_ABFE": "Double Decoupling (TIP3P)",
    "enthalpy_same_frames": "OBC2 MM/GBSA",
    "dF_BAR": "DBFE",
    "expt_dF": "Experimental",
}

key2bounds = {
    "dF_BAR": ("dF_lower", "dF_upper"),
}

rec2name = {
    "oa": "Octa-Acid (OA)",
    "temoa": "TEMOA",
    "acd": "\u03B1-Cyclodextrin (ACD)",
    "bcd": "\u03B2-Cyclodextrin (BCD)",
    "CyclophilinD": "CypD",
}

# --- Formatting ---

def to_str(x, sigfigs):
    """Convert float to string with given significant figures, no scientific notation."""
    if x == 0.0:
        return "0." + "0" * (sigfigs - 1)
    if x < 0:
        return "-" + to_str(-x, sigfigs)
    import math
    offset = math.ceil(math.log10(abs(x)))
    decimal_places = max(0, sigfigs - offset)
    x = round(x, sigfigs - offset)
    if decimal_places == 0:
        return str(int(x))
    return f"{x:.{decimal_places}f}"

# --- Metrics ---

def correlation(X, Y):
    return np.corrcoef(X, Y)[0, 1]

def compute_metrics(X, Y):
    metrics = {
        "correlation": lambda X, Y: np.corrcoef(X, Y)[0, 1],
        "rmse": lambda X, Y: np.sqrt(np.mean((X - Y) ** 2)),
        "spearman": lambda X, Y: spearmanr(X, Y).correlation,
    }
    ret = {}
    for key, f in metrics.items():
        val = f(X, Y)
        res = bootstrap((X, Y), f, n_resamples=1000, method="percentile", paired=True,
                        random_state=np.random.default_rng(42))
        ret[key] = val
        ret[key + "_low"] = res.confidence_interval.low
        ret[key + "_high"] = res.confidence_interval.high
    return ret

# --- Data loading ---

def boltzmann_weight_dG(dGs, kT):
    dGs = np.array(dGs)
    min_dG = np.min(dGs)
    boltzmann_weights = np.exp(-(dGs - min_dG) / kT)
    return -kT * np.log(np.sum(boltzmann_weights)) + min_dG

def load_benchmark_df(benchmark_id):
    benchmark = benchmarks[benchmark_id]

    try:
        df = pd.read_csv(get_dbfe_output_filename(benchmark_id, OUTPUT_VERSION))
    except FileNotFoundError:
        dfs = []
        for proc_id in range(N_PROCS):
            dfs.append(pd.read_csv(get_dbfe_output_filename(
                benchmark_id, OUTPUT_VERSION, tot_procs=N_PROCS, proc_id=proc_id)))
        df = pd.concat(dfs)

    if benchmark_id == "mobley":
        df = df[df["rec"].isin(["acd", "bcd", "oa", "temoa"])].reset_index(drop=True)
    df["lig"] = df.lig.apply(str)

    expt_dF = []
    for cur_rec, cur_lig in zip(df["rec"], df["lig"]):
        try:
            expt_dF.append(benchmark.get_true_dF(cur_rec, cur_lig))
        except Exception:
            expt_dF.append(np.nan)
    df["expt_dF"] = expt_dF
    df = df[~df["expt_dF"].isna()].reset_index(drop=True)

    # Merge YANK results
    try:
        yank_df = pd.read_csv(get_yank_output_filename(benchmark_id))
    except FileNotFoundError:
        yank_dfs = []
        for proc_id in range(N_PROCS):
            yank_dfs.append(pd.read_csv(get_yank_output_filename(
                benchmark_id, tot_procs=N_PROCS, proc_id=proc_id)))
        yank_df = pd.concat(yank_dfs).reset_index(drop=True)

    yank_df["lig"] = yank_df.lig.apply(str)
    df = df.merge(
        yank_df[["rec", "lig", "dF", "ddF", "complex_max_transition_mat"]].rename(
            columns={"dF": "yank_dF", "ddF": "yank_ddF",
                     "complex_max_transition_mat": "yank_max_transition_mat"}),
        on=["rec", "lig"], how="left")

    # Remove bad complexes
    df = df[~df.apply(lambda x: (x["rec"], x["lig"]) in BAD_COMPLEXES, axis=1)].reset_index(drop=True)

    # Benchmark-specific post-processing
    if benchmark_id == "mobley":
        # Boltzmann-weight multi-pose ligands
        kT_val = (kB * 300 * unit.kelvin).value_in_unit(unit.kilocalories_per_mole)
        rec_lig_rows = {}
        for _, row in df.iterrows():
            lig_id, _ = benchmark.decode_lig_pose(row["lig"])
            rec_lig = (row["rec"], lig_id)
            if rec_lig not in rec_lig_rows:
                rec_lig_rows[rec_lig] = []
            rec_lig_rows[rec_lig].append(row)

        new_rows = []
        for rec_lig, rows in rec_lig_rows.items():
            if len(rows) == 1:
                new_rows.append(rows[0])
            else:
                rows = [r for r in rows if not np.isnan(r["dF_BAR"])]
                if len(rows) == 0:
                    continue
                dGs = np.array([r["dF_BAR"] for r in rows])
                min_index = np.argmin(dGs)
                new_row = rows[min_index].copy()
                new_row["dF_BAR"] = boltzmann_weight_dG(dGs, kT_val)
                yank_dGs = np.array([r["yank_dF"] for r in rows])
                if not np.any(np.isnan(yank_dGs)):
                    new_row["yank_dF"] = boltzmann_weight_dG(yank_dGs, kT_val)
                new_rows.append(new_row)
        df = pd.DataFrame(new_rows).reset_index(drop=True)

        # Explicit solvent ABFE reference
        abfe_df = pd.read_csv(git_path("data/mobley_abfe.csv"))
        abfe_vals, abfe_bounds = [], []
        for cur_rec, cur_lig in zip(df["rec"], df["lig"]):
            base_lig = benchmark.decode_lig_pose(cur_lig)[0]
            match = abfe_df[(abfe_df["rec"] == cur_rec) & (abfe_df["lig"] == base_lig)]
            if len(match) > 0:
                abfe_vals.append(match.iloc[0]["dG_ABFE"])
                abfe_bounds.append(match.iloc[0]["bounds_ABFE"])
            else:
                abfe_vals.append(np.nan)
                abfe_bounds.append(np.nan)
        df["dG_ABFE"] = abfe_vals
        df["bounds_ABFE"] = abfe_bounds
    else:
        # Fragment: load baselines
        baseline_rows = []
        for rec, lig in zip(df["rec"], df["lig"]):
            baseline_rows.append(benchmark.get_baseline_dict(rec, lig))
        baseline_df = pd.DataFrame(baseline_rows)
        for key in baseline_df.keys():
            if key not in df:
                df[key] = baseline_df[key].values

    # Remove rows missing YANK
    df = df[~np.isnan(df.yank_dF)].reset_index(drop=True)

    return df

# --- Plotting ---

def bounds_to_err(df, key, bounds_keys):
    upper = df[bounds_keys[1]]
    lower = df[bounds_keys[0]]
    return df[key] - lower, upper - df[key]

def cor_plot(ax, df, metric_df, key1, key2, title, query=None,
            eq_line=True, xlabel=True, ylabel=True, legend=True):
    name1 = "$\\Delta G$ (kcal/mol)"
    name2 = "$\\Delta G$ (kcal/mol)"

    new_df = df.copy()
    if query is not None:
        new_df = new_df.query(query).reset_index(drop=True)

    X = new_df[key1]
    Y = new_df[key2]

    X_err = None
    Y_err = None
    if key1 in key2bounds:
        X_err = bounds_to_err(new_df, key1, key2bounds[key1])
    if key2 in key2bounds:
        Y_err = bounds_to_err(new_df, key2, key2bounds[key2])

    met_row = metric_df.query(f"x == '{key1}' and y == '{key2}'").iloc[0]
    rmse = met_row["rmse"]
    rmse_low = met_row["rmse_low"]
    rmse_high = met_row["rmse_high"]
    cor = met_row["correlation"]
    cor_low = met_row["correlation_low"]
    cor_high = met_row["correlation_high"]
    spearman = met_row["spearman"]
    spearman_low = met_row["spearman_low"]
    spearman_high = met_row["spearman_high"]

    txt = (f"RMSE = {rmse:.2f} [{rmse_low:.2f}, {rmse_high:.2f}]\n"
           f"$r$ = {cor:.2f} [{cor_low:.2f}, {cor_high:.2f}]\n"
           f"$\\rho$ = {spearman:.2f} [{spearman_low:.2f}, {spearman_high:.2f}]")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, fontsize=6, verticalalignment='top')

    if title:
        ax.set_title(title, fontsize=10)
    if xlabel:
        ax.set_xlabel(name1, fontsize=8)
    if ylabel:
        ax.set_ylabel(name2, fontsize=8)

    for rec in new_df.rec.unique():
        mask = np.argwhere(new_df.rec == rec).flatten()
        x_err = None if X_err is None else (X_err[0].iloc[mask], X_err[1].iloc[mask])
        y_err = None if Y_err is None else (Y_err[0].iloc[mask], Y_err[1].iloc[mask])
        label = rec2name.get(rec, rec)
        ax.errorbar(X.iloc[mask], Y.iloc[mask], xerr=x_err, yerr=y_err,
                    fmt='o', label=label, markersize=3, elinewidth=1)

    if legend:
        ax.legend(fontsize='6', loc='lower right')

    if eq_line:
        min_val = min(X.min(), Y.min())
        max_val = max(X.max(), Y.max())
        ax.plot([min_val, max_val], [min_val, max_val], color='grey', linestyle='--')
        buf = 1
        ax.set_xlim(min_val - buf, max_val + buf)
        ax.set_ylim(min_val - buf, max_val + buf)

    ax.tick_params(axis='both', which='major', labelsize=8)
    ax.tick_params(axis='both', which='minor', labelsize=6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def compute_all_metrics(df, Q, models):
    new_df = df.query(Q).reset_index(drop=True)
    rows = []
    for y_key in models:
        if y_key not in new_df.columns:
            continue
        sub = new_df[["expt_dF", y_key]].dropna()
        if len(sub) == 0:
            continue
        row = {"x": "expt_dF", "y": y_key}
        row.update(compute_metrics(sub["expt_dF"].values, sub[y_key].values))
        rows.append(row)
    # DBFE vs DD
    sub = new_df[["yank_dF", "dF_BAR"]].dropna()
    if len(sub) > 0:
        row = {"x": "yank_dF", "y": "dF_BAR"}
        row.update(compute_metrics(sub["yank_dF"].values, sub["dF_BAR"].values))
        rows.append(row)
    return pd.DataFrame(rows)

# --- Main ---

def make_figures():
    Q = "not dF_BAR.isnull() and not expt_dF.isnull()"
    models = ["dF_BAR", "yank_dF", "dG_ABFE", "enthalpy_same_frames", "dG_MMGBSA"]

    benchmark_names = {"mobley": "SAMPL (Host-Guest)", "fragment": "Fragment (Protein-Ligand)"}

    # Load data
    data = {}
    for bid in ["mobley", "fragment"]:
        print(f"Loading {bid}...")
        df = load_benchmark_df(bid)
        print(f"  {len(df)} complexes")
        metric_df = compute_all_metrics(df, Q, models)
        data[bid] = (df, metric_df)

    # --- Figure 1: DBFE vs Double Decoupling ---
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    for i, bid in enumerate(["mobley", "fragment"]):
        df, metric_df = data[bid]
        cor_plot(axes[i], df, metric_df, "yank_dF", "dF_BAR",
                 benchmark_names[bid], query=Q,
                 legend=(i == 1))
    fig.tight_layout()
    outpath = git_path("output/dbfe_vs_dd.pdf")
    fig.savefig(outpath, bbox_inches='tight')
    print(f"Saved {outpath}")

    # --- Figure 2+3: Per-benchmark 2x2 grids of all models vs Experimental ---
    model_configs = [
        ("dF_BAR", "DBFE"),
        ("yank_dF", "DD (OBC2)"),
        ("dG_ABFE", "DD (TIP3P)"),
        ("enthalpy_same_frames", "OBC2 MM/GBSA"),
    ]

    for bid in ["mobley", "fragment"]:
        df, metric_df = data[bid]
        fig, axes = plt.subplots(2, 2, figsize=(7, 6))

        for model_idx, (model_key, model_name) in enumerate(model_configs):
            row = model_idx // 2
            col = model_idx % 2
            ax = axes[row][col]

            if model_key not in df.columns or df[model_key].isna().all():
                ax.text(0.5, 0.5, "N/A", transform=ax.transAxes,
                        ha='center', va='center', fontsize=12)
                ax.set_title(model_name, fontsize=10)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                continue

            cor_plot(ax, df, metric_df, "expt_dF", model_key, model_name,
                     query=Q, eq_line=False,
                     xlabel=(row == 1),
                     ylabel=(col == 0),
                     legend=(row == 0 and col == 0))

        fig.tight_layout()
        outpath = git_path(f"output/{bid}_all_models_vs_expt.pdf")
        fig.savefig(outpath, bbox_inches='tight')
        print(f"Saved {outpath}")

    plt.close('all')

    # --- LaTeX tables ---
    print()
    print_latex_tables(data, Q)


def print_latex_tables(data, Q):
    """Print LaTeX tables matching the paper format."""

    table_models = {
        "mobley": [
            ("yank_dF", "DD (OBC2)"),
            ("dG_ABFE", "DD (TIP3P)"),
            ("enthalpy_same_frames", "OBC2 MM/GBSA"),
            ("dF_BAR", "\\textbf{DBFE}"),
        ],
        "fragment": [
            ("yank_dF", "DD (OBC2)"),
            ("dG_ABFE", "DD (TIP3P)"),
            ("enthalpy_same_frames", "OBC2 MM/GBSA"),
            ("dF_BAR", "\\textbf{DBFE}"),
        ],
    }

    table_captions = {
        "mobley": "Comparison of methods on the host-guest benchmark ({n} complexes). 95\\% confidence intervals shown in brackets.",
        "fragment": "Comparison of methods on the protein-ligand benchmark ({n} complexes). 95\\% confidence intervals shown in brackets.",
    }

    table_labels = {
        "mobley": "tab:mobley_models",
        "fragment": "tab:fragment_models",
    }

    for bid in ["mobley", "fragment"]:
        df, metric_df = data[bid]
        n = len(df.query(Q))
        models = table_models[bid]

        print(f"% --- {bid} table ---")
        print("\\begin{table}[hbt]")
        print("\\centering")
        print(f"\\caption{{{table_captions[bid].format(n=n)}}}")
        print(f"\\label{{{table_labels[bid]}}}")
        print("\\begin{tabular}{llll}")
        print("\\toprule")
        print("Model & RMSE (kcal/mol) & Pearson $r$ & Spearman $\\rho$ \\\\")
        print("\\midrule")

        for i, (model_key, model_name) in enumerate(models):
            # Print midrule before DBFE
            if model_key == "dF_BAR" and i > 0:
                print("\\midrule")

            met_rows = metric_df.query(f"x == 'expt_dF' and y == '{model_key}'")
            if len(met_rows) == 0:
                print(f"{model_name} & N/A & N/A & N/A \\\\")
                continue
            met_row = met_rows.iloc[0]

            rmse_fmt = f"{to_str(met_row['rmse'], 2)} [{to_str(met_row['rmse_low'], 2)}, {to_str(met_row['rmse_high'], 2)}]"
            cor_fmt = f"{to_str(met_row['correlation'], 2)} [{to_str(met_row['correlation_low'], 2)}, {to_str(met_row['correlation_high'], 2)}]"
            spearman_fmt = f"{to_str(met_row['spearman'], 2)} [{to_str(met_row['spearman_low'], 2)}, {to_str(met_row['spearman_high'], 2)}]"

            print(f"{model_name} & {rmse_fmt} & {cor_fmt} & {spearman_fmt} \\\\")

        print("\\bottomrule")
        print("\\end{tabular}")
        print("\\end{table}")
        print()


if __name__ == "__main__":
    make_figures()
