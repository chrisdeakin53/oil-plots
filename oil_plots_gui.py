
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog, messagebox

# ------------- Helpers -------------

def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep="\t")
    # Normalize column names from either spelling
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl.startswith("time"):
            col_map[c] = "Time"
        elif cl.startswith("oil tempe"):
            col_map[c] = "Oil Temperature (°C)"
        elif cl.startswith("electronics temp"):
            col_map[c] = "Electronics Temperature (°C)"
        elif cl.startswith("oil condition"):
            col_map[c] = "Oil Condition (TDN)"
    df = df.rename(columns=col_map)
    # Keep only needed columns if available
    needed = ["Time", "Oil Temperature (°C)", "Oil Condition (TDN)"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)
    return df

def kde_1d(vals: np.ndarray, bandwidth: float = None, grid_points: int = 512):
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.array([]), np.array([])
    xmin, xmax = x.min(), x.max()
    if xmax == xmin:
        xmin -= 1.0
        xmax += 1.0
    grid = np.linspace(xmin, xmax, grid_points)
    n = x.size
    std = np.std(x, ddof=1) if n > 1 else 1.0
    if std == 0:
        std = 1.0
    if bandwidth is None:
        bandwidth = 1.06 * std * n ** (-1/5)
        if bandwidth <= 0:
            bandwidth = max(1e-3, 0.1 * std)
    diffs = (grid[:, None] - x[None, :]) / bandwidth
    kern = np.exp(-0.5 * diffs * diffs) / np.sqrt(2 * np.pi)
    dens = kern.mean(axis=1) / bandwidth
    return grid, dens

# ------------- Plots -------------

def plot_timeseries(df: pd.DataFrame, title: str, outpath: str):
    fig, ax1 = plt.subplots(figsize=(10, 6))
    # Explicitly set different colors by user request
    ax1.plot(df["Time"], df["Oil Temperature (°C)"], linewidth=1, label="Oil Temperature (°C)", color="tab:blue")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Oil Temperature (°C)", color="tab:blue")
    ax1.tick_params(axis='y', labelcolor="tab:blue")
    ax1.grid(True, which="both", axis="both", linestyle="--", linewidth=0.5, alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(df["Time"], df["Oil Condition (TDN)"], linewidth=1, label="Oil Condition (TDN)", color="tab:red")
    ax2.set_ylabel("Oil Condition (TDN)", color="tab:red")
    ax2.tick_params(axis='y', labelcolor="tab:red")

    fig.suptitle(title)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_scatter_by_month(df: pd.DataFrame, title: str, outpath: str):
    data = df.dropna(subset=["Oil Temperature (°C)", "Oil Condition (TDN)"]).copy()
    data["mm-yy"] = data["Time"].dt.to_period("M").dt.strftime("%m-%y")

    fig, ax = plt.subplots(figsize=(7, 7))
    for m, g in data.groupby("mm-yy"):
        ax.scatter(g["Oil Temperature (°C)"], g["Oil Condition (TDN)"], s=8, alpha=0.4, label=m)
    ax.set_xlabel("Oil Temperature (°C)")
    ax.set_ylabel("Oil Condition (TDN)")
    ax.set_title(title)
    ax.legend(title="mm-yy", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0, frameon=False)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_kde_by_month(df: pd.DataFrame, column: str, title: str, outpath: str):
    data = df.dropna(subset=[column]).copy()
    data["mm-yy"] = data["Time"].dt.to_period("M").dt.strftime("%m-%y")
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, g in data.groupby("mm-yy"):
        grid, dens = kde_1d(g[column].to_numpy())
        if grid.size == 0:
            continue
        ax.plot(grid, dens, linewidth=1, label=m)
    ax.set_xlabel(column)
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(title="mm-yy", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0, frameon=False)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_zscore_difference(df: pd.DataFrame, title: str, outpath: str, window: int = 1):
    # Standardize to compare different units
    t = df["Oil Temperature (°C)"].astype(float)
    c = df["Oil Condition (TDN)"].astype(float)
    tz = (t - t.mean()) / t.std(ddof=0)
    cz = (c - c.mean()) / c.std(ddof=0)
    diff = tz - cz
    if window and window > 1:
        diff = diff.rolling(window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["Time"], diff, linewidth=1)
    ax.axhline(0.0, linewidth=1)
    ax.set_xlabel("Time")
    ax.set_ylabel("Temp z minus Condition z")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)

# ------------- Main with GUI -------------

def main():
    root = Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select TSV data file",
        filetypes=[("TSV files", "*.tsv"), ("All files", "*.*")]
    )
    if not file_path:
        messagebox.showinfo("No file selected", "No file selected. Exiting.")
        return

    try:
        df = load_data(file_path)
    except Exception as e:
        messagebox.showerror("Error", f"Failed to load file:\n{e}")
        return

    base = os.path.splitext(os.path.basename(file_path))[0]
    out_dir = os.path.dirname(file_path)
    # Titles reference the file name only, per request
    title_ts = f"{base}: Oil Temperature (°C) and Oil Condition (TDN)"
    title_scatter = f"{base}: Scatter of Oil Temperature vs Oil Condition"
    title_kde_t = f"{base}: KDE of Oil Temperature by Month"
    title_kde_c = f"{base}: KDE of Oil Condition by Month"
    title_diff = f"{base}: Difference of standardized Oil Temp and Condition over time"

    out_ts = os.path.join(out_dir, f"{base}_timeseries_temp_condition.png")
    out_scatter = os.path.join(out_dir, f"{base}_scatter_temp_vs_condition_by_month.png")
    out_kde_t = os.path.join(out_dir, f"{base}_kde_oil_temperature_by_month.png")
    out_kde_c = os.path.join(out_dir, f"{base}_kde_oil_condition_by_month.png")
    out_diff = os.path.join(out_dir, f"{base}_difference_temp_vs_condition_zscore.png")

    plot_timeseries(df, title_ts, out_ts)
    plot_scatter_by_month(df, title_scatter, out_scatter)
    plot_kde_by_month(df, "Oil Temperature (°C)", title_kde_t, out_kde_t)
    plot_kde_by_month(df, "Oil Condition (TDN)", title_kde_c, out_kde_c)
    plot_zscore_difference(df, title_diff, out_diff, window=10)

    messagebox.showinfo(
        "Done",
        "Saved plots:\n"
        f"{out_ts}\n"
        f"{out_scatter}\n"
        f"{out_kde_t}\n"
        f"{out_kde_c}\n"
        f"{out_diff}"
    )

if __name__ == "__main__":
    main()
