
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

PLOT_OPTIONS = [
    "Time series: Oil Temp and Oil Condition",
    "Scatter by month",
    "KDE of Oil Temperature by month",
    "KDE of Oil Condition by month",
    "Difference plot: standardized Temp minus Condition",
]

def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep="\t")
    # Normalize likely column names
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

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Oil plots viewer")
        self.geometry("1100x750")
        self.df = None
        self.file_path = None

        # Top controls
        top = ttk.Frame(self, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        self.open_btn = ttk.Button(top, text="Open TSV", command=self.open_file)
        self.open_btn.pack(side=tk.LEFT)

        ttk.Label(top, text="Plot").pack(side=tk.LEFT, padx=(12, 4))
        self.plot_var = tk.StringVar(value=PLOT_OPTIONS[0])
        self.plot_menu = ttk.Combobox(top, textvariable=self.plot_var, values=PLOT_OPTIONS, state="readonly", width=45)
        self.plot_menu.pack(side=tk.LEFT)
        self.plot_menu.bind("<<ComboboxSelected>>", lambda e: self.redraw())

        self.save_btn = ttk.Button(top, text="Save image", command=self.save_current_plot)
        self.save_btn.pack(side=tk.LEFT, padx=(12, 0))

        # Figure area
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Toolbar for zoom and pan
        toolbar_frame = ttk.Frame(self)
        toolbar_frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()

        # Status
        self.status = tk.StringVar(value="Open a TSV file")
        ttk.Label(self, textvariable=self.status, anchor="w", padding=6).pack(side=tk.BOTTOM, fill=tk.X)

    def open_file(self):
        path = filedialog.askopenfilename(title="Select TSV data file", filetypes=[("TSV files", "*.tsv"), ("All files", "*.*")])
        if not path:
            return
        try:
            df = load_data(path)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load file:\n{e}")
            return
        self.df = df
        self.file_path = path
        self.status.set(f"Loaded {os.path.basename(path)} with {len(df)} rows")
        self.redraw()

    def redraw(self):
        self.ax.clear()
        if self.df is None:
            self.ax.text(0.5, 0.5, "No file loaded", ha="center", va="center", transform=self.ax.transAxes)
            self.canvas.draw()
            return
        base = os.path.splitext(os.path.basename(self.file_path))[0]
        choice = self.plot_var.get()

        if choice == PLOT_OPTIONS[0]:
            self.plot_timeseries(base)
        elif choice == PLOT_OPTIONS[1]:
            self.plot_scatter_by_month(base)
        elif choice == PLOT_OPTIONS[2]:
            self.plot_kde_by_month("Oil Temperature (°C)", base)
        elif choice == PLOT_OPTIONS[3]:
            self.plot_kde_by_month("Oil Condition (TDN)", base)
        elif choice == PLOT_OPTIONS[4]:
            self.plot_difference(base)

        self.fig.tight_layout()
        self.canvas.draw()

    def plot_timeseries(self, base):
        ax1 = self.ax
        ax2 = ax1.twinx()
        ax1.plot(self.df["Time"], self.df["Oil Temperature (°C)"], linewidth=1, label="Oil Temperature (°C)", color="tab:blue")
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Oil Temperature (°C)", color="tab:blue")
        ax1.tick_params(axis='y', labelcolor="tab:blue")
        ax1.grid(True, which="both", axis="both", linestyle="--", linewidth=0.5, alpha=0.5)
        ax2.plot(self.df["Time"], self.df["Oil Condition (TDN)"], linewidth=1, label="Oil Condition (TDN)", color="tab:red")
        ax2.set_ylabel("Oil Condition (TDN)", color="tab:red")
        ax2.tick_params(axis='y', labelcolor="tab:red")
        self.fig.suptitle(f"{base}: Oil Temperature (°C) and Oil Condition (TDN)")
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False)

    def plot_scatter_by_month(self, base):
        data = self.df.dropna(subset=["Oil Temperature (°C)", "Oil Condition (TDN)"]).copy()
        data["mm-yy"] = data["Time"].dt.to_period("M").dt.strftime("%m-%y")
        for m, g in data.groupby("mm-yy"):
            self.ax.scatter(g["Oil Temperature (°C)"], g["Oil Condition (TDN)"], s=8, alpha=0.4, label=m)
        self.ax.set_xlabel("Oil Temperature (°C)")
        self.ax.set_ylabel("Oil Condition (TDN)")
        self.ax.set_title(f"{base}: Scatter of Oil Temperature vs Oil Condition")
        self.ax.legend(title="mm-yy", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0, frameon=False)
        self.ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    def plot_kde_by_month(self, column, base):
        data = self.df.dropna(subset=[column]).copy()
        data["mm-yy"] = data["Time"].dt.to_period("M").dt.strftime("%m-%y")
        for m, g in data.groupby("mm-yy"):
            grid, dens = kde_1d(g[column].to_numpy())
            if grid.size == 0:
                continue
            self.ax.plot(grid, dens, linewidth=1, label=m)
        self.ax.set_xlabel(column)
        self.ax.set_ylabel("Density")
        self.ax.set_title(f"{base}: KDE of {column} by Month")
        self.ax.legend(title="mm-yy", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0, frameon=False)
        self.ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    def plot_difference(self, base, window=10):
        t = self.df["Oil Temperature (°C)"].astype(float)
        c = self.df["Oil Condition (TDN)"].astype(float)
        tz = (t - t.mean()) / t.std(ddof=0)
        cz = (c - c.mean()) / c.std(ddof=0)
        diff = tz - cz
        if window and window > 1:
            diff = diff.rolling(window, min_periods=1).mean()
        self.ax.plot(self.df["Time"], diff, linewidth=1)
        self.ax.axhline(0.0, linewidth=1)
        self.ax.set_xlabel("Time")
        self.ax.set_ylabel("Temp z minus Condition z")
        self.ax.set_title(f"{base}: Difference of standardized Oil Temp and Condition over time")
        self.ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    def save_current_plot(self):
        if self.df is None or self.file_path is None:
            messagebox.showinfo("No plot", "Load a file first")
            return
        base = os.path.splitext(os.path.basename(self.file_path))[0]
        suffix = self.plot_var.get().lower().replace(" ", "_").replace(":", "")
        out = filedialog.asksaveasfilename(
            title="Save image",
            defaultextension=".png",
            initialfile=f"{base}_{suffix}.png",
            filetypes=[("PNG image", "*.png")]
        )
        if not out:
            return
        self.fig.savefig(out, dpi=150, bbox_inches="tight")
        self.status.set(f"Saved {out}")

if __name__ == "__main__":
    App().mainloop()
