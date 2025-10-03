# Oil Plots GUI

This project provides tools to load sensor TSV data and generate plots of oil temperature and oil condition.  
It includes two interfaces:

- **oil_plots_gui.py**: Simple script with a file picker. Generates and saves all plots automatically.  
- **oil_plots_gui_app.py**: Full interactive viewer. Lets you toggle between different plots and use zoom/pan controls.

## Requirements

- Python 3.9+
- pandas
- numpy
- matplotlib
- tkinter (comes with standard Python on most systems)

Install dependencies:

```bash
pip install pandas numpy matplotlib
```

## Usage

### Basic script

```bash
python oil_plots_gui.py
```

- Opens a file dialog to select a `.tsv` data file.
- Saves 5 PNG plots in the same directory as the data file.

### Interactive viewer

```bash
python oil_plots_gui_app.py
```

- Opens a window.
- Click **Open TSV** to choose a dataset.
- Use the dropdown to toggle between plots:
  - Time series: Oil Temperature and Oil Condition
  - Scatter by month
  - KDE of Oil Temperature by month
  - KDE of Oil Condition by month
  - Difference of standardized Temp vs Condition
- Use the toolbar to zoom, pan, and save images.

## Notes

- Column names in the TSV should include `Time`, `Oil Tempearture (°C)` or similar, `Electronics Temperature (°C)`, and `Oil Condition (TDN)`.
- Titles use the file name instead of "Separator".
- The difference plot shows standardized oil temperature minus standardized oil condition, with a rolling mean for readability.
