# Analysis Project

This workspace is set up for data analysis work.

## Structure

- `data/` - put raw and processed data files here
- `notebooks/` - Jupyter notebooks for analysis and exploration
- `src/` - Python scripts and reusable code
- `requirements.txt` - Python dependencies for the project
- `.gitignore` - ignores generated files and local data

## Getting started

1. Create a Python virtual environment:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the root analysis script from the project folder:
   ```bash
   python analysis.py
   ```
4. Run the visualization script to create charts and saved result images:
   ```bash
   python visualizations.py
   ```
5. Open the `results/` folder to review:
   - `merged_daily_analysis.csv`
   - `daily_trading.csv`
   - `direction_performance.csv`
   - `coin_performance.csv`
   - `analysis_summary.txt`
   - generated chart images
6. If your dataset is in Downloads, the script will copy `historical_data.csv` into `data/` automatically.
7. You can also open `notebooks/analysis.ipynb` and run the first cell.
