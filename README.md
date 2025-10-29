# Reservoir Simulation Data Analytics — Sensitivity Analysis

This project provides a realistic SPE-style synthetic dataset and analysis pipeline to identify which reservoir parameters most affect oil recovery.

Contents:
- `spe_style_simulation_data.csv` — Dataset with 800 simulation runs (inputs and outputs).
- `sensitivity_analysis.ipynb` — Jupyter notebook performing EDA, correlation, PCA, Random Forest modeling, and SHAP explanations.
- `app.py` — Streamlit dashboard for interactive exploration.

## How the data was generated
Data is synthetic but patterned after typical SPE case distributions for porosity, permeability, net pay, pressures, and fluid properties. Recovery factor was generated using a physics-informed surrogate with noise and interactions.

## Quick start
1. Create a virtual environment and install requirements from `requirements.txt`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

2. Open `sensitivity_analysis.ipynb` in JupyterLab/Notebook for detailed analysis.

## Notes
- The dataset is synthetic and intended for training/learning and demonstration only.
- For real field analysis use calibrated simulation outputs.

## Time-Series Extension
- Added `spe_style_timeseries.csv` containing 10-year simulated pressure, saturation, and recovery factor evolution per run.
- The notebook section 5 visualizes example production curves.
