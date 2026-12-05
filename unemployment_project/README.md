# U.S. Unemployment Forecasting by Age Group

## ECON 5371 – Time Series Analysis

### Project Overview
This project analyzes and forecasts U.S. unemployment rates for four age groups: 16–19, 20–24, 25–34, and 55 years and older.

Monthly unemployment data from the Federal Reserve Economic Data (FRED) database are analyzed using ARIMA time series models.

The project examines historical unemployment trends, tests for stationarity, compares ARIMA models, evaluates forecasting accuracy, and produces 12-month unemployment forecasts.

## Data Sources
Source: Federal Reserve Economic Data (FRED), using U.S. Bureau of Labor Statistics data.

- Ages 16–19: LNS14000012
- Ages 20–24: LNS14000036
- Ages 25–34: LNS14000089
- Ages 55+: LNS14024230

The analysis focuses on monthly unemployment data from 2000 through August 2026.

## Methods
The analysis uses:
- Summary statistics and time series plots
- ADF and KPSS stationarity tests
- ACF and PACF plots
- ARIMA model estimation and AIC comparison
- Forecast evaluation using MAE and RMSE
- Ljung–Box tests
- Twelve-month unemployment forecasts

## Selected ARIMA Models

| Age Group | ARIMA Model | AIC |
|---|---|---|
| 16–19 | (2,1,2) | 1130.106 |
| 20–24 | (1,1,1) | 997.013 |
| 25–34 | (0,1,1) | 650.958 |
| 55+ | (1,1,1) | 625.658 |

## Project Files
- `data/Raw/`: Original unemployment datasets
- `data/clean/`: Cleaned unemployment dataset
- `code/`: Python analysis notebook
- `output/`: Forecast tables, model results, and graphs
- `Paper/`: Final research paper
- `Dashboard/`: Dashboard files

## How to Run the Analysis
1. Install Python and JupyterLab with the required libraries: pandas, numpy, matplotlib, scipy, and statsmodels.
2. Open `Unemployment_analysis_FINAL.ipynb` from the main project folder.
3. Ensure the four original CSV files are available in `data/`.
4. Select **Kernel → Restart Kernel and Run All Cells**.
5. Review the generated tables and graphs in `output/`.

## Reproducibility
The analysis uses relative paths within the project folder. The notebook generates model results, forecast tables, and figures from the unemployment data.

## AI Use Disclosure
AI assistance was used for coding guidance, fixing errors, and organizing project files. I reviewed the code, analysis, and results to ensure they accurately reflect my project.

## Live Dashboard

View my U.S. Unemployment Forecasting Dashboard here:

[Open Unemployment Forecasting Dashboard](https://naniluciana100-cell.github.io/nailuciana100-cell.github.io/unemployment_project/Dashboard/)
The dashboard includes historical unemployment trends for four age groups, ARIMA model results, and a 12-month unemployment forecast with confidence intervals.

## Final Research Paper

The final research paper provides a detailed discussion of the data, methodology, forecasting results, economic interpretation, and limitations of this study.

[View Final Research Paper (PDF)](Paper/Final_Paper.pdf)
 Copy text

## Reproducing the Analysis

The analysis was developed using Python 3.14.6 and Jupyter Notebook.

### Instructions

1. Clone the repository:

   git clone https://github.com/naniluciana100-cell/nailuciana100-cell.github.io.git

2. Navigate to the project folder:

   cd nailuciana100-cell.github.io/unemployment_project

3. Create a virtual environment:

   python -m venv repro_env

4. Activate the environment:

   Windows: `repro_env\Scripts\activate`

   macOS/Linux: `source repro_env/bin/activate`

5. Install the required Python packages:

   pip install -r requirements.txt

6. Launch Jupyter Notebook:

   python -m notebook

7. Open `Unemployment_analysis_FINAL.ipynb`, restart the kernel, and run all cells.

All required datasets are included in the repository. No additional data downloads or API keys are required.

### Reproducibility Verification

The final notebook was successfully executed in a fresh copy of the repository using a clean Python environment on Windows. The reproduced ARIMA models, MAE, and RMSE values matched the results reported in the final research paper.

Running the notebook may overwrite generated output files. Use a fresh copy of the repository to preserve the original published results.