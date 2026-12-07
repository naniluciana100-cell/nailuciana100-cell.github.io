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
- Unemployment_analysis_FINAL.py: Standalone Python analysis with interactive Positron cells
- requirements.txt: Required Python package versions
- `data/Raw/`: Original unemployment datasets
- `data/clean/`: Cleaned unemployment dataset
- `code/`: Python analysis notebook
- `output/`: Forecast tables, model results, and graphs
- `Paper/`: Final research paper
- `Dashboard/`: Dashboard files

## How to Run the Analysis

### Environment Setup

The standalone analysis was tested using Python 3.14.6 on Windows.

1. Clone the repository:

       git clone https://github.com/naniluciana100-cell/nailuciana100-cell.github.io.git

2. Navigate to the project folder:

       cd nailuciana100-cell.github.io/unemployment_project

3. Create a virtual environment:

       python -m venv repro_env

4. Activate the environment:

   Windows: `repro_env\Scripts\activate`

   macOS/Linux: source repro_env/bin/activate

5. Install the required packages:

       python -m pip install -r requirements.txt

The four required unemployment datasets are included in data/. No additional data downloads or API keys are required.

### Option 1: Positron (Recommended)
1. Open Positron and select File > Open Folder.
2. Open the unemployment_project folder.
3. Select the Python environment containing the required packages.
4. Open Unemployment_analysis_FINAL.py.
5. Click Run Cell to execute individual sections in order, or select Run Python File in Console to execute the entire analysis.
6. Review the Console, Variables, and Plots panels for results.

### Option 2: Terminal or Anaconda Prompt
From the main project folder, run:

    python Unemployment_analysis_FINAL.py

Close any external plot windows as needed to allow execution to continue.

### Option 3: Jupyter Notebook
1. Launch Jupyter Notebook using python -m notebook and open Unemployment_analysis_FINAL.ipynb from the main project folder.
2. Select the Python environment containing the required packages.
3. Restart the kernel and run all cells.

Generated tables and graphs are saved in output/.

## Reproducibility
The standalone Python script uses project-relative file paths and contains 175 interactive code cell markers for Positron. It was successfully executed in Anaconda Prompt and Positron. All four selected ARIMA models and reported forecasting accuracy metrics were reproduced. All four 12-month forecast tables were verified against the original results, including dates and confidence intervals. The maximum observed numerical difference was approximately 0.000095 percentage points. Minor numerical differences may occur across computing environments.

The original notebook was also successfully executed in a fresh repository copy using a clean Python environment on Windows. Its ARIMA models, MAE, and RMSE matched the reported research results.

Running the notebook or standalone Python script may overwrite generated output files. Use a fresh repository copy to preserve the original published results.

## AI Use Disclosure
AI assistance was used for coding guidance, fixing errors, and organizing project files. I reviewed the code, analysis, and results to ensure they accurately reflect my project.

## Live Dashboard

View my U.S. Unemployment Forecasting Dashboard here:

[Open Unemployment Forecasting Dashboard](https://naniluciana100-cell.github.io/nailuciana100-cell.github.io/unemployment_project/Dashboard/)
The dashboard includes historical unemployment trends for four age groups, ARIMA model results, and a 12-month unemployment forecast with confidence intervals.

## Final Research Paper

The final research paper provides a detailed discussion of the data, methodology, forecasting results, economic interpretation, and limitations of this study.

[View Final Research Paper (PDF)](Paper/Final_Paper.pdf)
