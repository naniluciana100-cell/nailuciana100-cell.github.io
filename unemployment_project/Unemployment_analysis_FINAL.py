#!/usr/bin/env python
# coding: utf-8

# %% Cell 1


from pathlib import Path
import os

# Automatically locate the project folder
current = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
possible_folders = [current, *current.parents, current / 'unemployment_project']
PROJECT_FOLDER = next((folder for folder in possible_folders if (folder / 'data' / 'LNS14000012.csv').is_file()), None)
if PROJECT_FOLDER is None:
    raise FileNotFoundError('Project folder not found. Open the unemployment_project folder and try again.')

os.chdir(PROJECT_FOLDER)

print("Current folder:", Path.cwd())
print("Data folder exists:", Path("data").exists())
print("CSV file exists:", Path("data/LNS14000012.csv").exists())


# %% Cell 2


# %% Imports

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error

pd.set_option("display.precision", 4)


# %% Cell 3


from pathlib import Path
import os
import pandas as pd

PROJECT_FOLDER = Path.cwd()
DATA_FOLDER = Path("data")

print("Current folder:", PROJECT_FOLDER)
print("Data folder exists:", DATA_FOLDER.exists())


# %% Cell 4


files = {
    "16-19": "LNS14000012.csv",
    "20-24": "LNS14000036.csv",
    "25-34": "LNS14000089.csv",
    "55+": "LNS14024230.csv"
}

for group, filename in files.items():
    path = DATA_FOLDER / filename
    print(group, ":", "Found" if path.exists() else "MISSING")


# %% Cell 5


from pathlib import Path

print("Current folder:", Path.cwd())
print("Files and folders:", [p.name for p in Path.cwd().iterdir()])


# %% Cell 6


from pathlib import Path

# Data files are loaded directly from the project data folder.


# %% Cell 7


from pathlib import Path
import pandas as pd

DATA_FOLDER = Path("data")

df_16_19 = pd.read_csv(DATA_FOLDER / "LNS14000012.csv")

print(df_16_19.head())


# %% Cell 8


from pathlib import Path

print("Current folder:", Path.cwd())
print("Data folder exists:", Path("data").exists())


# %% Cell 9


df_16_19["observation_date"] = pd.to_datetime(df_16_19["observation_date"])


# %% Cell 10


df_20_24 = pd.read_csv(DATA_FOLDER / "LNS14000036.csv")


# %% Cell 11


df_20_24["observation_date"] = pd.to_datetime(df_20_24["observation_date"])


# %% Cell 12


df_25_34 = pd.read_csv(DATA_FOLDER / "LNS14000089.csv")


# %% Cell 13


print(df_25_34.head())


# %% Cell 14


df_25_34["observation_date"] = pd.to_datetime(df_25_34["observation_date"])


# %% Cell 15


# %% CONFIG - Project Folder

from pathlib import Path

PROJECT_FOLDER = Path.cwd()

DATA_FOLDER = PROJECT_FOLDER / "data"

print("Project folder:", PROJECT_FOLDER)
print("Data folder exists:", DATA_FOLDER.exists())


# %% Cell 16


df_55_plus = pd.read_csv(DATA_FOLDER / "LNS14024230.csv")
print(df_55_plus.head())


# %% Cell 17


df_55_plus["observation_date"] = pd.to_datetime(
    df_55_plus["observation_date"]
)


# %% Cell 18


df_16_19 = df_16_19.rename(columns={"LNS14000012": "unemployment_rate"})


# %% Cell 19


df_20_24 = df_20_24.rename(columns={"LNS14000036": "unemployment_rate"})


# %% Cell 20


df_25_34 = df_25_34.rename(columns={"LNS14000089": "unemployment_rate"})


# %% Cell 21


df_55_plus = df_55_plus.rename(
    columns={"LNS14024230": "unemployment_rate"}
)


# %% Cell 22


print(df_16_19.head())


# %% Cell 23


df_16_19["age_group"] = "16-19"


# %% Cell 24


df_20_24["age_group"] = "20-24"


# %% Cell 25


df_25_34["age_group"] = "25-34"


# %% Cell 26


df_55_plus["age_group"] = "55+"


# %% Cell 27


df = pd.concat(
    [df_16_19, df_20_24, df_25_34, df_55_plus],
    ignore_index=True
)


# %% Cell 28


print(df["age_group"].value_counts())


# %% Cell 29


print(df.head())


# %% Cell 30


print(df.isnull().sum())


# %% Cell 31


print(df[df["unemployment_rate"].isnull()])


# %% Cell 32


df = df.dropna(subset=["unemployment_rate"])


# %% Cell 33


print(df.isnull().sum())


# %% Cell 34


print(df["age_group"].value_counts())


# %% Cell 35


# Make sure all dates have the same format
df["observation_date"] = pd.to_datetime(df["observation_date"])

# Check the first and last dates
print(df["observation_date"].min(), df["observation_date"].max())


# %% Cell 36


print(df.groupby("age_group")["unemployment_rate"].describe())


# %% Cell 37


for group in ["16-19", "20-24", "25-34", "55+"]:
    temp = df[df["age_group"] == group]
    plt.plot(temp["observation_date"], temp["unemployment_rate"], label=group)

plt.xlabel("Year")
plt.ylabel("Unemployment Rate (%)")
plt.title("U.S. Unemployment Rate by Age Group")
plt.legend()
plt.show()


# %% Cell 38


df_recent = df[df["observation_date"] >= "2000-01-01"].copy()


# %% Cell 39


from pathlib import Path

CLEAN_FOLDER = Path("data/clean")
CLEAN_FOLDER.mkdir(parents=True, exist_ok=True)

df_recent.to_csv(
    CLEAN_FOLDER / "unemployment_clean.csv",
    index=False
)

print("Cleaned data saved successfully!")
print("Rows saved:", len(df_recent))


# %% Cell 40


print(df_recent.groupby("age_group").size())


# %% Cell 41


# %% Plot unemployment rates from 2000 onward

plt.figure(figsize=(10, 5))

for group in ["16-19", "20-24", "25-34", "55+"]:
    temp = df_recent[df_recent["age_group"] == group]
    plt.plot(
        temp["observation_date"],
        temp["unemployment_rate"],
        label=group
    )

plt.xlabel("Year")
plt.ylabel("Unemployment Rate (%)")
plt.title("U.S. Unemployment Rate by Age Group, 2000–2026")
plt.legend()
plt.tight_layout()
plt.savefig("output/unemployment_rates_2000_2026.png", dpi=300, bbox_inches="tight")
plt.show()


# %% Cell 42


teen = df_recent[df_recent["age_group"] == "16-19"].copy()


# %% Cell 43


teen = teen.sort_values("observation_date")


# %% Cell 44


teen = teen.set_index("observation_date")


# %% Cell 45


print(teen.head())


# %% Cell 46


teen = teen.asfreq("MS")


# %% Cell 47


print(teen.isnull().sum())


# %% Cell 48


# Fill the missing unemployment rate using linear interpolation
teen["unemployment_rate"] = teen["unemployment_rate"].interpolate(method="linear")

# Restore the age-group label for the missing month
teen["age_group"] = "16-19"


# %% Cell 49


print(teen.isnull().sum())


# %% Cell 50


y = teen["unemployment_rate"]


# %% Cell 51


print(y.head())


# %% Cell 52


plt.figure(figsize=(10,5))
plt.plot(y)
plt.xlabel("Year")
plt.ylabel("Unemployment Rate (%)")
plt.title("Unemployment Rate for Ages 16-19")
plt.show()


# %% Cell 53


kpss_result = kpss(y, regression="c", nlags="auto")


# %% Cell 54


print("KPSS Statistic:", kpss_result[0])
print("p-value:", kpss_result[1])


# %% Cell 55


y_diff = y.diff().dropna()


# %% Cell 56


print(y_diff.head())


# %% Cell 57


plt.figure(figsize=(10,5))
plt.plot(y_diff)
plt.xlabel("Year")
plt.ylabel("Change in Unemployment Rate")
plt.title("First Difference of Unemployment Rate, Ages 16-19")
plt.show()


# %% Cell 58


kpss_diff = kpss(y_diff, regression="c", nlags="auto")


# %% Cell 59


print("KPSS Statistic:", kpss_diff[0])
print("p-value:", kpss_diff[1])


# %% Cell 60


plot_acf(y_diff, lags=24)
plt.show()


# %% Cell 61


plot_pacf(y_diff, lags=24)
plt.show()


# %% Cell 62


models = [(1,1,0), (2,1,0), (0,1,1), (0,1,2), (1,1,1), (2,1,2)]

for order in models:
    model = ARIMA(y, order=order)
    result = model.fit()
    print(order, "AIC =", result.aic)


# %% Cell 63


# Prepare the monthly series and fill the missing month
y = teen["unemployment_rate"].asfreq("MS")
y = y.interpolate(method="linear")


# %% Cell 64


print(y.isnull().sum())


# %% Cell 65


models = [(1,1,0), (2,1,0), (0,1,1), (0,1,2), (1,1,1), (2,1,2)]

for order in models:
    model = ARIMA(y, order=order)
    result = model.fit()
    print(order, "AIC =", result.aic)


# %% Cell 66


final_model = ARIMA(y, order=(2,1,2))
final_result = final_model.fit()


# %% Cell 67


print(final_result.summary())


# %% Cell 68


residuals = final_result.resid


# %% Cell 69


plt.figure(figsize=(10,4))
plt.plot(residuals)
plt.title("Residuals of ARIMA(2,1,2)")
plt.xlabel("Date")
plt.ylabel("Residual")
plt.show()


# %% Cell 70


from statsmodels.graphics.tsaplots import plot_acf

plot_acf(residuals.dropna(), lags=24)
plt.title("ACF of Residuals")
plt.show()


# %% Cell 71


from statsmodels.stats.diagnostic import acorr_ljungbox

ljung_box = acorr_ljungbox(residuals.dropna(), lags=[12], return_df=True)
print(ljung_box)


# %% Cell 72


forecast = final_result.get_forecast(steps=12)
forecast_mean = forecast.predicted_mean
forecast_ci = forecast.conf_int()


# %% Cell 73


print(forecast_mean)


# %% Cell 74


print(forecast_ci)


# %% Cell 75


plt.figure(figsize=(12,6))

plt.plot(y, label="Actual Unemployment Rate")
plt.plot(forecast_mean, label="12-Month Forecast")

plt.fill_between(
    forecast_ci.index,
    forecast_ci.iloc[:, 0],
    forecast_ci.iloc[:, 1],
    alpha=0.2
)

plt.title("Unemployment Rate Forecast for Ages 16-19")
plt.xlabel("Year")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.show()


# %% Cell 76


forecast_table = pd.DataFrame({
    "Forecast": forecast_mean,
    "Lower CI": forecast_ci.iloc[:, 0],
    "Upper CI": forecast_ci.iloc[:, 1]
})

print(forecast_table)


# %% Cell 77


print("First forecast:", forecast_mean.iloc[0])
print("Last forecast:", forecast_mean.iloc[-1])
print("Minimum forecast:", forecast_mean.min())
print("Maximum forecast:", forecast_mean.max())


# %% Cell 78


print("Forecast starts:", forecast_mean.index[0])
print("Forecast ends:", forecast_mean.index[-1])


# %% Cell 79


from pathlib import Path

OUTPUT_FOLDER = Path("output")
OUTPUT_FOLDER.mkdir(exist_ok=True)

forecast_table.to_csv(
    OUTPUT_FOLDER / "unemployment_forecast_16_19.csv",
    index=True,
    index_label="Date"
)

print("Forecast and confidence intervals saved successfully!")


# %% Cell 80


df_2000 = df[df["observation_date"] >= "2000-01-01"]

print(df_2000.groupby("age_group")["unemployment_rate"].describe())


# %% Cell 81


age_series = {}

for group in ["16-19", "20-24", "25-34", "55+"]:
    temp = df_2000[df_2000["age_group"] == group].copy()
    temp = temp.set_index("observation_date")
    temp = temp["unemployment_rate"].asfreq("MS")
    temp = temp.interpolate()
    age_series[group] = temp


# %% Cell 82


print(type(age_series))
print(age_series.keys() if isinstance(age_series, dict) else age_series.index)


# %% Cell 83


for group, data in age_series.items():
    print(group, ":", len(data), "observations,", data.isnull().sum(), "missing")


# %% Cell 84


for group, data in age_series.items():
    result = kpss(data, regression="c", nlags="auto")
    print(group)
    print("KPSS Statistic:", result[0])
    print("p-value:", result[1])
    print()


# %% Cell 85


# Calculate first differences for all four age groups
series_diff = {}

for group in ["16-19", "20-24", "25-34", "55+"]:
    series_diff[group] = age_series[group].diff().dropna()

print("First differences calculated for all four age groups.")


# %% Cell 86


for group, data in series_diff.items():
    result = kpss(data, regression="c", nlags="auto")
    print(group)
    print("KPSS Statistic:", result[0])
    print("p-value:", result[1])
    print()


# %% Cell 87


from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt

for group, data in series_diff.items():
    print("Age Group:", group)

    plot_acf(data, lags=24)
    plt.title("ACF - " + group)
    plt.savefig(f"output/ACF_{group}.png", dpi=300, bbox_inches="tight")
    plt.show()

    plot_pacf(data, lags=24)
    plt.title("PACF - " + group)
    plt.savefig(f"output/PACF_{group}.png", dpi=300, bbox_inches="tight")
    plt.show()


# %% Cell 88


from statsmodels.tsa.arima.model import ARIMA

models = [(1,1,0), (2,1,0), (0,1,1), (0,1,2), (1,1,1), (2,1,2)]

for group, data in age_series.items():
    print("\nAge Group:", group)

    for order in models:
        model = ARIMA(data, order=order)
        result = model.fit()
        print(order, "AIC =", result.aic)


# %% Cell 89


# Compare AIC and check whether each model converged
import warnings
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

models = [(1,1,0), (2,1,0), (0,1,1),
          (0,1,2), (1,1,1), (2,1,2)]

results_list = []

for group, data in age_series.items():
    for order in models:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = ARIMA(data, order=order).fit()

        results_list.append({
            "Age Group": group,
            "ARIMA": str(order),
            "AIC": round(result.aic, 3),
            "Converged": result.mle_retvals.get("converged", False)
        })

model_comparison = pd.DataFrame(results_list)
print(model_comparison.to_string(index=False))


# %% Cell 90


best_orders = {
    "16-19": (2, 1, 2),
    "20-24": (1, 1, 1),
    "25-34": (0, 1, 1),
    "55+": (1, 1, 1)
}


# %% Cell 91


final_models = {}

for group, data in age_series.items():
    order = best_orders[group]

    model = ARIMA(data, order=order)
    result = model.fit()

    final_models[group] = result

    print("Age Group:", group)
    print("ARIMA Model:", order)
    print("AIC:", result.aic)
    print()


# %% Cell 92


forecasts = {}

for group, result in final_models.items():
    forecast = result.get_forecast(steps=12)
    forecasts[group] = forecast.predicted_mean

    print("Age Group:", group)
    print(forecast.predicted_mean)
    print()


# %% Cell 172


forecast_files = {
    "20-24": "unemployment_forecast_20_24.csv",
    "25-34": "unemployment_forecast_25_34.csv",
    "55+": "unemployment_forecast_55plus.csv"
}

for group, filename in forecast_files.items():
    prediction = final_models[group].get_forecast(steps=12)
    ci = prediction.conf_int()

    table = pd.DataFrame({
        "Forecast": prediction.predicted_mean,
        "Lower CI": ci.iloc[:, 0],
        "Upper CI": ci.iloc[:, 1]
    })

    table.to_csv("output/" + filename, index_label="Date")
    print(group, "forecast saved successfully!")


# %% Cell 94


plt.figure(figsize=(12,6))

for group, forecast in forecasts.items():
    plt.plot(forecast.index, forecast.values, marker="o", label=group)

plt.title("12-Month Forecast of U.S. Unemployment Rates by Age Group")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend(title="Age Group")
plt.grid(True)
plt.savefig("output/future_arima_forecasts.png", dpi=300, bbox_inches="tight")
plt.show()


# %% Cell 95


age_groups = ["16-19", "20-24", "25-34", "55+"]

plt.figure(figsize=(12,6))

for group in age_groups:
    historical = age_series[group]
    forecast = forecasts[group]

    plt.plot(historical.index, historical.values, label=f"{group} Historical")
    plt.plot(forecast.index, forecast.values, linestyle="--",
             label=f"{group} Forecast")

plt.title("Historical and Forecasted U.S. Unemployment Rates by Age Group")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.grid(True)
plt.show()


# %% Cell 96


test_size = 12

for group in age_groups:
    data = age_series[group]

    train = data.iloc[:-test_size]
    test = data.iloc[-test_size:]

    print(group)
    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print()


# %% Cell 97


# Evaluate the selected ARIMA models using the last 12 months
model_orders = best_orders

test_predictions = {}

for group in ["16-19", "20-24", "25-34", "55+"]:
    data = age_series[group]

    train = data.iloc[:-12]
    test = data.iloc[-12:]

    model = ARIMA(train, order=model_orders[group])
    fitted_model = model.fit()

    predictions = fitted_model.forecast(steps=12)
    test_predictions[group] = predictions

    print(group)
    print("ARIMA model:", model_orders[group])
    print("Forecast complete")
    print()



# %% Cell 98


from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

for group in age_groups:
    actual = age_series[group].iloc[-12:]
    predicted = test_predictions[group]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    print("Age Group:", group)
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print()


# %% Cell 99


plt.figure(figsize=(12,6))

for group in age_groups:
    actual = age_series[group].iloc[-12:]
    predicted = test_predictions[group]

    plt.plot(actual.index, actual.values,
             label=f"{group} Actual")

    plt.plot(actual.index, predicted.values,
             linestyle="--",
             label=f"{group} Predicted")

plt.title("Actual vs. Predicted U.S. Unemployment Rates")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.grid(True)
plt.savefig("output/actual_vs_predicted.png", dpi=300, bbox_inches="tight")
plt.show()


# %% Cell 100


accuracy_results = []

for group in age_groups:
    actual = age_series[group].iloc[-12:]
    predicted = test_predictions[group]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    accuracy_results.append({
        "Age Group": group,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3)
    })

accuracy_table = pd.DataFrame(accuracy_results)

print(accuracy_table)


# %% Cell 101


residuals = {}

for group in ["16-19", "20-24", "25-34", "55+"]:
    actual = age_series[group].iloc[-12:]
    predicted = test_predictions[group]

    residuals[group] = actual.values - predicted.values

    print("Age Group:", group)
    print("Mean Forecast Error:", round(residuals[group].mean(), 3))
    print()


# %% Cell 102


# Plot forecast errors for all four age groups
plt.figure(figsize=(12, 6))

for group in ["16-19", "20-24", "25-34", "55+"]:
    dates = age_series[group].iloc[-12:].index

    plt.plot(
        dates,
        residuals[group],
        marker="o",
        label=group
    )

plt.axhline(y=0, linestyle="--")
plt.title("Forecast Errors by Age Group")
plt.xlabel("Date")
plt.ylabel("Forecast Error (Actual - Predicted)")
plt.legend(title="Age Group")
plt.grid(True)
plt.show()



# %% Cell 103


# Ljung-Box test for fitted ARIMA model residuals
from statsmodels.stats.diagnostic import acorr_ljungbox

ljung_box_results = {}

for group in ["16-19", "20-24", "25-34", "55+"]:
    model_residuals = final_models[group].resid.iloc[1:]

    result = acorr_ljungbox(
        model_residuals,
        lags=[12],
        return_df=True
    )

    p_value = result["lb_pvalue"].iloc[0]
    ljung_box_results[group] = p_value

    print("Age Group:", group)
    print("Ljung-Box p-value:", round(p_value, 4))
    print()



# %% Cell 104


# Create an updated model comparison table
summary_results = []

for group in ["16-19", "20-24", "25-34", "55+"]:
    actual = age_series[group].iloc[-12:]
    predicted = test_predictions[group]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mean_error = np.mean(actual.values - predicted.values)

    summary_results.append({
        "Age Group": group,
        "ARIMA Model": str(best_orders[group]),
        "AIC": round(final_models[group].aic, 3),
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "Mean Forecast Error": round(mean_error, 3),
        "Ljung-Box p-value": round(ljung_box_results[group], 4)
    })

summary_table = pd.DataFrame(summary_results)
print(summary_table)


# %% Cell 105


# Save the updated model summary table
from pathlib import Path

OUTPUT_FOLDER = Path("output")
OUTPUT_FOLDER.mkdir(exist_ok=True)

summary_table.to_csv(
    OUTPUT_FOLDER / "model_summary.csv",
    index=False
)

print("Model summary saved successfully!")


# %% Cell 106


summary_stats = pd.DataFrame(age_series).describe().T
print(summary_stats)


# %% Cell 107


plt.figure(figsize=(12,6))

for group, data in age_series.items():
    plt.plot(data.index, data.values, label=group)

plt.title("U.S. Unemployment Rates by Age Group")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend(title="Age Group")
plt.grid(True)
plt.show()


# %% Cell 108


print("Age groups:", list(age_series.keys()))
print("Models fitted:", len(final_models))
print("Forecasts created:", len(forecasts))
print("Summary table:", summary_table.shape)
print("Data folder exists:", DATA_FOLDER.exists())


# %% Cell 109


print("Forecast age groups:", list(forecasts.keys()))


# %% Cell 110


from pathlib import Path
import pandas as pd

OUTPUT_FOLDER = Path("output")
OUTPUT_FOLDER.mkdir(exist_ok=True)

for group, forecast in forecasts.items():
    filename = f"unemployment_forecast_{group.replace('-', '_').replace('+', 'plus')}.csv"
    prediction = final_models[group].get_forecast(steps=12)
    ci = prediction.conf_int()
    table = pd.DataFrame({'Forecast': prediction.predicted_mean, 'Lower CI': ci.iloc[:, 0], 'Upper CI': ci.iloc[:, 1]})
    table.to_csv(OUTPUT_FOLDER / filename, index_label='Date')

print("All four forecasts saved!")
print("Files:", [p.name for p in OUTPUT_FOLDER.glob("unemployment_forecast_*.csv")])


# %% Cell 111


from pathlib import Path

print("Current folder:", Path.cwd())
print("Output folder:", OUTPUT_FOLDER.resolve())
print("Saved files:")

for file in OUTPUT_FOLDER.glob("*.csv"):
    print(file.name)


# %% Cell 112


from pathlib import Path

folder = Path.cwd() / "output"

print("Output folder:", folder)
print("Files found:")

for file in folder.iterdir():
    print(file.name)


# %% Cell 113


from pathlib import Path

png_files = list(Path("output").glob("*.png"))

print("Number of saved graphs:", len(png_files))

for file in png_files:
    print(file.name)


# %% Cell 114


plt.figure(figsize=(12, 6))

for group in age_groups:
    residuals = final_models[group].resid
    plt.plot(residuals.index, residuals, label=group)

plt.axhline(0, color="black", linestyle="--")
plt.title("ARIMA Residuals by Age Group")
plt.xlabel("Date")
plt.ylabel("Residual")
plt.legend()
plt.grid(True)

plt.savefig("output/arima_residuals.png", dpi=300, bbox_inches="tight")
plt.show()


# %% Cell 115


print("FINAL MODEL CHECK")

for group in ["16-19", "20-24", "25-34", "55+"]:
    print(
        group,
        "Model:", final_models[group].model.order,
        "AIC:", round(final_models[group].aic, 3)
    )


# %% Cell 116


from pathlib import Path
import shutil

DATA_FOLDER = Path("data")
RAW_FOLDER = DATA_FOLDER / "raw"

RAW_FOLDER.mkdir(exist_ok=True)

for csv_file in DATA_FOLDER.glob("*.csv"):
    shutil.copy2(csv_file, RAW_FOLDER / csv_file.name)
    print("Copied:", csv_file.name)

print("Files in raw folder:", len(list(RAW_FOLDER.glob("*.csv"))))


# %% Cell 117


import pandas as pd

forecast = pd.read_csv("output/unemployment_forecast_16_19.csv")

print(forecast.columns.tolist())
print(forecast.head())


# %% Cell 118


from pathlib import Path

for file in Path("output").glob("*.csv"):
    print(file.name)
    print(pd.read_csv(file).columns.tolist())
    print()


# %% Cell 119


from pathlib import Path
import pandas as pd

for file in Path("output").glob("*.csv"):
    if "forecast" in file.name.lower():
        print(file)
        print(pd.read_csv(file).columns.tolist())
        print()


# %% Cell 120


import pandas as pd

forecast = pd.read_csv("unemployment_forecast.csv")
print(forecast.head())


# %% Cell 121


import pandas as pd

df_recent = pd.read_csv("data/clean/unemployment_clean.csv")

print(df_recent.columns.tolist())
print(df_recent.head())


# %% Cell 122


from statsmodels.tsa.stattools import adfuller, kpss
import pandas as pd

results = []

for group, data in df_recent.groupby("age_group"):
    data = data.sort_values("observation_date")
    series = data["unemployment_rate"].dropna()

    for version, values in [
        ("Original", series),
        ("First Difference", series.diff().dropna())
    ]:
        adf = adfuller(values, autolag="AIC")
        kpss_result = kpss(values, regression="c", nlags="auto")

        results.append({
            "Age Group": group,
            "Series": version,
            "ADF Statistic": round(adf[0], 3),
            "ADF p-value": round(adf[1], 4),
            "KPSS Statistic": round(kpss_result[0], 3),
            "KPSS p-value": round(kpss_result[1], 4)
        })

stationarity_results = pd.DataFrame(results)
print(stationarity_results)


# %% Cell 123


stationarity_results.to_csv(
    "output/stationarity_results.csv",
    index=False
)

print("Stationarity results saved successfully!")


# %% Cell 124


from statsmodels.tsa.arima.model import ARIMA

series = (
    df_recent[df_recent["age_group"] == "25-34"]
    .sort_values("observation_date")["unemployment_rate"]
    .astype(float)
)

model_d0 = ARIMA(series, order=(0,0,1)).fit()
model_d1 = ARIMA(series, order=(0,1,1)).fit()

print("ARIMA(0,0,1) AIC:", round(model_d0.aic, 3))
print("ARIMA(0,1,1) AIC:", round(model_d1.aic, 3))


# %% Cell 125


series = (
    df_recent[df_recent["age_group"] == "55+"]
    .sort_values("observation_date")["unemployment_rate"]
    .astype(float)
)

model_d0 = ARIMA(series, order=(1,0,1)).fit()
model_d1 = ARIMA(series, order=(1,1,1)).fit()

print("ARIMA(1,0,1) AIC:", round(model_d0.aic, 3))
print("ARIMA(1,1,1) AIC:", round(model_d1.aic, 3))


# %% Cell 126


series = (
    df_recent[df_recent["age_group"] == "20-24"]
    .sort_values("observation_date")["unemployment_rate"]
    .astype(float)
)

model_d0 = ARIMA(series, order=(2,0,2)).fit()
model_d1 = ARIMA(series, order=(2,1,2)).fit()

print("ARIMA(2,0,2) AIC:", round(model_d0.aic, 3))
print("ARIMA(2,1,2) AIC:", round(model_d1.aic, 3))


# %% Cell 127


series = (
    df_recent[df_recent["age_group"] == "16-19"]
    .sort_values("observation_date")["unemployment_rate"]
    .astype(float)
)

model_d0 = ARIMA(series, order=(2,0,2)).fit()
model_d1 = ARIMA(series, order=(2,1,2)).fit()

print("ARIMA(2,0,2) AIC:", round(model_d0.aic, 3))
print("ARIMA(2,1,2) AIC:", round(model_d1.aic, 3))


# %% Cell 128


import pandas as pd

df_recent["observation_date"] = pd.to_datetime(
    df_recent["observation_date"]
)

for group, data in df_recent.groupby("age_group"):
    data = data.sort_values("observation_date")

    test = data.tail(12)

    print("Age group:", group)
    print("Test starts:", test["observation_date"].min().date())
    print("Test ends:", test["observation_date"].max().date())
    print("Test observations:", len(test))
    print()


# %% Cell 129


test = (
    df_recent[df_recent["age_group"] == "16-19"]
    .sort_values("observation_date")
    .tail(12)
)

print(test["observation_date"].dt.strftime("%Y-%m").to_list())


# %% Cell 130


for group, data in df_recent.groupby("age_group"):
    october = data[
        data["observation_date"] == "2025-10-01"
    ]

    print(group, "October 2025 observations:", len(october))


# %% Cell 131


import pandas as pd

raw = pd.read_csv("data/raw/LNS14000012.csv")

print(raw[
    raw["observation_date"].astype(str).str.startswith("2025-10")
])


# %% Cell 132


files = [
    "LNS14000012.csv",
    "LNS14000036.csv",
    "LNS14000089.csv",
    "LNS14024230.csv"
]

for file in files:
    raw = pd.read_csv("data/raw/" + file)

    october = raw[
        raw["observation_date"].astype(str) == "2025-10-01"
    ]

    print(file)
    print(october.to_string(index=False))
    print()


# %% Cell 133


print("Missing values in cleaned data:")
print(df_recent.isna().sum())

print("\nNumber of observations per age group:")
print(df_recent.groupby("age_group").size())


# %% Cell 134


for group, data in df_recent.groupby("age_group"):
    dates = pd.to_datetime(data["observation_date"])

    expected = pd.date_range(
        start=dates.min(),
        end=dates.max(),
        freq="MS"
    )

    missing = expected.difference(dates)

    print("Age group:", group)
    print("Missing months:", missing.strftime("%Y-%m").tolist())
    print()


# %% Cell 135


df_monthly = (
    df_recent
    .set_index("observation_date")
    .groupby("age_group")["unemployment_rate"]
    .resample("MS")
    .mean()
    .reset_index()
)

print("Observations per age group:")
print(df_monthly.groupby("age_group").size())

print("\nOctober 2025:")
print(df_monthly[
    df_monthly["observation_date"] == "2025-10-01"
])


# %% Cell 136


for group, data in df_monthly.groupby("age_group"):
    data = data.sort_values("observation_date")

    test = data.tail(12)

    print("Age group:", group)
    print("Start:", test["observation_date"].min().date())
    print("End:", test["observation_date"].max().date())
    print("Observations:", len(test))
    print("Missing values:", test["unemployment_rate"].isna().sum())
    print()


# %% Cell 137


for group in ["16-19", "20-24", "25-34", "55+"]:
    data = df_recent[df_recent["age_group"] == group]

    print("Age group:", group)
    print("Total observations:", len(data))
    print("Missing values:", data["unemployment_rate"].isna().sum())
    print()


# %% Cell 138


for group in ["16-19", "20-24", "25-34", "55+"]:
    data = df_recent[df_recent["age_group"] == group]
    data = data.sort_values("observation_date")

    test = data.tail(12)

    print("Age group:", group)
    print(test["observation_date"].to_list())
    print()


# %% Cell 139


for group in ["16-19", "20-24", "25-34", "55+"]:
    data = df_recent[df_recent["age_group"] == group]
    data = data.sort_values("observation_date")

    train = data[data["observation_date"] < "2025-09-01"]

    print(group)
    print("Training observations:", len(train))
    print("Last training date:", train["observation_date"].max())
    print()


# %% Cell 140


import pandas as pd

for group in ["16-19", "20-24", "25-34", "55+"]:
    data = df_recent[df_recent["age_group"] == group].copy()
    data["observation_date"] = pd.to_datetime(data["observation_date"])

    test = data[
        (data["observation_date"] >= "2025-09-01") &
        (data["observation_date"] <= "2026-08-01")
    ]

    print("Age group:", group)
    print("Available test observations:", len(test))
    print("Expected months:", 12)
    print("Missing months:", 12 - len(test))
    print()


# %% Cell 141


import pandas as pd

monthly_data = {}

for group in ["16-19", "20-24", "25-34", "55+"]:
    data = df_recent[df_recent["age_group"] == group].copy()

    data["observation_date"] = pd.to_datetime(data["observation_date"])

    data = data.sort_values("observation_date")
    data = data.set_index("observation_date")

    data = data["unemployment_rate"].asfreq("MS")

    monthly_data[group] = data

    print("Age group:", group)
    print("Total months:", len(data))
    print("Missing values:", data.isna().sum())
    print()


# %% Cell 142


for group in ["16-19", "20-24", "25-34", "55+"]:
    data = monthly_data[group]

    train = data.loc[:"2025-08-01"]
    test = data.loc["2025-09-01":"2026-08-01"]

    print("Age group:", group)
    print("Training observations:", len(train))
    print("Testing months:", len(test))
    print("Available test values:", test.notna().sum())
    print("Missing test values:", test.isna().sum())
    print()


# %% Cell 143


from statsmodels.tsa.arima.model import ARIMA
import numpy as np
import pandas as pd

orders = {
    "16-19": (2, 1, 2),
    "20-24": (1, 1, 1),
    "25-34": (0, 1, 1),
    "55+": (1, 1, 1)
}

results = []

for group, order in orders.items():
    data = monthly_data[group]

    train = data.loc[:"2025-08-01"]
    test = data.loc["2025-09-01":"2026-08-01"]

    model = ARIMA(train, order=order).fit()

    forecast = model.forecast(steps=12)
    forecast.index = test.index

    valid = test.notna()

    actual = test[valid]
    predicted = forecast[valid]

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    results.append({
        "Age Group": group,
        "ARIMA Model": str(order),
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "Test Observations": len(actual)
    })

corrected_results = pd.DataFrame(results)
print(corrected_results)


# %% Cell 144


benchmark_results = []

for group in ["16-19", "20-24", "25-34", "55+"]:
    data = monthly_data[group]

    train = data.loc[:"2025-08-01"]
    test = data.loc["2025-09-01":"2026-08-01"]

    last_value = train.iloc[-1]

    actual = test.dropna()
    benchmark_forecast = np.full(len(actual), last_value)

    mae = np.mean(np.abs(actual.values - benchmark_forecast))
    rmse = np.sqrt(np.mean((actual.values - benchmark_forecast) ** 2))

    benchmark_results.append({
        "Age Group": group,
        "Benchmark MAE": round(mae, 3),
        "Benchmark RMSE": round(rmse, 3)
    })

benchmark_results = pd.DataFrame(benchmark_results)

print(benchmark_results)


# %% Cell 145


comparison_table = corrected_results.merge(
    benchmark_results,
    on="Age Group"
)

comparison_table["Better Model"] = np.where(
    comparison_table["RMSE"] < comparison_table["Benchmark RMSE"],
    "ARIMA",
    "Benchmark"
)

print(comparison_table)


# %% Cell 146


comparison_table.to_csv(
    "output/forecast_comparison.csv",
    index=False
)

print("Forecast comparison table saved successfully!")


# %% Cell 147


for group in ["16-19", "20-24", "25-34", "55+"]:
    test = monthly_data[group].loc["2025-09-01":"2026-08-01"]
    print(group, "| Months:", len(test),
          "| Missing:", test.isna().sum())
    print(test.index.strftime("%Y-%m").tolist())


# %% Cell 148


for group in ["16-19", "20-24", "25-34", "55+"]:
    test = monthly_data[group].loc["2025-09-01":"2026-08-01"]
    print(group, "Missing dates:",
          test[test.isna()].index.strftime("%Y-%m").tolist())


# %% Cell 149


import pandas as pd

clean = pd.read_csv("data/clean/unemployment_clean.csv")

print(clean[
    clean["observation_date"].astype(str).str.startswith("2025-10")
])


# %% Cell 150


forecast_details = []

for group, order in orders.items():
    data = monthly_data[group]
    train = data.loc[:"2025-08-01"]
    test = data.loc["2025-09-01":"2026-08-01"]

    model = ARIMA(train, order=order).fit()
    forecast = model.forecast(steps=12)
    forecast.index = test.index

    for date in test.index:
        if pd.notna(test.loc[date]):
            forecast_details.append({
                "Age Group": group,
                "Date": date,
                "Actual": test.loc[date],
                "ARIMA Forecast": forecast.loc[date],
                "Benchmark Forecast": train.iloc[-1]
            })

forecast_details = pd.DataFrame(forecast_details)

print(forecast_details.groupby("Age Group").size())


# %% Cell 151


import numpy as np
from scipy import stats

dm_results = []

for group, data in forecast_details.groupby("Age Group"):

    arima_errors = data["Actual"] - data["ARIMA Forecast"]
    benchmark_errors = data["Actual"] - data["Benchmark Forecast"]

    loss_diff = arima_errors**2 - benchmark_errors**2

    n = len(loss_diff)
    dm_stat = loss_diff.mean() / (loss_diff.std(ddof=1) / np.sqrt(n))
    p_value = 2 * (1 - stats.t.cdf(abs(dm_stat), df=n-1))

    dm_results.append({
        "Age Group": group,
        "Test Statistic": round(dm_stat, 3),
        "p-value": round(p_value, 4)
    })

dm_results = pd.DataFrame(dm_results)

print(dm_results)


# %% Cell 152


dm_results.to_csv(
    "output/forecast_error_test.csv",
    index=False
)

print("Forecast error test results saved successfully!")


# %% Cell 153


import numpy as np
import pandas as pd
from scipy import stats

formal_dm_results = []

for group, data in forecast_details.groupby("Age Group"):
    data = data.sort_values("Date") if "Date" in data.columns else data

    arima_error = data["Actual"] - data["ARIMA Forecast"]
    benchmark_error = data["Actual"] - data["Benchmark Forecast"]

    d = (arima_error**2 - benchmark_error**2).to_numpy()
    n = len(d)
    mean_d = np.mean(d)

    # Newey-West variance with lag 1
    centered = d - mean_d
    gamma0 = np.sum(centered**2) / n
    gamma1 = np.sum(centered[1:] * centered[:-1]) / n
    long_run_var = gamma0 + gamma1

    if long_run_var > 0:
        dm_stat = mean_d / np.sqrt(long_run_var / n)
        p_value = 2 * stats.norm.sf(abs(dm_stat))
    else:
        dm_stat = np.nan
        p_value = np.nan

    formal_dm_results.append({
        "Age Group": group,
        "DM Statistic": round(dm_stat, 3),
        "p-value": round(p_value, 4)
    })

formal_dm_results = pd.DataFrame(formal_dm_results)
print(formal_dm_results)


# %% Cell 154


formal_dm_results.to_csv(
    "output/dm_test_results.csv",
    index=False
)

print("DM test results saved successfully!")


# %% Cell 155


for group in ["16-19", "20-24", "25-34", "55+"]:
    print(
        group,
        "October 2025:",
        monthly_data[group].loc["2025-10-01"],
        "| Missing:",
        monthly_data[group].loc["2025-10-01":"2025-10-01"].isna().sum()
    )


# %% Cell 156


print("Type of series:", type(age_series))

if isinstance(age_series, dict):
    for group in ["16-19", "20-24", "25-34", "55+"]:
        print(group, "October 2025:", age_series[group].loc["2025-10-01"])


# %% Cell 157


for group, data in monthly_data.items():
    test = data.loc["2025-09-01":"2026-08-01"]
    print(group, "Actual observations:", test.notna().sum(), "Missing:", test.isna().sum())


# %% Cell 158


corrected_results.to_csv("output/corrected_results.csv", index=False)
comparison_table.to_csv("output/forecast_comparison.csv", index=False)

print("Updated results saved successfully!")


# %% Cell 159


print(forecast_table.columns.tolist())
print(forecast_table.head(3))


# %% Cell 160


forecast_table.to_csv(
    "output/unemployment_forecast_16_19.csv",
    index=True,
    index_label="Date"
)

print("Forecast CSV updated successfully!")


# %% Cell 161


for group in ["16-19", "20-24", "25-34", "55+"]:
    print(group)
    print("age_series:", len(age_series[group]))
    print("df_recent:", len(df_recent[df_recent["age_group"] == group]))
    print()


# %% Cell 162


for group in ["16-19", "20-24", "25-34", "55+"]:
    print(group)
    print("age_series:", age_series[group].index.min(), "to", age_series[group].index.max())

    recent = df_recent[df_recent["age_group"] == group]
    print("df_recent:", recent["observation_date"].min(),
          "to", recent["observation_date"].max())
    print()


# %% Cell 163


for group in ["16-19", "20-24", "25-34", "55+"]:
    dates1 = set(pd.to_datetime(age_series[group].index))
    dates2 = set(pd.to_datetime(
        df_recent.loc[
            df_recent["age_group"] == group,
            "observation_date"
        ]
    ))

    print(group)
    print("Only in age_series:", sorted(dates1 - dates2))
    print("Only in df_recent:", sorted(dates2 - dates1))
    print()


# %% Cell 164


for group in ["16-19", "20-24", "25-34", "55+"]:
    print(group, ":", age_series[group].loc["2025-10-01"])


# %% Cell 165


print("October 2025 values:")
print(df[df["observation_date"] == "2025-10-01"])


# %% Cell 166


for group in ["16-19", "20-24", "25-34", "55+"]:
    print("\nAge Group:", group)
    print(age_series[group].loc["2025-09-01":"2025-11-01"])


# %% Cell 167


for group in ["16-19", "20-24", "25-34", "55+"]:
    print(group)
    print("Actual dates:", age_series[group].iloc[-12:].index)
    print("Predictions:", len(test_predictions[group]))
    print()


# %% Cell 168


import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

for group in ["16-19", "20-24", "25-34", "55+"]:
    actual = age_series[group].iloc[-12:]

    predicted = pd.Series(
        np.asarray(test_predictions[group]),
        index=actual.index
    )

    # Exclude October 2025 (interpolated value)
    actual = actual.drop(pd.Timestamp("2025-10-01"))
    predicted = predicted.drop(pd.Timestamp("2025-10-01"))

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    print(group)
    print("Observations:", len(actual))
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print()


# %% Cell 169


corrected_metrics = {
    "16-19": (0.955, 1.224),
    "20-24": (1.110, 1.232),
    "25-34": (0.321, 0.351),
    "55+": (0.150, 0.179)
}

for group, (mae, rmse) in corrected_metrics.items():
    mask = summary_table["Age Group"] == group
    summary_table.loc[mask, "MAE"] = mae
    summary_table.loc[mask, "RMSE"] = rmse

print(summary_table)


# %% Cell 170


from pathlib import Path

output_folder = Path("output")
output_folder.mkdir(exist_ok=True)

summary_table.to_csv(output_folder / "model_summary.csv", index=False)

print("Corrected model summary saved successfully!")


# %% Cell 171


import pandas as pd

print(pd.read_csv("output/model_summary.csv"))


# %% Cell  




