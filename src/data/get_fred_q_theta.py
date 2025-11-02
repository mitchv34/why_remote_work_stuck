#%%
import pandas_datareader.data as web
import pandas as pd

start = '2018-01-01'
end = '2025-12-31'
series = ['JTSHIL', 'JTSJOL', "UNEMPLOY"]

# Download the data from FRED
data = web.DataReader(series, 'fred', start, end)

# %%
data["q"] = data.JTSHIL / data.JTSJOL
data["theta"] = data.JTSJOL / data.UNEMPLOY

# %%
data_yearly = data[['q', 'theta']].resample('YE').agg(['mean', 'std'])

# Flatten the multi-level column names
data_yearly.columns = ['_'.join(col).strip() for col in data_yearly.columns.values]
data_yearly.rename(columns={'q_mean': 'q', 'theta_mean': 'theta'}, inplace=True)
data_yearly["q_w"] = 1 / data_yearly['q_std']
data_yearly["theta_w"] = 1 / data_yearly['theta_std']
data_yearly.index = data_yearly.index.year

print(data_yearly)
# %%
data_yearly.to_csv("/project/high_tech_ind/searching-flexibility/data/aux/fred_q_theta.csv")

print(pd.read_csv("/project/high_tech_ind/searching-flexibility/data/aux/fred_q_theta.csv"))
# %%
