import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 2021
season_dates21 = ['27052021','08062021','15062021','16062021','09072021']
sowing_date21 = '2020-09-28'

# 2022
season_dates22 = ['14042022','18042022','26042022','03052022','14052022','02062022','14062022','21062022','08072022']
sowing_date22 = '2021-09-25'

# 2023
season_dates23 = ['21022023','04042023','16042023','26042023','29042023','07052023','14052023','18052023','24052023','28052023','03062023','08062023','14062023','23062023','28062023','07072023']
sowing_date23 = '2022-09-30'

def get_thermal_array(season_dates,sowing_date):
    gdd_df = pd.read_excel("data/info/GDD spreadsheet 2010 to 2024.xlsx") # NM altered
    gdd_df.drop(index=gdd_df.index[0], axis=0, inplace=True)
    gdd_df['day'] = gdd_df['day'].apply(
        lambda x: str(x).removesuffix(' 00:00:00'))

    for sss in gdd_df['day']:
        if '/' in sss:
            gdd_df['day'] = gdd_df['day'].replace(sss, datetime.strptime(
                sss, "%d/%m/%Y").strftime("%Y-%m-%d"))
        if '-' in sss:
            gdd_df['day'] = gdd_df['day'].replace(sss, datetime.strptime(
                sss, "%Y-%m-%d").strftime("%Y-%m-%d"))
            

    gdd_df.loc[gdd_df['Unnamed: 10'] < 0,'Unnamed: 10'] = 0 # NM altered

    res_date = [datetime.strptime(s, "%d%m%Y").date() for s in season_dates]

    df_inv_str_index1 = list(
            map(lambda x: datetime.strftime(x, '%Y-%m-%d'), res_date))

    mean_temp_df = gdd_df[gdd_df['day'].isin(df_inv_str_index1)]

    first_record_idx = np.where(gdd_df['day'] == mean_temp_df['day'].iloc[0])
    first_record_idx = int(first_record_idx[0][0]) + 1 #NM altered

    mean_temp_df_index_array = np.array(mean_temp_df.index)
    mean_temp_df_index_array_ = mean_temp_df_index_array-1

    start_index = mean_temp_df_index_array[0]
    idx_arr_short = mean_temp_df.index-start_index

    full_thermal_df = gdd_df[mean_temp_df_index_array_[
        0]:mean_temp_df_index_array_[-1]+1]

    temp_col = full_thermal_df['Unnamed: 10']

    sowing_idx = np.where(gdd_df['day'] == sowing_date)[0][0]

    diff_array = np.array(
        gdd_df['Unnamed: 10'][sowing_idx:first_record_idx])


    sum_diff = sum(diff_array)
    diff = sum_diff
    thermal_array_full = []
    thermal_array_full.insert(0, sum_diff)
    for t in temp_col[1:]:
        diff += t
        thermal_array_full.append(round(diff, 1))
    thermal_array_full = np.array(thermal_array_full)

    thermal_array = np.array([round(thermal_array_full[x], 1)
                                for x in idx_arr_short])
    return thermal_array

ta21 = get_thermal_array(season_dates21,sowing_date21)
ta22 = get_thermal_array(season_dates22,sowing_date22)
ta23 = get_thermal_array(season_dates23,sowing_date23)

print(ta21)
print(ta22)
print(ta23)

season_dates21 = [d[:-4] for d in season_dates21]
season_dates22 = [d[:-4] for d in season_dates22]
season_dates23 = [d[:-4] for d in season_dates23]
dates21 = [datetime.strptime(d,'%d%m').date() for d in season_dates21]
dates22 = [datetime.strptime(d,'%d%m').date() for d in season_dates22]
dates23 = [datetime.strptime(d,'%d%m').date() for d in season_dates23]

plt.plot(dates21,ta21,'rx',label='2021')
plt.plot(dates22,ta22,'gx',label='2022')
plt.plot(dates23,ta23,'bx',label='2023')
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=14))
from datetime import date
plt.fill_between([date(1900,5,13),date(1900,6,30)], 0, 2700, color='green', alpha=0.1 )
plt.fill_between([dates23[0],dates21[-1]], 1700, 2500, color='yellow', alpha=0.1 )
plt.legend()
plt.xlabel('flight date (within year)')
plt.ylabel('thermal time post-sowing (GDD)')
plt.savefig('figures/thermal_time_vs_flight_dates.pdf')
plt.show()

print(dates23)

