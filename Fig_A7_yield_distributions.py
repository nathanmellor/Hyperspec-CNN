import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

target = 'GrainYield'

df21 = pd.read_csv('data/info/ground_truth_selected_reindexed_2021.csv')



y21 = np.array(df21[target])
P21 = df21['Pesticide regime']
N21 = df21['Nrate']
P21 = P21[~np.isnan(y21)]
N21 = N21[~np.isnan(y21)]
y21 = y21[~np.isnan(y21)]

df22 = pd.read_csv('data/info/ground_truth_selected_reindexed_2022.csv')

y22 = np.array(df22[target])
P22 = df22['Pesticide regime']
N22 = df22['Nrate']
P22 = P22[~np.isnan(y22)]
N22 = N22[~np.isnan(y22)]
y22 = y22[~np.isnan(y22)]

df23 = pd.read_csv('data/info/ground_truth_selected_reindexed_2023.csv')

y23 = np.array(df23[target])
P23 = df23['Pesticide regime']
N23 = df23['Nrate']
P23 = P23[~np.isnan(y23)]
N23 = N23[~np.isnan(y23)]
y23 = y23[~np.isnan(y23)]

print(y21)
print(y22)
print(y23)


y21_hist,bins = np.histogram(y21,bins=np.linspace(0,15,31))
y22_hist,bins = np.histogram(y22,bins=np.linspace(0,15,31))
y23_hist,bins = np.histogram(y23,bins=np.linspace(0,15,31))

plt.plot(bins[:-1],y21_hist,marker = 'o',color='r',label='2021')
plt.plot(bins[:-1],y22_hist,marker = 'x',color='g',label='2022')
plt.plot(bins[:-1],y23_hist,marker = 'v',color='b',label='2023')
plt.xlabel('yield range (t/ha)')
plt.ylabel('plot count')
plt.title('histogram of grain yield per plot by year 2021-2023')
plt.legend()
plt.savefig('figures/yield_histogram_by_year.pdf')
plt.show()



"""
y21_SFP = y21[P21=='SFP']
y21_SFP_hist,bins = np.histogram(y21_SFP,bins=np.linspace(0,15,31))
y22_SFP = y22[P22=='SFP']
y22_SFP_hist,bins = np.histogram(y22_SFP,bins=np.linspace(0,15,31))
y23_SFP = y23[P23=='SFP']
y23_SFP_hist,bins = np.histogram(y23_SFP,bins=np.linspace(0,15,31))

y21_RFP = y21[P21=='RFP']
y21_RFP_hist,bins = np.histogram(y21_RFP,bins=np.linspace(0,15,31))
y22_RFP = y22[P22=='RFP']
y22_RFP_hist,bins = np.histogram(y22_RFP,bins=np.linspace(0,15,31))
y23_RFP = y23[P23=='RFP']
y23_RFP_hist,bins = np.histogram(y23_RFP,bins=np.linspace(0,15,31))

y21_N100 = y21[N21==100]
y21_N100_hist,bins = np.histogram(y21_N100,bins=np.linspace(0,15,31))
y21_N200 = y21[N21==200]
y21_N200_hist,bins = np.histogram(y21_N200,bins=np.linspace(0,15,31))
y21_N350 = y21[N21==350]
y21_N350_hist,bins = np.histogram(y21_N350,bins=np.linspace(0,15,31))

y22_N100 = y22[N22==100]
y22_N100_hist,bins = np.histogram(y22_N100,bins=np.linspace(0,15,31))
y22_N200 = y22[N22==200]
y22_N200_hist,bins = np.histogram(y22_N200,bins=np.linspace(0,15,31))
y22_N350 = y22[N22==350]
y22_N350_hist,bins = np.histogram(y22_N350,bins=np.linspace(0,15,31))

y23_N100 = y23[N23==100]
y23_N100_hist,bins = np.histogram(y23_N100,bins=np.linspace(0,15,31))
y23_N200 = y23[N23==200]
y23_N200_hist,bins = np.histogram(y23_N200,bins=np.linspace(0,15,31))
y23_N350 = y23[N23==350]
y23_N350_hist,bins = np.histogram(y23_N350,bins=np.linspace(0,15,31))

plt.figure(figsize=(18,10))
plt.subplot(2,3,1)
plt.title('2021')
plt.plot(bins[:-1]-0.25,y21_SFP_hist,marker = 'o',color='r',label='SFP')
plt.plot(bins[:-1]-0.25,y21_RFP_hist,marker = 'x',color='g',label='RFP')
plt.ylabel('plot count')
#plt.legend()
plt.subplot(2,3,2)
plt.title('2022')
plt.plot(bins[:-1]-0.25,y22_SFP_hist,marker = 'o',color='r',label='SFP')
plt.plot(bins[:-1]-0.25,y22_RFP_hist,marker = 'x',color='g',label='RFP')
#plt.legend()
plt.subplot(2,3,3)
plt.title('2022')
plt.plot(bins[:-1]-0.25,y23_SFP_hist,marker = 'o',color='r',label='SFP')
plt.plot(bins[:-1]-0.25,y23_RFP_hist,marker = 'x',color='g',label='RFP')
plt.legend()
plt.subplot(2,3,4)
plt.plot(bins[:-1]-0.25,y21_N100_hist,marker = 'o',color='r',label='N100')
plt.plot(bins[:-1]-0.25,y21_N200_hist,marker = 'x',color='g',label='N200')
plt.plot(bins[:-1]-0.25,y21_N350_hist,marker = 'v',color='b',label='N350')
plt.ylabel('plot count')
plt.xlabel('yield range (t/ha)')
#plt.legend()
plt.subplot(2,3,5)
plt.plot(bins[:-1]-0.25,y22_N100_hist,marker = 'o',color='r',label='N100')
plt.plot(bins[:-1]-0.25,y22_N200_hist,marker = 'x',color='g',label='N200')
plt.plot(bins[:-1]-0.25,y22_N350_hist,marker = 'v',color='b',label='N350')
plt.xlabel('yield range (t/ha)')
#plt.legend()
plt.subplot(2,3,6)
plt.plot(bins[:-1]-0.25,y23_N100_hist,marker = 'o',color='r',label='N100')
plt.plot(bins[:-1]-0.25,y23_N200_hist,marker = 'x',color='g',label='N200')
plt.plot(bins[:-1]-0.25,y23_N350_hist,marker = 'v',color='b',label='N350')
plt.xlabel('yield range (t/ha)')
plt.legend()
plt.savefig('info/yield_histogram_by_year_and_treatment.png')
#plt.show()

import csv
f = open('info/yield_distributions.csv', 'w', newline='')
writer = csv.writer(f)
writer.writerow(['year','subset','mean','st dev'])
writer.writerow(['2021','all',np.mean(y21),np.std(y21)])
writer.writerow(['2022','all',np.mean(y22),np.std(y22)])
writer.writerow(['2023','all',np.mean(y23),np.std(y23)])
writer.writerow(['2021','SFP',np.mean(y21_SFP),np.std(y21_SFP)])
writer.writerow(['2022','SFP',np.mean(y22_SFP),np.std(y22_SFP)])
writer.writerow(['2023','SFP',np.mean(y23_SFP),np.std(y23_SFP)])
writer.writerow(['2021','RFP',np.mean(y21_RFP),np.std(y21_RFP)])
writer.writerow(['2022','RFP',np.mean(y22_RFP),np.std(y22_RFP)])
writer.writerow(['2023','RFP',np.mean(y23_RFP),np.std(y23_RFP)])
writer.writerow(['2021','N100',np.mean(y21_N100),np.std(y21_N100)])
writer.writerow(['2021','N200',np.mean(y21_N200),np.std(y21_N200)])
writer.writerow(['2021','N350',np.mean(y21_N350),np.std(y21_N350)])
writer.writerow(['2022','N100',np.mean(y22_N100),np.std(y22_N100)])
writer.writerow(['2022','N200',np.mean(y22_N200),np.std(y22_N200)])
writer.writerow(['2022','N350',np.mean(y22_N350),np.std(y22_N350)])
writer.writerow(['2023','N100',np.mean(y23_N100),np.std(y23_N100)])
writer.writerow(['2023','N200',np.mean(y23_N200),np.std(y23_N200)])
writer.writerow(['2023','N350',np.mean(y23_N350),np.std(y23_N350)])
f.close()

print(np.percentile(y21,33.33),np.percentile(y21,66.67))
print(np.percentile(y22,33.33),np.percentile(y22,66.67))
print(np.percentile(y23,33.33),np.percentile(y23,66.67))
print(np.percentile(y22,25),np.percentile(y22,50),np.percentile(y22,75))
"""
