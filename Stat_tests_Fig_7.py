from hyperspectral_datasets import HyperspectralDataset,get_dates
from hyperspectral_training import get_trained_model, hyperspec_test,hyperspec_adjust_y_splits_dates, hyperspec_predict
from hyperspectral_models import OneDConv_regressor
from hyperspectral_plotting import three_season_plot
from VAE_models import VAE_regressor, hyperspec_VAE
from hyperspectral_training_VAE import get_trained_model_VAE
from sklearn.linear_model import LinearRegression,Ridge
from veg_indices_functions import get_indices,NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI
import numpy as np
import copy
np.seterr(all="ignore")
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="darkgrid")


target = 'GrainYield'

all_indices = [NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI]

rmse_means = {'Multi-Index': [],'Ridge': [],'1D-CNN': [],'VAE+MLP': []}
all_means = {'Multi-Index': {'2021part':[],'2022part':[],'2023part':[]},
            'Ridge': {'2021part':[],'2022part':[],'2023part':[]},
            '1D-CNN': {'2021part':[],'2022part':[],'2023part':[]},
            'VAE+MLP': {'2021part':[],'2022part':[],'2023part':[]}}
all_y = {'Multi-Index': {'2021part':[],'2022part':[],'2023part':[]},
            'Ridge': {'2021part':[],'2022part':[],'2023part':[]},
            '1D-CNN': {'2021part':[],'2022part':[],'2023part':[]},
            'VAE+MLP': {'2021part':[],'2022part':[],'2023part':[]}}
            
all_pred = {'Multi-Index': {'2021part':[],'2022part':[],'2023part':[]},
            'Ridge': {'2021part':[],'2022part':[],'2023part':[]},
            '1D-CNN': {'2021part':[],'2022part':[],'2023part':[]},
            'VAE+MLP': {'2021part':[],'2022part':[],'2023part':[]}}
            
dates = get_dates('VNIR')
sensors = ['VNIR']
sampling = 'split'
nsp=20

for datestr,teststr in [('2022part_2023part','2021part'),('2021part_2023part','2022part'),('2021part_2022part','2023part')]:

    
    train_set = HyperspectralDataset(datestr, sensors = sensors, target = target, sampling = sampling,scale_by_date = False, scale_by_channel = False)
    test_set = HyperspectralDataset(teststr, sensors = sensors, target = target, sampling = sampling,scale_by_date = False, scale_by_channel = False)

    model = get_trained_model(LinearRegression,train_set,indices=all_indices)
    
    test_loss = hyperspec_test(model, test_set,nsplits=nsp,ndates=len(dates[teststr]),indices=all_indices)
    rmse_means['Multi-Index'].append(test_loss)
    
    x_vals = get_indices(test_set[:][0],all_indices)
    y_pred_all = model.predict(x_vals)


    y_vals = hyperspec_adjust_y_splits_dates(test_set[:][1],nsplits=nsp,ndates=len(dates[teststr]))
    y_pred = hyperspec_adjust_y_splits_dates(y_pred_all,nsplits=nsp,ndates=len(dates[teststr]))
    
    errors = (y_vals-y_pred)**2

    all_means['Multi-Index'][teststr]=errors
    all_y['Multi-Index'][teststr]=y_vals
    all_pred['Multi-Index'][teststr]=y_pred

    
    train_set = HyperspectralDataset(datestr, sensors = sensors, target = target, sampling = sampling)
    test_set = HyperspectralDataset(teststr, sensors = sensors, target = target, sampling = sampling)
    
    model = get_trained_model(Ridge,train_set)
    
                    
    test_loss = hyperspec_test(model, test_set,nsplits=nsp,ndates=len(dates[teststr]))
    rmse_means['Ridge'].append(test_loss)
    
    y_pred_all = model.predict(test_set[:][0])

    y_vals = hyperspec_adjust_y_splits_dates(test_set[:][1],nsplits=nsp,ndates=len(dates[teststr]))
    y_pred = hyperspec_adjust_y_splits_dates(y_pred_all,nsplits=nsp,ndates=len(dates[teststr]))
    
    errors = (y_vals-y_pred)**2
    all_means['Ridge'][teststr]=errors
    all_y['Ridge'][teststr]=y_vals
    all_pred['Ridge'][teststr]=y_pred
    model = get_trained_model(OneDConv_regressor,train_set)

                    
    test_loss = hyperspec_test(model, test_set,nsplits=nsp,ndates=len(dates[teststr]))
    rmse_means['1D-CNN'].append(test_loss)
    
    y_pred = hyperspec_predict(model, test_set, nsplits=nsp, ndates=len(dates[teststr]))
    y_vals = hyperspec_adjust_y_splits_dates(test_set[:][1],nsplits=nsp, ndates=len(dates[teststr]))
    errors = (y_vals-y_pred)**2
    all_means['1D-CNN'][teststr]=errors
    all_y['1D-CNN'][teststr]=y_vals
    all_pred['1D-CNN'][teststr]=y_pred
    
    VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
    train_set.VAE_encode(VAEmodel)
    test_set.VAE_encode(VAEmodel)
    model = get_trained_model(VAE_regressor,train_set)
    test_loss = hyperspec_test(model, test_set,nsplits=nsp,ndates=len(dates[teststr]))
    rmse_means['VAE+MLP'].append(test_loss)

    y_pred = hyperspec_predict(model, test_set, nsplits=nsp, ndates=len(dates[teststr]))
    y_vals = hyperspec_adjust_y_splits_dates(test_set[:][1],nsplits=nsp, ndates=len(dates[teststr]))
    errors = (y_vals-y_pred)**2
    all_means['VAE+MLP'][teststr]=errors
    all_y['VAE+MLP'][teststr]=y_vals
    all_pred['VAE+MLP'][teststr]=y_pred


from stat_test import t_test_nadeau_bengio_corrected,t_test_paired, t_test_welch, bootstrap_ci
from scipy.stats import t,ttest_rel
import csv
f = open('Fig7_stat_test.csv', 'w', newline='')
writer = csv.writer(f)
writer.writerow(['date set','model 1','model 2','t stat','p-value','df','ci_low','ci_high'])

done = []

for s1 in all_means.keys():
    for s2 in all_means.keys():
        if s1!=s2 and (s1,s2) not in done and (s2,s1) not in done:
            for dates in all_means[s1].keys():
                
                set1 = all_means[s1][dates]
                set2 = all_means[s2][dates]
                y_actual = all_y[s1][dates]
                y_1 = all_pred[s1][dates]
                y_2 = all_pred[s2][dates]
                #t_stat,p,df = t_test_welch(set1,set2)

                uncor = ttest_rel(set1,set2)
                ci = bootstrap_ci(y_actual,y_1,pred_b=y_2)

                writer.writerow([dates,s1,s2,uncor.statistic,uncor.pvalue,uncor.df,ci[0],ci[1]])

            done.append((s1,s2))

