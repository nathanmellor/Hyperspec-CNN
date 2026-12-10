from hyperspectral_datasets import HyperspectralDataset,get_dates
from hyperspectral_training import get_trained_model, hyperspec_test,hyperspec_adjust_y_splits_dates, hyperspec_predict, hyperspec_predict_2
from hyperspectral_models import OneDConv_regressor
from hyperspectral_plotting import three_season_plot
from VAE_models import VAE_regressor, hyperspec_VAE
from hyperspectral_training_VAE import get_trained_model_VAE
from sklearn.linear_model import LinearRegression,Ridge
from veg_indices_functions import get_indices,NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI
import numpy as np
import copy
from stat_test import metrics, bootstrap_ci
np.seterr(all="ignore")
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="darkgrid")


target = 'GrainYield'

all_indices = [NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI]

all_metrics = ['n','rmse','mae','bias','r2']
all_results = {}
            
dates = get_dates('VNIR')
sensors = ['VNIR']
sampling = 'split'
nsp=20
for datestr,teststr in [('2022part_2023part','2021part'),('2021part_2023part','2022part'),('2021part_2022part','2023part')]:
    all_results[teststr]={}

    print(teststr)
    

    train_set = HyperspectralDataset(datestr, sensors = sensors, target = target, sampling = sampling,scale_by_date = False, scale_by_channel = False)
    test_set = HyperspectralDataset(teststr, sensors = sensors, target = target, sampling = sampling,scale_by_date = False, scale_by_channel = False)

    model = get_trained_model(LinearRegression,train_set,indices=all_indices)
    


    y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp,ndates=len(dates[teststr]), indices=all_indices)
    # get metrics
    temp_mets = metrics(y_vals,y_pred)
    all_results[teststr]['Multi-Index']={}
    for metname,metval in temp_mets.items():
        all_results[teststr]['Multi-Index'][metname]=metval
    ci_rmse = bootstrap_ci(y_vals,y_pred,metric='rmse')
    ci_bias = bootstrap_ci(y_vals,y_pred,metric='bias')
    all_results[teststr]['Multi-Index']['ci_rmse_lower']=ci_rmse[0]
    all_results[teststr]['Multi-Index']['ci_rmse_upper']=ci_rmse[1]
    all_results[teststr]['Multi-Index']['ci_bias_lower']=ci_bias[0]
    all_results[teststr]['Multi-Index']['ci_bias_upper']=ci_bias[1]

    
    train_set = HyperspectralDataset(datestr, sensors = sensors, target = target, sampling = sampling)
    test_set = HyperspectralDataset(teststr, sensors = sensors, target = target, sampling = sampling)
    
    model = get_trained_model(Ridge,train_set)
    

    y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp,ndates=len(dates[teststr]))
    # get metrics
    temp_mets = metrics(y_vals,y_pred)
    all_results[teststr]['Ridge']={}
    for metname,metval in temp_mets.items():
        all_results[teststr]['Ridge'][metname]=metval
    ci_rmse = bootstrap_ci(y_vals,y_pred,metric='rmse')
    ci_bias = bootstrap_ci(y_vals,y_pred,metric='bias')
    
    all_results[teststr]['Ridge']['ci_rmse_lower']=ci_rmse[0]
    all_results[teststr]['Ridge']['ci_rmse_upper']=ci_rmse[1]
    all_results[teststr]['Ridge']['ci_bias_lower']=ci_bias[0]
    all_results[teststr]['Ridge']['ci_bias_upper']=ci_bias[1]
    
    model = get_trained_model(OneDConv_regressor,train_set)

    nsp=1 if sampling == 'full' else 20
    y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp,ndates=len(dates[teststr]))
    # get metrics
    temp_mets = metrics(y_vals,y_pred)
    all_results[teststr]['1D-CNN']={}
    for metname,metval in temp_mets.items():
        all_results[teststr]['1D-CNN'][metname]=metval
    ci_rmse = bootstrap_ci(y_vals,y_pred,metric='rmse')
    ci_bias = bootstrap_ci(y_vals,y_pred,metric='bias')
    
    all_results[teststr]['1D-CNN']['ci_rmse_lower']=ci_rmse[0]
    all_results[teststr]['1D-CNN']['ci_rmse_upper']=ci_rmse[1]
    all_results[teststr]['1D-CNN']['ci_bias_lower']=ci_bias[0]
    all_results[teststr]['1D-CNN']['ci_bias_upper']=ci_bias[1]
    
    VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
    train_set.VAE_encode(VAEmodel)
    test_set.VAE_encode(VAEmodel)
    model = get_trained_model(VAE_regressor,train_set)

    y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp,ndates=len(dates[teststr]))
    # get metrics
    temp_mets = metrics(y_vals,y_pred)
    all_results[teststr]['VAE+MLP']={}
    for metname,metval in temp_mets.items():
        all_results[teststr]['VAE+MLP'][metname]=metval
    ci_rmse = bootstrap_ci(y_vals,y_pred,metric='rmse')
    ci_bias = bootstrap_ci(y_vals,y_pred,metric='bias')
    
    all_results[teststr]['VAE+MLP']['ci_rmse_lower']=ci_rmse[0]
    all_results[teststr]['VAE+MLP']['ci_rmse_upper']=ci_rmse[1]
    all_results[teststr]['VAE+MLP']['ci_bias_lower']=ci_bias[0]
    all_results[teststr]['VAE+MLP']['ci_bias_upper']=ci_bias[1]
import csv
f = open('Fig7_stat_metrics.csv', 'w', newline='')
writer = csv.writer(f)
writer.writerow(['date set','model','n','rmse','ci_rmse_lower','ci_rmse_upper','MAE','r2','bias','ci_bias_lower','ci_bias_upper'])

for date,r1 in all_results.items():
    for model,r2 in r1.items():
        newrow = [date,model,r2['n'], r2['rmse'],r2['ci_rmse_lower'],r2['ci_rmse_upper'],r2['mae'],r2['r2'],r2['bias'],r2['ci_bias_lower'],r2['ci_bias_upper']]
        writer.writerow(newrow)

f.close()
