from hyperspectral_datasets import get_dates, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from VAE_models import VAE_regressor, hyperspec_VAE
from hyperspectral_training_VAE import get_trained_model_VAE
from hyperspectral_training import hyperspec_test, get_trained_model, hyperspec_predict_2
from hyperspectral_plotting import train_test_plot
from stat_test import metrics
import pickle
from sklearn.linear_model import LinearRegression,Ridge
from veg_indices_functions import get_indices,NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI
import numpy as np
np.seterr(all="ignore")
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="darkgrid")

all_indices = [NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI]

all_metrics = ['n','rmse','mae','bias','r2']
all_results = {}

target = 'GrainYield'
n_folds = 5
sampling='split'
nsp=20
for datestr in ['2021','2021part','2022','2022part','2023','2023part']:
    all_results[datestr]={}
    print(datestr)
    # NDVI & Multi-index results
    sensors=['VNIR']


    kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = target, sampling = sampling,scale_by_date = False, scale_by_channel = False)

    all_results[datestr]['NDVI']={met:[] for met in all_metrics}
    for i,(train_set,test_set) in enumerate(kfolds):
                        
        model = get_trained_model(LinearRegression,train_set,indices=[NDVI])

        y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp, indices=[NDVI])
        # get metrics
        temp_mets = metrics(y_vals,y_pred)
        for metname,metval in temp_mets.items():
            all_results[datestr]['NDVI'][metname].append(metval)

    all_results[datestr]['Multi-Index']={met:[] for met in all_metrics}
    for i,(train_set,test_set) in enumerate(kfolds):
                        
        model = get_trained_model(LinearRegression,train_set,indices=all_indices)

        y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp, indices=all_indices)
        # get metrics
        temp_mets = metrics(y_vals,y_pred)
        for metname,metval in temp_mets.items():
            all_results[datestr]['Multi-Index'][metname].append(metval)
            
    # ridge & CNN
    sensors=['VNIR','SWIR']

    
    kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = target, sampling = sampling,scale_by_date = True, scale_by_channel = True)
    
    all_results[datestr]['Ridge']={met:[] for met in all_metrics}

    for i,(train_set,test_set) in enumerate(kfolds):
                        
        model = get_trained_model(Ridge,train_set)
        
        y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp)
        # get metrics
        temp_mets = metrics(y_vals,y_pred)
        for metname,metval in temp_mets.items():
            all_results[datestr]['Ridge'][metname].append(metval)

    all_results[datestr]['1D-CNN']={met:[] for met in all_metrics}

    for i,(train_set,test_set) in enumerate(kfolds):
                        
        model = get_trained_model(OneDConv_regressor,train_set)
        
        y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp)
        # get metrics
        temp_mets = metrics(y_vals,y_pred)
        for metname,metval in temp_mets.items():
            all_results[datestr]['1D-CNN'][metname].append(metval)

    # VAE-MLP

    sensors=['VNIR']
    
    kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = target, sampling = sampling,scale_by_date = True, scale_by_channel = True)

    all_results[datestr]['VAE+MLP']={met:[] for met in all_metrics}

    for i,(train_set,test_set) in enumerate(kfolds):
        
        VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)

        train_set.VAE_encode(VAEmodel)
        test_set.VAE_encode(VAEmodel)

        model = get_trained_model(VAE_regressor,train_set)
        
        y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp)
        # get metrics
        temp_mets = metrics(y_vals,y_pred)
        for metname,metval in temp_mets.items():
            all_results[datestr]['VAE+MLP'][metname].append(metval)

print(all_results)


import csv
f = open('Fig5_stat_metrics.csv', 'w', newline='')
writer = csv.writer(f)
writer.writerow(['date set','model','n','rmse','rmse sd','MAE','MAE sd','r2','r2 sd','bias','bias sd'])

for date,r1 in all_results.items():
    for model,r2 in r1.items():
        newrow = [date,model,np.mean(r2['n']), np.mean(r2['rmse']), np.std(r2['rmse']),np.mean(r2['mae']), np.std(r2['mae']),
                    np.mean(r2['r2']), np.std(r2['r2']),np.mean(r2['bias']), np.std(r2['bias'])]
        writer.writerow(newrow)

f.close()

