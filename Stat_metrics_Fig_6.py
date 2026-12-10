from hyperspectral_datasets import HyperspectralDataset, get_dates, HyperspectralDatasetRandomSplit, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from hyperspectral_training import hyperspec_train, hyperspec_predict, hyperspec_test, get_trained_model, hyperspec_predict_2
from hyperspectral_plotting import train_test_plot
from VAE_models import VAE_regressor, hyperspec_VAE
from hyperspectral_training_VAE import get_trained_model_VAE
import pickle
from stat_test import metrics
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

for datestr in ['alldates','3yr_sel']:
    all_results[datestr]={}
    print(datestr)
    # NDVI & Multi-index results
    sensors=['VNIR']
    sampling='split'


    all_results[datestr]['NDVI']={met:[] for met in all_metrics}

    for i in range(n_folds):
        
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','dateunscaled','channelunscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','dateunscaled','channelunscaled',datestr,'test13','fold'+str(i)])
        print(train_name)
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)

                        
        model = get_trained_model(LinearRegression,train_set,indices=[NDVI])
        
        nsp=1 if sampling == 'full' else 20
        y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp, indices=[NDVI])
        # get metrics
        temp_mets = metrics(y_vals,y_pred)
        for metname,metval in temp_mets.items():
            all_results[datestr]['NDVI'][metname].append(metval)

    all_results[datestr]['Multi-Index']={met:[] for met in all_metrics}
    for i in range(n_folds):
        
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','dateunscaled','channelunscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','dateunscaled','channelunscaled',datestr,'test13','fold'+str(i)])
        print(train_name)
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
                        
        model = get_trained_model(LinearRegression,train_set,indices=all_indices)
        
        nsp=1 if sampling == 'full' else 20
        y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp, indices=all_indices)
        # get metrics
        temp_mets = metrics(y_vals,y_pred)
        for metname,metval in temp_mets.items():
            all_results[datestr]['Multi-Index'][metname].append(metval)
            
            
    # ridge & CNN
        
    sensors=['VNIR','SWIR']
    sampling='split'
    

    all_results[datestr]['Ridge']={met:[] for met in all_metrics}

    for i in range(n_folds):
        
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])
        print(train_name)
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
                        
        model = get_trained_model(Ridge,train_set,indices=[])
        
        nsp=1 if sampling == 'full' else 20
        y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp)
        # get metrics
        temp_mets = metrics(y_vals,y_pred)
        for metname,metval in temp_mets.items():
            all_results[datestr]['Ridge'][metname].append(metval)

    all_results[datestr]['1D-CNN']={met:[] for met in all_metrics}

    for i in range(n_folds):
        
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])
        print(train_name)
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
                        
        model = get_trained_model(OneDConv_regressor,train_set,indices=[])
        
        nsp=1 if sampling == 'full' else 20
        y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp)
        # get metrics
        temp_mets = metrics(y_vals,y_pred)
        for metname,metval in temp_mets.items():
            all_results[datestr]['1D-CNN'][metname].append(metval)
            
    # VAE-MLP

    sensors=['VNIR']
    sampling='split'
    

    all_results[datestr]['VAE+MLP']={met:[] for met in all_metrics}

    for i in range(n_folds):
        
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])
        print(train_name)
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
        
        VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)

        train_set.VAE_encode(VAEmodel)
        test_set.VAE_encode(VAEmodel)

        model = get_trained_model(VAE_regressor,train_set)
        
        nsp=1 if sampling == 'full' else 20
        y_pred, y_vals = hyperspec_predict_2(model, test_set, nsplits=nsp)
        # get metrics
        temp_mets = metrics(y_vals,y_pred)
        for metname,metval in temp_mets.items():
            all_results[datestr]['VAE+MLP'][metname].append(metval)


import csv
f = open('Fig6_stat_metrics.csv', 'w', newline='')
writer = csv.writer(f)
writer.writerow(['date set','model','n','rmse','rmse sd','MAE','MAE sd','r2','r2 sd','bias','bias sd'])

for date,r1 in all_results.items():
    for model,r2 in r1.items():
        newrow = [date,model,np.mean(r2['n']), np.mean(r2['rmse']), np.std(r2['rmse']),np.mean(r2['mae']), np.std(r2['mae']),
                    np.mean(r2['r2']), np.std(r2['r2']),np.mean(r2['bias']), np.std(r2['bias'])]
        writer.writerow(newrow)

f.close()
