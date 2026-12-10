from hyperspectral_datasets import get_dates, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from VAE_models import VAE_regressor, hyperspec_VAE
from hyperspectral_training_VAE import get_trained_model_VAE
from hyperspectral_training import hyperspec_test, get_trained_model
from hyperspectral_plotting import train_test_plot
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

dates = ("2021", "2021 M/J","2022", "2022 M/J", "2023", "2023 M/J")


rmse_means = {'NDVI': [],'Multi-Index': [],'Ridge': [],'1D-CNN': [],'VAE+MLP': []}
rmse_stds = {'NDVI': [],'Multi-Index': [],'Ridge': [],'1D-CNN': [],'VAE+MLP': []}

all_means = {'NDVI': {dt:[] for dt in ['2021','2021part','2022','2022part','2023','2023part']},
            'Multi-Index': {dt:[] for dt in ['2021','2021part','2022','2022part','2023','2023part']},
            'Ridge': {dt:[] for dt in ['2021','2021part','2022','2022part','2023','2023part']},
            '1D-CNN': {dt:[] for dt in ['2021','2021part','2022','2022part','2023','2023part']},
            'VAE+MLP': {dt:[] for dt in ['2021','2021part','2022','2022part','2023','2023part']}}


target = 'GrainYield'
n_folds = 5
sampling='split'
nsp=20
for datestr in ['2021','2021part','2022','2022part','2023','2023part']:

    # NDVI & Multi-index results
    sensors=['VNIR']
    
    kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = target, sampling = sampling,scale_by_date = False, scale_by_channel = False)

    temp_results = []

    for i,(train_set,test_set) in enumerate(kfolds):
                        
        model = get_trained_model(LinearRegression,train_set,indices=[NDVI])
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=[NDVI])

        temp_results.append(test_loss)
    rmse_means['NDVI'].append(np.mean(temp_results))
    rmse_stds['NDVI'].append(np.std(temp_results))
    all_means['NDVI'][datestr]=np.array(temp_results)
    temp_results = []

    for i,(train_set,test_set) in enumerate(kfolds):
                        
        model = get_trained_model(LinearRegression,train_set,indices=all_indices)
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=all_indices)

        temp_results.append(test_loss)
    rmse_means['Multi-Index'].append(np.mean(temp_results))
    rmse_stds['Multi-Index'].append(np.std(temp_results))
    all_means['Multi-Index'][datestr]=np.array(temp_results)
    # ridge & CNN
    
    sensors=['VNIR','SWIR']
    
    kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = target, sampling = sampling,scale_by_date = True, scale_by_channel = True)
    
    temp_results = []

    for i,(train_set,test_set) in enumerate(kfolds):
                        
        model = get_trained_model(Ridge,train_set,indices=[])
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=[])

        temp_results.append(test_loss)
    rmse_means['Ridge'].append(np.mean(temp_results))
    rmse_stds['Ridge'].append(np.std(temp_results))
    all_means['Ridge'][datestr]=np.array(temp_results)
    temp_results = []

    for i,(train_set,test_set) in enumerate(kfolds):
                        
        model = get_trained_model(OneDConv_regressor,train_set,indices=[])
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=[])

        temp_results.append(test_loss)
    rmse_means['1D-CNN'].append(np.mean(temp_results))
    rmse_stds['1D-CNN'].append(np.std(temp_results))
    all_means['1D-CNN'][datestr]=np.array(temp_results)
    # VAE-MLP

    sensors=['VNIR']
    
    kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = target, sampling = sampling,scale_by_date = True, scale_by_channel = True)


    temp_results = []

    for i,(train_set,test_set) in enumerate(kfolds):
        
        VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)

        train_set.VAE_encode(VAEmodel)
        test_set.VAE_encode(VAEmodel)

        model = get_trained_model(VAE_regressor,train_set)
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp)

        temp_results.append(test_loss)
    rmse_means['VAE+MLP'].append(np.mean(temp_results))
    rmse_stds['VAE+MLP'].append(np.std(temp_results))
    all_means['VAE+MLP'][datestr]=np.array(temp_results)

from stat_test import t_test_nadeau_bengio_corrected, corrected_paired_ttest
from scipy.stats import t,ttest_rel
import csv
f = open('Fig5_stat_test.csv', 'w', newline='')
writer = csv.writer(f)
writer.writerow(['date set','model 1','model 2','t stat corrected','p-value corrected','ci_low','ci_high'])

done = []

for s1 in all_means.keys():
    for s2 in all_means.keys():
        if s1!=s2 and (s1,s2) not in done and (s2,s1) not in done:
            for dates in all_means[s1].keys():
                
                set1 = all_means[s1][dates]
                set2 = all_means[s2][dates]
                #t_stat,p,df = t_test_nadeau_bengio_corrected(set1,set2)
                #uncor = ttest_rel(set1,set2)
                check = corrected_paired_ttest(set1,set2,288,72)
                writer.writerow([dates,s1,s2,check['t'],check['p'],check['ci_low'],check['ci_high']])
            done.append((s1,s2))
f.close()
