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


savedir = 'figures'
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
    
    temp_results = []

    for i,(train_set,test_set) in enumerate(kfolds):
                        
        model = get_trained_model(LinearRegression,train_set,indices=all_indices)
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=all_indices)

        temp_results.append(test_loss)
    rmse_means['Multi-Index'].append(np.mean(temp_results))
    rmse_stds['Multi-Index'].append(np.std(temp_results))
    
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
    
    temp_results = []

    for i,(train_set,test_set) in enumerate(kfolds):
                        
        model = get_trained_model(OneDConv_regressor,train_set,indices=[])
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=[])

        temp_results.append(test_loss)
    rmse_means['1D-CNN'].append(np.mean(temp_results))
    rmse_stds['1D-CNN'].append(np.std(temp_results))

    # VAE-MLP

    sensors=['VNIR']
    sampling='split'
    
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
    


x = np.arange(len(dates))*1.2  # the label locations
width = 0.2  # the width of the bars
multiplier = 0

fig, ax = plt.subplots(layout='constrained', figsize=(8,4))

for attribute, measurement in rmse_means.items():
    offset = width * multiplier
    rects = ax.bar(x + offset, measurement, width, label=attribute)
    plt.errorbar(x + offset, measurement, yerr=rmse_stds[attribute], fmt='None', elinewidth=1.0,
             ecolor='black', capsize=2, capthick=1.0)
    #ax.bar_label(rects, padding=3)
    multiplier += 1

ax.set_ylabel('rmse predicted / actual grain yield (t/ha)')
ax.set_xticks(x + width*2.0, dates)
ax.legend()
plt.savefig('%s/Fig5a.pdf' % savedir)
plt.show()

# Figure 5

kfolds = HyperspectralDatasetKFolds(n_folds,'2022', sensors = ['VNIR','SWIR'], target = target, sampling = 'split')
train_set, test_set = kfolds[1]
model = get_trained_model(OneDConv_regressor,train_set)
train_test_plot(train_set, test_set, model, nsplits=20, show=True,title = '1D-CNN: 2022, all dates', out_dir = savedir, outname = 'Fig5b',av_by_date=False)

kfolds = HyperspectralDatasetKFolds(n_folds,'2022part', sensors = ['VNIR','SWIR'], target = target, sampling = 'split')
train_set, test_set = kfolds[1]
model = get_trained_model(OneDConv_regressor,train_set)
train_test_plot(train_set, test_set, model, nsplits=20, show=True,title = '1D-CNN: 2022, mid-May/June', out_dir = savedir, outname = 'Fig5c',av_by_date=False)
