from hyperspectral_datasets import HyperspectralDataset, get_dates, HyperspectralDatasetRandomSplit, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from hyperspectral_training import hyperspec_train, hyperspec_predict, hyperspec_test, get_trained_model
from hyperspectral_plotting import train_test_plot
from VAE_models import VAE_regressor, hyperspec_VAE
from hyperspectral_training_VAE import get_trained_model_VAE
import pickle
from sklearn.linear_model import LinearRegression,Ridge
from veg_indices_functions import get_indices,NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI
import numpy as np
np.seterr(all="ignore")
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import seaborn as sns

# pre-save combined datasets to disc
import  save_alldates_datasets
import save_alldates_datasets_unscaled


sns.set_theme(style="darkgrid")

all_indices = [NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI]

dates = ("all data", "all data M/J")


rmse_means = {'NDVI': [],'Multi-Index': [],'Ridge': [],'1D-CNN': [],'VAE+MLP': []}
rmse_stds = {'NDVI': [],'Multi-Index': [],'Ridge': [],'1D-CNN': [],'VAE+MLP': []}


savedir = 'figures'
target = 'GrainYield'
n_folds = 5
sampling='split'
nsp=20
for datestr in ['alldates','3yr_sel']:

    # NDVI & Multi-index results
    sensors=['VNIR']

    temp_results = []

    for i in range(n_folds):
        
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','dateunscaled','channelunscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','dateunscaled','channelunscaled',datestr,'test13','fold'+str(i)])
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
                        
        model = get_trained_model(LinearRegression,train_set,indices=[NDVI])
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=[NDVI])

        temp_results.append(test_loss)
    rmse_means['NDVI'].append(np.mean(temp_results))
    rmse_stds['NDVI'].append(np.std(temp_results))
    
    temp_results = []

    for i in range(n_folds):
        
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','dateunscaled','channelunscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','dateunscaled','channelunscaled',datestr,'test13','fold'+str(i)])
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
                        
        model = get_trained_model(LinearRegression,train_set,indices=all_indices)
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=all_indices)

        temp_results.append(test_loss)
    rmse_means['Multi-Index'].append(np.mean(temp_results))
    rmse_stds['Multi-Index'].append(np.std(temp_results))
    
    # ridge & CNN
        
    sensors=['VNIR','SWIR']

    temp_results = []

    for i in range(n_folds):
        
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])
        print(train_name)
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
                        
        model = get_trained_model(Ridge,train_set,indices=[])
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=[])

        temp_results.append(test_loss)
    rmse_means['Ridge'].append(np.mean(temp_results))
    rmse_stds['Ridge'].append(np.std(temp_results))
    
    temp_results = []

    for i in range(n_folds):
        
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])

        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
                        
        model = get_trained_model(OneDConv_regressor,train_set,indices=[])
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=[])

        temp_results.append(test_loss)
    rmse_means['1D-CNN'].append(np.mean(temp_results))
    rmse_stds['1D-CNN'].append(np.std(temp_results))
    
    # VAE-MLP

    sensors=['VNIR']

    temp_results = []

    for i in range(n_folds):
        
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
        
        VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)

        train_set.VAE_encode(VAEmodel)
        test_set.VAE_encode(VAEmodel)

        model = get_trained_model(VAE_regressor,train_set)
        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp)
        print('VAE',datestr,i,test_loss)
        temp_results.append(test_loss)
    rmse_means['VAE+MLP'].append(np.mean(temp_results))
    rmse_stds['VAE+MLP'].append(np.std(temp_results))
    


x = np.arange(len(dates))*1.2  # the label locations
width = 0.2  # the width of the bars
multiplier = 0

fig, ax = plt.subplots(layout='constrained', figsize=(6,4))

for attribute, measurement in rmse_means.items():
    offset = width * multiplier
    rects = ax.bar(x + offset, measurement, width, label=attribute)
    plt.errorbar(x + offset, measurement, yerr=rmse_stds[attribute], fmt='None', elinewidth=1.0,
             ecolor='black', capsize=4, capthick=1.0)
    multiplier += 1

ax.set_ylabel('rmse predicted / actual grain yield (t/ha)')
ax.set_xticks(x + width*2.0, dates)
ax.legend()
ax.set_ylim([0,2.0])

plt.savefig('%s/Fig6a.pdf' % savedir)
plt.show()

# Figure 6

sensors = ['VNIR','SWIR']
i=1
target='GrainYield'
sampling = 'split'
train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])
print(train_name)
with open('datasets/%s.pickle' % train_name,'rb') as handle:
    train_set = pickle.load(handle)
with open('datasets/%s.pickle' % test_name,'rb') as handle:
    test_set = pickle.load(handle)
model = get_trained_model(OneDConv_regressor,train_set)
train_test_plot(train_set, test_set, model, nsplits=20, show=True,title = '1D-CNN: 2021 to 2023, mid-May/June', out_dir = savedir, outname = 'Fig6b',av_by_date=False)
