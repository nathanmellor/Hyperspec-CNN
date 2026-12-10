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
sns.set_theme(style="darkgrid")

# pre-save combined datasets to disc
import  save_alldates_datasets
import save_alldates_datasets_unscaled

all_indices = [NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI]

dates = ("all data", "all data M/J")



rmse_means = {'alpha=0.03': [],'alpha=0.1': [],'alpha=0.3': [],'alpha=1.0': [],'alpha=3.0': []}
rmse_stds = {'alpha=0.03': [],'alpha=0.1': [],'alpha=0.3': [],'alpha=1.0': [],'alpha=3.0': []}

savedir = 'figures'
target = 'GrainYield'
n_folds = 5

for datestr in ['alldates','3yr_sel']:

    
    # ridge & CNN
        
    sensors=['VNIR','SWIR']
    sampling='split'
    

    for k in rmse_means.keys():
        alpha=float(k.split('=')[-1])
        temp_results = []

        for i in range(n_folds):
            
            train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
            test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])
            print(train_name)
            with open('datasets/%s.pickle' % train_name,'rb') as handle:
                train_set = pickle.load(handle)
            with open('datasets/%s.pickle' % test_name,'rb') as handle:
                test_set = pickle.load(handle)
                            
            model = get_trained_model(Ridge,train_set,indices=[],alpha=alpha)
            
            nsp=1 if sampling == 'full' else 20
            
            test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=[])

            temp_results.append(test_loss)
        rmse_means[k].append(np.mean(temp_results))
        rmse_stds[k].append(np.std(temp_results))
    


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

plt.savefig('%s/Ridge_test_Fig6a.pdf' % savedir)
plt.show()

