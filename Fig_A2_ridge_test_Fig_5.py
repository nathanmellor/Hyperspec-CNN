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


rmse_means = {'alpha=0.03': [],'alpha=0.1': [],'alpha=0.3': [],'alpha=1.0': [],'alpha=3.0': []}
rmse_stds = {'alpha=0.03': [],'alpha=0.1': [],'alpha=0.3': [],'alpha=1.0': [],'alpha=3.0': []}

for k in rmse_means.keys():
    alpha=float(k.split('=')[-1])
    print(alpha)


savedir = 'figures'
target = 'GrainYield'
n_folds = 5

for datestr in ['2021','2021part','2022','2022part','2023','2023part']:
    
    # ridge & CNN
    
    sensors=['VNIR','SWIR']
    sampling='split'
    
    kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = target, sampling = sampling,scale_by_date = True, scale_by_channel = True)
    
    for k in rmse_means.keys():
        alpha=float(k.split('=')[-1])
        temp_results = []

        for i,(train_set,test_set) in enumerate(kfolds):
                            
            model = get_trained_model(Ridge,train_set,indices=[],alpha=alpha)
            
            nsp=1 if sampling == 'full' else 20
            
            test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=[])

            temp_results.append(test_loss)
        rmse_means[k].append(np.mean(temp_results))
        rmse_stds[k].append(np.std(temp_results))
    
    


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
plt.savefig('%s/Ridge_test_Fig5a.pdf' % savedir)
plt.show()


