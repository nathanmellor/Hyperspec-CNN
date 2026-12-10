from hyperspectral_datasets import HyperspectralDataset,get_dates
from hyperspectral_training import get_trained_model, hyperspec_test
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

savedir = 'figures'

target = 'GrainYield'

all_indices = [NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI]

rmse_means = {'Multi-Index': [],'Ridge': [],'1D-CNN': [],'VAE+MLP': []}


dates = get_dates('VNIR')
sensors = ['VNIR']
sampling = 'split'
nsp=20

for datestr,teststr in [('2022part_2023part','2021part'),('2021part_2023part','2022part'),('2021part_2022part','2023part')]:
    # MI
    train_set = HyperspectralDataset(datestr, sensors = sensors, target = target, sampling = sampling,scale_by_date = False, scale_by_channel = False)
    test_set = HyperspectralDataset(teststr, sensors = sensors, target = target, sampling = sampling,scale_by_date = False, scale_by_channel = False)
    
    model = get_trained_model(LinearRegression,train_set,indices=all_indices)
                    
    test_loss = hyperspec_test(model, test_set,nsplits=nsp,ndates=len(dates[teststr]),indices=all_indices)
    rmse_means['Multi-Index'].append(test_loss)
    
    # ridge
    train_set = HyperspectralDataset(datestr, sensors = sensors, target = target, sampling = sampling)
    test_set = HyperspectralDataset(teststr, sensors = sensors, target = target, sampling = sampling)
    
    model = get_trained_model(Ridge,train_set)
    
    test_loss = hyperspec_test(model, test_set,nsplits=nsp,ndates=len(dates[teststr]))
    rmse_means['Ridge'].append(test_loss)
    
    # 1D-CNN
    model = get_trained_model(OneDConv_regressor,train_set)

    test_loss = hyperspec_test(model, test_set,nsplits=nsp,ndates=len(dates[teststr]))
    rmse_means['1D-CNN'].append(test_loss)
    
    # VAE+MLP
    VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
    train_set.VAE_encode(VAEmodel)
    test_set.VAE_encode(VAEmodel)
    model = get_trained_model(VAE_regressor,train_set)
    test_loss = hyperspec_test(model, test_set,nsplits=nsp,ndates=len(dates[teststr]))
    rmse_means['VAE+MLP'].append(test_loss)


datenames = ['2021 test','2022 test','2023 test']

x = np.arange(len(datenames))*1.2  # the label locations
width = 0.25  # the width of the bars
multiplier = 0

fig, ax = plt.subplots(layout='constrained', figsize=(8,4))

for attribute, measurement in rmse_means.items():
    offset = width * multiplier
    rects = ax.bar(x + offset, measurement, width, label=attribute)

    multiplier += 1

ax.set_ylabel('rmse predicted / actual grain yield (t/ha)')
ax.set_xticks(x + width*1.5, datenames)
ax.legend()
ax.set_ylim(0, 3.5)
ax.set_xlim(-width, 3.5)
plt.title('Cross season model testing',loc='left')
plt.savefig('%s/Fig7.pdf' % savedir)
plt.show()


