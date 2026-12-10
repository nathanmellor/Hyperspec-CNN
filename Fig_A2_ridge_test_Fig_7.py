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

rmse_means = {'alpha=0.03': [],'alpha=0.1': [],'alpha=0.3': [],'alpha=1.0': [],'alpha=3.0': []}


dates = get_dates('VNIR')
sensors = ['VNIR']

for datestr,teststr in [('2022part_2023part','2021part'),('2021part_2023part','2022part'),('2021part_2022part','2023part')]:

    
    sampling = 'split'
    
    train_set = HyperspectralDataset(datestr, sensors = sensors, target = target, sampling = sampling)
    test_set = HyperspectralDataset(teststr, sensors = sensors, target = target, sampling = sampling)
    for k in rmse_means.keys():
        alpha=float(k.split('=')[-1])
        model = get_trained_model(Ridge,train_set,alpha=alpha)
        
        nsp=1 if sampling == 'full' else 20
                        
        test_loss = hyperspec_test(model, test_set,nsplits=nsp,ndates=len(dates[teststr]))
        rmse_means[k].append(test_loss)



datenames = ['2021 test','2022 test','2023 test']

x = np.arange(len(datenames))*1.2  # the label locations
width = 0.2  # the width of the bars
multiplier = 0

fig, ax = plt.subplots(layout='constrained', figsize=(8,4))

for attribute, measurement in rmse_means.items():
    offset = width * multiplier
    rects = ax.bar(x + offset, measurement, width, label=attribute)

    multiplier += 1

ax.set_ylabel('rmse predicted / actual grain yield (t/ha)')
ax.set_xticks(x + width*1.5, datenames)
ax.legend()
ax.set_ylim(0, 2.5)
ax.set_xlim(-width, 3.5)
plt.title('Cross season model testing',loc='left')
plt.savefig('%s/Ridge_test_Fig7.pdf' % savedir)
plt.show()


