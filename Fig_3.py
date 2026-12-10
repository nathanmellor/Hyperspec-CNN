from sklearn.linear_model import LinearRegression,Ridge
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
sns.set_theme(style="darkgrid")

from hyperspectral_datasets import HyperspectralDatasetKFolds
from hyperspectral_training import hyperspec_test, get_trained_model
from hyperspectral_plotting import train_test_plot
from veg_indices_functions import NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI

n_folds = 5
savedir = 'figures'

# Figure 3a

all_indices = [NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI]
index_names = {NDVI:'NDVI',GNDVI:'G-NDVI',NPQI:'NPQI',NWI1:'NWI-1',NWI2:'NWI-2',
                NWI3:'NWI-3',NWI4:'NWI-4',PRI:'PRI',RARSa:'RARSa',RARSb:'RARSb',
                RARSc:'RARSc',RNDVI:'R-NDVI',SIPI:'SIPI',SRa1:'SRa1',SRa2:'SRa2',WI:'WI'}
kfolds = HyperspectralDatasetKFolds(n_folds,str(220621), sensors = ['VNIR','SWIR'], target = 'GrainYield', sampling = 'full', scale_by_date = False, scale_by_channel = False)

train_set, test_set = kfolds[1]

stats={}

for index in all_indices:
    rmses = []
    for train_set, test_set in kfolds:
        model = get_trained_model(LinearRegression,train_set,indices=[index])
        test_loss = hyperspec_test(model, test_set,nsplits=1,indices=[index])
        rmses.append(test_loss)

    stats[index_names[index]] = (np.mean(rmses),np.std(rmses))

for train_set, test_set in kfolds:
        model = get_trained_model(LinearRegression,train_set,indices=all_indices)
        test_loss = hyperspec_test(model, test_set,nsplits=1,indices=all_indices)
        rmses.append(test_loss)
stats['Multi-index'] = (np.mean(rmses),np.std(rmses))

stats = sorted(stats.items(), key=lambda item: item[1][0], reverse=True)

index_names = [value[0] for value in stats]

means = [value[1][0] for value in stats]

errors = [value[1][1] for value in stats]

x = np.arange(len(means))*1.2  # the label locations
width = 0.6  # the width of the bars
multiplier = 0

fig, ax = plt.subplots(layout='constrained', figsize=(8,4))

offset = 0
rects = ax.bar(x + offset, means, width)
plt.errorbar(x + offset, means, yerr=errors, fmt='None', elinewidth=0.5,
         ecolor='black', capsize=4, capthick=0.5)


ax.set_ylabel('rmse predicted / actual grain yield (t/ha)')
ax.set_xticks(x , index_names, rotation=45)
plt.title('predicted vs actual grain yield 21/06/22',loc='left')


plt.savefig('%s/Fig3a.pdf' % savedir)
plt.show()

# Figure 3b,c

all_indices = [NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI]

kfolds = HyperspectralDatasetKFolds(n_folds,str(220621), sensors = ['VNIR','SWIR'], target = 'GrainYield', sampling = 'full',scale_by_date = False, scale_by_channel = False)

train_set, test_set = kfolds[1]


model = get_trained_model(LinearRegression,train_set,indices=[NDVI])
train_test_plot(train_set, test_set, model, show=True,title = 'NDVI: 21/06/22', out_dir = savedir, outname = 'Fig3b',indices=[NDVI])

model = get_trained_model(LinearRegression,train_set,indices=all_indices)
train_test_plot(train_set, test_set, model, show=True,title = 'Multi-Index: 21/06/22', out_dir = savedir, outname = 'Fig3c',indices=all_indices)
