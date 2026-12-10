from hyperspectral_datasets import get_dates, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from sklearn.linear_model import LinearRegression,Ridge
from hyperspectral_training import hyperspec_test, get_trained_model
from hyperspectral_plotting import train_test_plot, plot_results_by_date
import numpy as np
np.seterr(all="ignore")
import warnings
warnings.filterwarnings("ignore")
import datetime as dt
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from veg_indices_functions import NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI
all_indices = [NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI]

def get_results_by_date(datestr,sampling,sensors,target,model_handle,indices=[], n_folds = 5, alpha=0.3):

    datesets = get_dates('SWIR' if 'SWIR' in sensors else 'VNIR')
    means=[]
    stds=[]
    for date in datesets[datestr]:
        if len(indices)>0:
            scale_by_date = False
            scale_by_channel = False
        else:
            scale_by_date = True
            scale_by_channel = True
        
        kfolds = HyperspectralDatasetKFolds(n_folds,str(date), sensors = sensors, target = target, sampling = sampling, scale_by_date = scale_by_date, scale_by_channel = scale_by_channel)
        
        train_results=[]
        test_results=[]
        
        for i,(train_set,test_set) in enumerate(kfolds):
            model = get_trained_model(model_handle,train_set,indices=indices, alpha=alpha)
            
            nsp=1 if sampling == 'full' else 20
            
            test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=indices)
            train_loss = hyperspec_test(model, train_set,nsplits=nsp,indices=indices)
            
            train_results.append(train_loss)
            test_results.append(test_loss)
        
        means.append(np.mean(test_results))
        stds.append(np.std(test_results))
    #print(means,stds)
    return means,stds

savedir = 'figures'

dintervals = [7,7,14]

target = 'GrainYield'

for i,year in enumerate(['2021','2022','2023']):
    m1,s1 = get_results_by_date(year,'split',['VNIR','SWIR'],target,Ridge,alpha=0.03)
    #m2,s2 = get_results_by_date(year,'split',['VNIR','SWIR'],target,Ridge,alpha=0.1)
    m3,s3 = get_results_by_date(year,'split',['VNIR','SWIR'],target,Ridge,alpha=0.3)
    m4,s4 = get_results_by_date(year,'split',['VNIR','SWIR'],target,Ridge,alpha=3.0)

    lines = {'alpha=0.03':(m1,s1),'alpha=0.3':(m3,s3),'alpha=3.0':(m4,s4)}
    
    title = 'Grain yield model comparison: %s' % year
    savename = '%s/Ridge_test_Fig4_%s.pdf' % (savedir,year)

    sensors = ['VNIR_SWIR','VNIR_SWIR','VNIR_SWIR','VNIR_SWIR']

    plot_results_by_date(lines,sensors,year,title=title,savename=savename,show=True,lstyles=['-','-','-','-'],colours='gbrk',dinterval=dintervals[i])


