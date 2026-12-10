from hyperspectral_datasets import HyperspectralDataset, get_dates, HyperspectralDatasetRandomSplit, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from sklearn.linear_model import LinearRegression,Ridge
from hyperspectral_training import hyperspec_train, hyperspec_predict, hyperspec_test, get_trained_model
from hyperspectral_plotting import train_test_plot
import numpy as np
import matplotlib.pyplot as plt
np.seterr(all="ignore")
import warnings
warnings.filterwarnings("ignore")
from hyperspectral_plotting import plot_results_by_date
from veg_indices_functions import get_indices,NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI




savedir = 'figures'

dintervals = [7,7,14]


n_folds = 5

datesets = get_dates('VNIR')


# Figure 3

all_indices = [NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI]
sampling = 'full'
subfig = 'abcdef'
for j,year in enumerate(['2021','2022','2023']):
    
    means = {}
    stds = {}
    
    for index in all_indices:
        
        means[index.__name__]=[]
        stds[index.__name__]=[]
        dates = datesets[year]
        for date in dates:
            
            kfolds = HyperspectralDatasetKFolds(n_folds,str(date), sensors = ['VNIR'], target = 'GrainYield', sampling = sampling, scale_by_date = False, scale_by_channel = False)

            test_results = []
            
            for i,(train_set,test_set) in enumerate(kfolds):
                #print('train',train_set.name)
                model = get_trained_model(LinearRegression,train_set,indices=[index])
                
                nsp=1 if sampling == 'full' else 20
                
                test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=[index])

                test_results.append(test_loss)
            
            means[index.__name__].append(np.mean(test_results))
            stds[index.__name__].append(np.std(test_results))
            
    means['Multi-index']=[]
    stds['Multi-index']=[]
    dates = datesets[year]
    for date in dates:
        
        kfolds = HyperspectralDatasetKFolds(n_folds,str(date), sensors = ['VNIR'], target = 'GrainYield', sampling = sampling, scale_by_date = False, scale_by_channel = False)

        test_results = []
        
        for i,(train_set,test_set) in enumerate(kfolds):
            #print('train',train_set.name)
            model = get_trained_model(LinearRegression,train_set,indices=all_indices)
            
            nsp=1 if sampling == 'full' else 20
            
            test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=all_indices)

            test_results.append(test_loss)
        
        means['Multi-index'].append(np.mean(test_results))
        stds['Multi-index'].append(np.std(test_results))



    plot_indices = ['GNDVI','RNDVI','NWI2','NWI4','WI']
    sensors = [['VNIR']]*len(plot_indices)
    
    lines = {name:(means[name],stds[name]) for name in plot_indices}
    
    title = 'Linear regression by date: %s, best performing indices' % year
    savename = '%s/FigA3%s_%s.pdf' % (savedir,subfig[2*j],year)
    plot_results_by_date(lines,sensors,year,title=title,savename=savename,show=True,lstyles=['-','-','-','-','-'],colours='gbrkm',dinterval=dintervals[j])

    plot_indices = ['Multi-index']
    sensors = [['VNIR']]*len(plot_indices)
    
    lines = {name:(means[name],stds[name]) for name in plot_indices}
    
    title = 'Multi-index regression by date: %s' % year
    savename = '%s/FigA3%s_%s.pdf' % (savedir,subfig[2*j+1],year)
    plot_results_by_date(lines,sensors,year,title=title,savename=savename,show=True,lstyles=['-'],colours='k',dinterval=dintervals[j])
"""
x = []
for name,vals in means.items():
    x.append(np.mean(vals))
print('mean',np.mean(x))
x = []
for name,vals in stds.items():
    x.append(np.mean(vals))
print('std',np.mean(x))
"""
