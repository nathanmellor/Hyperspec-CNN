from hyperspectral_datasets import HyperspectralDataset, get_dates, HyperspectralDatasetRandomSplit, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from sklearn.linear_model import Ridge
from hyperspectral_training import hyperspec_train, hyperspec_predict, hyperspec_test, get_trained_model
from hyperspectral_plotting import train_test_plot, plot_results_by_date
import numpy as np
np.seterr(all="ignore")
import warnings
warnings.filterwarnings("ignore")


def get_results_by_date(datestr,sampling,sensors,target,model_handle,indices=[], n_folds = 5):

    datesets = get_dates('VNIR')
    
    #if datestr=='2021' and 'SWIR' not in sensors:
    #    datestr='2021extradate'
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
            model = get_trained_model(model_handle,train_set,indices=indices)
            
            nsp=1 if sampling == 'full' else 20
            
            test_loss = hyperspec_test(model, test_set,nsplits=nsp,indices=indices)
            train_loss = hyperspec_test(model, train_set,nsplits=nsp,indices=indices)
            
            train_results.append(train_loss)
            test_results.append(test_loss)
        
        means.append(np.mean(test_results))
        stds.append(np.std(test_results))
    print(means,stds)
    return means,stds


savedir = 'figures'
target = 'GrainYield'

dintervals = [7,7,14]
subfig = ['a','c','e']

for i,year in enumerate(['2021','2022','2023']):
    
    m1,s1 = get_results_by_date(year,'full',['VNIR'],target,Ridge)
    m2,s2 = get_results_by_date(year,'full',['SWIR'],target,Ridge)
    m3,s3 = get_results_by_date(year,'full',['VNIR','SWIR'],target,Ridge)
    m4,s4 = get_results_by_date(year,'split',['VNIR'],target,Ridge)
    m5,s5 = get_results_by_date(year,'split',['SWIR'],target,Ridge)
    m6,s6 = get_results_by_date(year,'split',['VNIR','SWIR'],target,Ridge)

    lines = {'VNIR full plot':(m1,s1),'SWIR full plot':(m2,s2),'VNIR+SWIR full plot':(m3,s3),'VNIR split plot':(m4,s4),'SWIR split plot':(m5,s5),'VNIR+SWIR split plot':(m6,s6)}
    title = 'Grain yield prediction error, ridge: %s' % year
    savename = '%s/FigA5%s_%s.pdf' % (savedir,subfig[i],year)

    sensors = ['VNIR','SWIR','VNIR_SWIR','VNIR','SWIR','VNIR_SWIR']

    plot_results_by_date(lines,sensors,year,title=title,savename=savename,show=True,lstyles=['-','-','-','--','--','--'],colours='gbrgbr',dinterval=dintervals[i])

subfig = ['b','d','f']

for i,year in enumerate(['2021','2022','2023']):
    
    m1,s1 = get_results_by_date(year,'full',['VNIR'],target,OneDConv_regressor)
    m2,s2 = get_results_by_date(year,'full',['SWIR'],target,OneDConv_regressor)
    m3,s3 = get_results_by_date(year,'full',['VNIR','SWIR'],target,OneDConv_regressor)
    m4,s4 = get_results_by_date(year,'split',['VNIR'],target,OneDConv_regressor)
    m5,s5 = get_results_by_date(year,'split',['SWIR'],target,OneDConv_regressor)
    m6,s6 = get_results_by_date(year,'split',['VNIR','SWIR'],target,OneDConv_regressor)

    lines = {'VNIR full plot':(m1,s1),'SWIR full plot':(m2,s2),'VNIR+SWIR full plot':(m3,s3),'VNIR split plot':(m4,s4),'SWIR split plot':(m5,s5),'VNIR+SWIR split plot':(m6,s6)}
    title = 'Grain yield prediction error, 1D-CNN: %s' % year
    savename = '%s/FigA5%s_%s.pdf' % (savedir,subfig[i],year)

    sensors = ['VNIR','SWIR','VNIR_SWIR','VNIR','SWIR','VNIR_SWIR']

    plot_results_by_date(lines,sensors,year,title=title,savename=savename,show=True,lstyles=['-','-','-','--','--','--'],colours='gbrgbr',dinterval=dintervals[i])


