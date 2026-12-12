from hyperspectral_datasets import HyperspectralDataset, get_dates, HyperspectralDatasetRandomSplit, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from hyperspectral_training import hyperspec_train

            
n_folds = 5
n_epochs = 10

for sampling in ['full','split']:
    for sensors in [['VNIR','SWIR'],['VNIR'],['SWIR']]:
        datesets = get_dates(sensors[-1])

        dates = datesets['alldates']
        for date in dates:

            kfolds = HyperspectralDatasetKFolds(n_folds,str(date), sensors = sensors, target = 'GrainYield', sampling = sampling)
            
            for i,(train_set,test_set) in enumerate(kfolds):
                print('train',train_set.name)
                model = hyperspec_train(OneDConv_regressor,train_set,n_epochs,validation_set = test_set, logger = True)


