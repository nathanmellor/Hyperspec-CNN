from hyperspectral_datasets import HyperspectralDataset, get_dates, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from hyperspectral_training import hyperspec_train

            
n_folds = 5
n_epochs = 2000
target = 'GrainYield'

sampling = 'split'
sensors = ['VNIR','SWIR']


# Training for figure 4, A2

datesets = get_dates('SWIR')

dates = datesets['alldates']
for date in dates:

    kfolds = HyperspectralDatasetKFolds(n_folds,str(date), sensors = sensors, target = target, sampling = sampling)
    
    for i,(train_set,test_set) in enumerate(kfolds):
        print('train',train_set.name)
        model = hyperspec_train(OneDConv_regressor,train_set,n_epochs,validation_set = test_set, logger = True)


# Training for figure 5 1D-CNN

for datestr in ['2021','2022','2023','2021part','2022part','2023part']:
    kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = target, sampling = sampling)
    
    for i,(train_set,test_set) in enumerate(kfolds):
        print('train',train_set.name)
        model = hyperspec_train(OneDConv_regressor,train_set,n_epochs,validation_set = test_set, logger = True)
        

# Training for figure 6 1D-CNN

for datestr in ['alldates','3yr_sel']:
    kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = target, sampling = sampling)
    
    for i,(train_set,test_set) in enumerate(kfolds):
        print('train',train_set.name)
        model = hyperspec_train(OneDConv_regressor,train_set,n_epochs,validation_set = test_set, logger = True)
        


# Training for figure 7 and 8 1D-CNN

for datestr in ['2021part_2022part','2021part_2023part','2022part_2023part']:
    train_set = HyperspectralDataset(datestr, sensors = sensors, target = target, sampling = sampling)
    model = hyperspec_train(OneDConv_regressor,train_set,n_epochs, logger = True)
