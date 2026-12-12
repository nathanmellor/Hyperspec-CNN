from hyperspectral_datasets import HyperspectralDataset, get_dates, HyperspectralDatasetRandomSplit, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from hyperspectral_training import hyperspec_train

from VAE_models import hyperspec_VAE, VAE_regressor
from hyperspectral_training_VAE import hyperspec_train_VAE,get_trained_model_VAE

            
n_folds = 5
n_epochs = 2000

sampling = 'split'

# 1D-CNN
sensors = ['VNIR','SWIR']
datesets = get_dates(sensors[-1])

for datestr in ['2021','2022','2023','2021part','2022part','2023part']:

    kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = 'GrainYield', sampling = sampling)
    
    for i,(train_set,test_set) in enumerate(kfolds):
        model = hyperspec_train(OneDConv_regressor,train_set,n_epochs,validation_set = test_set, logger = True)

# VAE
sensors = ['VNIR']

for datestr in ['2021','2022','2023','2021part','2022part','2023part']:
    kfolds = HyperspectralDatasetKFolds(n_folds, datestr, sensors = sensors, target = 'auto', sampling = sampling)
    for i,(train_set,test_set) in enumerate(kfolds):
        model = hyperspec_train_VAE(hyperspec_VAE,train_set,n_epochs,validation_set = test_set, logger = True)

# MLP
for datestr in ['2021','2022','2023','2021part','2022part','2023part']:

    kfolds = HyperspectralDatasetKFolds(n_folds, datestr, sensors = sensors, target = 'GrainYield', sampling = sampling)
    for i,(train_set,test_set) in enumerate(kfolds):
        VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)

        train_set.VAE_encode(VAEmodel)
        test_set.VAE_encode(VAEmodel)

        model = hyperspec_train(VAE_regressor,train_set,n_epochs,validation_set = test_set, logger = True)
