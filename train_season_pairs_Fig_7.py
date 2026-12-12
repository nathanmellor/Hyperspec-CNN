from hyperspectral_datasets import HyperspectralDataset, get_dates, HyperspectralDatasetRandomSplit, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from hyperspectral_training import hyperspec_train
from VAE_models import hyperspec_VAE, VAE_regressor
from hyperspectral_training_VAE import hyperspec_train_VAE,get_trained_model_VAE

n_epochs = 10

sampling ='split'
sensors = ['VNIR']
datesets = get_dates(sensors[-1])


# 1D-CNN
for datestr in ['2021part_2022part','2021part_2023part','2022part_2023part']:
    train_set = HyperspectralDataset(datestr, sensors = sensors, target = 'GrainYield', sampling = sampling)
    model = hyperspec_train(OneDConv_regressor,train_set,n_epochs, logger = True)

# VAE
for datestr in ['2021part_2022part','2021part_2023part','2022part_2023part']:
    train_set = HyperspectralDataset(datestr, sensors = sensors, target = 'auto', sampling = sampling)
    model = hyperspec_train_VAE(hyperspec_VAE,train_set,n_epochs, logger = True)

# MLP
for datestr in ['2021part_2022part','2021part_2023part','2022part_2023part']:
    train_set = HyperspectralDataset(datestr, sensors = sensors, target = 'GrainYield', sampling = sampling)
    
    VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)

    train_set.VAE_encode(VAEmodel)
    
    model = hyperspec_train(VAE_regressor,train_set,n_epochs, logger = True)
