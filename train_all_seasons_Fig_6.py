from hyperspectral_datasets import HyperspectralDataset, get_dates, HyperspectralDatasetRandomSplit, HyperspectralDatasetKFolds
from hyperspectral_models import OneDConv_regressor
from hyperspectral_training import hyperspec_train
import pickle,copy
import numpy as np
from sklearn.preprocessing import StandardScaler

from VAE_models import hyperspec_VAE, VAE_regressor
from hyperspectral_training_VAE import hyperspec_train_VAE,get_trained_model_VAE

# pre-save combined datasets to disc
import  save_alldates_datasets, save_alldates_datasets_autoencoder

            
n_folds = 5
n_epochs = 10

presave = False

datescaled = True
channelscaled = True
target = 'GrainYield'

sampling = 'split'

# 1D-CNN
sensors = ['VNIR','SWIR']

for datestr in ['alldates','3yr_sel']:

    for i in range(n_folds):
        train_name = '_'.join(['+'.join(sensors),'GrainYield',sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),'GrainYield',sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])
        print(train_name)
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
        model = hyperspec_train(OneDConv_regressor,train_set,n_epochs,validation_set = test_set, logger = True)

# VAE
sensors = ['VNIR']
target = 'auto'
for datestr in ['alldates','3yr_sel']:

    for i in range(n_folds):
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])
        print(train_name)
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)
        model = hyperspec_train_VAE(hyperspec_VAE,train_set,n_epochs,validation_set = test_set, logger = True)

# MLP
target = 'GrainYield'
for datestr in ['alldates','3yr_sel']:
    for i in range(n_folds):
        train_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'train13','fold'+str(i)])
        test_name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',datestr,'test13','fold'+str(i)])
        print(train_name)
        with open('datasets/%s.pickle' % train_name,'rb') as handle:
            train_set = pickle.load(handle)
        with open('datasets/%s.pickle' % test_name,'rb') as handle:
            test_set = pickle.load(handle)

        VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)

        train_set.VAE_encode(VAEmodel)
        test_set.VAE_encode(VAEmodel)

        model = hyperspec_train(VAE_regressor,train_set,n_epochs,validation_set = test_set, logger = True)
