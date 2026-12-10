from hyperspectral_datasets import HyperspectralDataset,get_dates
from hyperspectral_training import get_trained_model, hyperspec_test
from hyperspectral_models import OneDConv_regressor
from hyperspectral_plotting import three_season_plot
from VAE_models import VAE_regressor, hyperspec_VAE
from hyperspectral_training_VAE import get_trained_model_VAE
import numpy as np
import copy
np.seterr(all="ignore")
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="darkgrid")

savedir = 'figures'


sensors=['VNIR']
sampling='split'
datesets = get_dates('VNIR')

# 1D-CNN

train_set = HyperspectralDataset('2022part_2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
test_set = HyperspectralDataset('2021part', sensors = sensors, target = 'GrainYield', sampling = sampling)
model = get_trained_model(OneDConv_regressor,train_set)
three_season_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = '1D-CNN, test set: 2021', indices=[], outname='Fig8a')

train_set = HyperspectralDataset('2021part_2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
model = get_trained_model(OneDConv_regressor,train_set)
test_set = HyperspectralDataset('2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)
three_season_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = '1D-CNN, test set: 2022', indices=[], outname='Fig8c')

train_set = HyperspectralDataset('2021part_2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)
model = get_trained_model(OneDConv_regressor,train_set)
test_set = HyperspectralDataset('2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
three_season_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = '1D-CNN, test set: 2023', indices=[], outname='Fig8e')

# VAE+MLP

train_set = HyperspectralDataset('2022part_2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
test_set = HyperspectralDataset('2021part', sensors = sensors, target = 'GrainYield', sampling = sampling)

VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
train_set.VAE_encode(VAEmodel)
test_set.VAE_encode(VAEmodel)
model = get_trained_model(VAE_regressor,train_set)

three_season_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = 'VAE+MLP, test set: 2021', indices=[], outname='Fig8b')

train_set = HyperspectralDataset('2021part_2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
test_set = HyperspectralDataset('2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)

VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
train_set.VAE_encode(VAEmodel)
test_set.VAE_encode(VAEmodel)
model = get_trained_model(VAE_regressor,train_set)

three_season_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = 'VAE+MLP, test set: 2022', indices=[], outname='Fig8d')

train_set = HyperspectralDataset('2021part_2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)
test_set = HyperspectralDataset('2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)

VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
train_set.VAE_encode(VAEmodel)
test_set.VAE_encode(VAEmodel)
model = get_trained_model(VAE_regressor,train_set)

three_season_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = 'VAE+MLP, test set: 2023', indices=[], outname='Fig8f')

