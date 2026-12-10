from hyperspectral_datasets import HyperspectralDataset,get_dates
from hyperspectral_training import get_trained_model, hyperspec_test
from hyperspectral_models import OneDConv_regressor
from hyperspectral_plotting import train_test_plot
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

train_set = HyperspectralDataset('2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)
print(len(train_set))
test_set = HyperspectralDataset('2021part', sensors = sensors, target = 'GrainYield', sampling = sampling)
print(len(test_set))
model = get_trained_model(OneDConv_regressor,train_set)
train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = '1D-CNN, test set: 2021', indices=[], outname='FigA8a', av_by_date=True)

train_set = HyperspectralDataset('2021part', sensors = sensors, target = 'GrainYield', sampling = sampling)
model = get_trained_model(OneDConv_regressor,train_set)
test_set = HyperspectralDataset('2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)
train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = '1D-CNN, test set: 2022', indices=[], outname='FigA8c', av_by_date=True)

train_set = HyperspectralDataset('2021part', sensors = sensors, target = 'GrainYield', sampling = sampling)
model = get_trained_model(OneDConv_regressor,train_set)
test_set = HyperspectralDataset('2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = '1D-CNN, test set: 2023', indices=[], outname='FigA8e', av_by_date=True)

train_set = HyperspectralDataset('2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
model = get_trained_model(OneDConv_regressor,train_set)
test_set = HyperspectralDataset('2021part', sensors = sensors, target = 'GrainYield', sampling = sampling)
train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = '1D-CNN, test set: 2021', indices=[], outname='FigA8b', av_by_date=True)

train_set = HyperspectralDataset('2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)
model = get_trained_model(OneDConv_regressor,train_set)
test_set = HyperspectralDataset('2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = '1D-CNN, test set: 2023', indices=[], outname='FigA8f', av_by_date=True)

train_set = HyperspectralDataset('2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
model = get_trained_model(OneDConv_regressor,train_set)
test_set = HyperspectralDataset('2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)
train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = '1D-CNN, test set: 2022', indices=[], outname='FigA8d', av_by_date=True)


# VAE+MLP

train_set = HyperspectralDataset('2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)
test_set = HyperspectralDataset('2021part', sensors = sensors, target = 'GrainYield', sampling = sampling)

VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
train_set.VAE_encode(VAEmodel)
test_set.VAE_encode(VAEmodel)
model = get_trained_model(VAE_regressor,train_set)

train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = 'VAE+MLP, test set: 2021', indices=[], outname='FigA9a', av_by_date=True)

train_set = HyperspectralDataset('2021part', sensors = sensors, target = 'GrainYield', sampling = sampling)
test_set = HyperspectralDataset('2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)

VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
train_set.VAE_encode(VAEmodel)
test_set.VAE_encode(VAEmodel)
model = get_trained_model(VAE_regressor,train_set)

train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = 'VAE+MLP, test set: 2022', indices=[], outname='FigA9c',ylimits=[2,20], av_by_date=True)

train_set = HyperspectralDataset('2021part', sensors = sensors, target = 'GrainYield', sampling = sampling)
test_set = HyperspectralDataset('2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)

VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
train_set.VAE_encode(VAEmodel)
test_set.VAE_encode(VAEmodel)
model = get_trained_model(VAE_regressor,train_set)

train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = 'VAE+MLP, test set: 2023', indices=[], outname='FigA9e',ylimits=[2,20], av_by_date=True)

train_set = HyperspectralDataset('2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
test_set = HyperspectralDataset('2021part', sensors = sensors, target = 'GrainYield', sampling = sampling)

VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
train_set.VAE_encode(VAEmodel)
test_set.VAE_encode(VAEmodel)
model = get_trained_model(VAE_regressor,train_set)

train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = 'VAE+MLP, test set: 2021', indices=[], outname='FigA9b', av_by_date=True)

train_set = HyperspectralDataset('2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)
test_set = HyperspectralDataset('2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)

VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
train_set.VAE_encode(VAEmodel)
test_set.VAE_encode(VAEmodel)
model = get_trained_model(VAE_regressor,train_set)

train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = 'VAE+MLP, test set: 2023', indices=[], outname='FigA9f', av_by_date=True)

train_set = HyperspectralDataset('2023part', sensors = sensors, target = 'GrainYield', sampling = sampling)
test_set = HyperspectralDataset('2022part', sensors = sensors, target = 'GrainYield', sampling = sampling)

VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
train_set.VAE_encode(VAEmodel)
test_set.VAE_encode(VAEmodel)
model = get_trained_model(VAE_regressor,train_set)

train_test_plot(train_set,test_set,model,nsplits=20,out_dir = savedir, show=True, outtype = 'pdf', title = 'VAE+MLP, test set: 2022', indices=[], outname='FigA9d', av_by_date=True)
