from hyperspectral_datasets import HyperspectralDataset
import matplotlib.pyplot as plt
from VAE_models import hyperspec_VAE
from hyperspectral_training_VAE import get_trained_model_VAE
import torch
import numpy as np

target = 'GrainYield'
savedir = 'figures'

sensors = ['VNIR']

train_set = HyperspectralDataset('230528', sensors = sensors, target = target, sampling = 'full', scale_by_date = False, scale_by_channel = False)

pno=13

plt.figure(figsize=(6,6))
plt.plot(train_set[pno][0],'k')
plt.tight_layout()
plt.xticks([])
plt.yticks([])
plt.axis('off')
plt.savefig('%s/eg_VNIR.pdf' % savedir)
plt.close()

train_set = HyperspectralDataset('2023', sensors = sensors, target = target, sampling = 'full', scale_by_date = True, scale_by_channel = True)
VAEmodel = get_trained_model_VAE(hyperspec_VAE,train_set)
train_set.VAE_encode(VAEmodel)

plt.figure(figsize=(6,6))
plt.plot(train_set[pno][0],'k')
plt.tight_layout()
plt.xticks([])
plt.yticks([])
plt.axis('off')
plt.savefig('%s/eg_VNIR_encoded.pdf' % savedir)
plt.show()
plt.close()

stds = np.random.rand(len(train_set[pno][0]))

plt.figure(figsize=(6,6))
plt.plot(train_set[pno][0],'k')
plt.fill_between(range(len(train_set[pno][0])),train_set[pno][0]-stds,train_set[pno][0]+stds,color='blue',alpha=0.2)
plt.tight_layout()
plt.xticks([])
plt.yticks([])
plt.axis('off')
plt.savefig('%s/eg_VNIR_encoded_plus_noise.pdf' % savedir)
plt.show()
plt.close()
