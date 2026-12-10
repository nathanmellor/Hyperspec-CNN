from hyperspectral_datasets import HyperspectralDataset, get_dates, HyperspectralDatasetRandomSplit, HyperspectralDatasetKFolds
from VAE_models import hyperspec_VAE
from hyperspectral_training_VAE import hyperspec_train_VAE
import pickle,copy
import numpy as np
from sklearn.preprocessing import StandardScaler
            
n_folds = 5
n_epochs = 2000

presave = True

datescaled = True
channelscaled = True
target = 'GrainYield'
sampling = 'split'
sensors = ['VNIR','SWIR']

print('***SAVING COMBINED DATASETS***')
for sensors in [['VNIR','SWIR'],['VNIR']]:
    for datestr in ['2021','2022','2023','2021part','2022part','2023part']:
        kfolds = HyperspectralDatasetKFolds(n_folds,datestr, sensors = sensors, target = 'GrainYield', sampling = sampling, scale_by_channel=False)
                        
        for i,(train_set,test_set) in enumerate(kfolds):
            #print('train',train_set.name,'test',test_set.name)
            with open('datasets/%s.pickle' % train_set.name, 'wb') as handle:
                pickle.dump(train_set, handle, protocol=pickle.HIGHEST_PROTOCOL)
            with open('datasets/%s.pickle' % test_set.name, 'wb') as handle:
                pickle.dump(test_set, handle, protocol=pickle.HIGHEST_PROTOCOL)

    outstr = 'alldates'
    for fold in range(n_folds):
        train_sets=[]
        test_sets=[]
        for datestr in ['2021','2022','2023']:
            train_name = '_'.join(['+'.join(sensors),'GrainYield',sampling+'sampling','datescaled','channelunscaled',datestr,'train13','fold'+str(fold)])
            test_name = '_'.join(['+'.join(sensors),'GrainYield',sampling+'sampling','datescaled','channelunscaled',datestr,'test13','fold'+str(fold)])
            #print(train_name)
            with open('datasets/%s.pickle' % train_name,'rb') as handle:
                train_set = pickle.load(handle)
            with open('datasets/%s.pickle' % test_name,'rb') as handle:
                test_set = pickle.load(handle)
            train_sets.append(train_set)
            test_sets.append(test_set)
        # mash together
        out_train=copy.copy(train_sets[0])
        out_train.source_data = np.concatenate([ts.source_data for ts in train_sets])
        out_train.target_data = np.concatenate([ts.target_data for ts in train_sets])
        #print(out_train.source_data.shape,out_train.target_data.shape)
        out_test=copy.copy(test_sets[0])
        out_test.source_data = np.concatenate([ts.source_data for ts in test_sets])
        out_test.target_data = np.concatenate([ts.target_data for ts in test_sets])
        #print(out_test.source_data.shape,out_test.target_data.shape)
        # scale by channel
        scaler = StandardScaler()
        scaler.fit(out_train.source_data) # scale only on training data
        out_train.source_data = scaler.transform(out_train.source_data) # transform all data using that scaling
        out_test.source_data = scaler.transform(out_test.source_data) # transform all data using that scaling
        # sort out names
        out_train.datestr = outstr
        out_train.name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',outstr,'train13','fold'+str(fold)])
        out_test.datestr = outstr
        out_test.name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',outstr,'test13','fold'+str(fold)])
        # save
        with open('datasets/%s.pickle' % out_train.name, 'wb') as handle:
            pickle.dump(out_train, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with open('datasets/%s.pickle' % out_test.name, 'wb') as handle:
            pickle.dump(out_test, handle, protocol=pickle.HIGHEST_PROTOCOL)

    outstr = '3yr_sel'
    for fold in range(n_folds):
        train_sets=[]
        test_sets=[]
        for datestr in ['2021part','2022part','2023part']:
            train_name = '_'.join(['+'.join(sensors),'GrainYield',sampling+'sampling','datescaled','channelunscaled',datestr,'train13','fold'+str(fold)])
            test_name = '_'.join(['+'.join(sensors),'GrainYield',sampling+'sampling','datescaled','channelunscaled',datestr,'test13','fold'+str(fold)])
            #print(train_name)
            with open('datasets/%s.pickle' % train_name,'rb') as handle:
                train_set = pickle.load(handle)
            with open('datasets/%s.pickle' % test_name,'rb') as handle:
                test_set = pickle.load(handle)
            train_sets.append(train_set)
            test_sets.append(test_set)
        # mash together
        out_train=copy.copy(train_sets[0])
        out_train.source_data = np.concatenate([ts.source_data for ts in train_sets])
        out_train.target_data = np.concatenate([ts.target_data for ts in train_sets])
        #print(out_train.source_data.shape,out_train.target_data.shape)
        out_test=copy.copy(test_sets[0])
        out_test.source_data = np.concatenate([ts.source_data for ts in test_sets])
        out_test.target_data = np.concatenate([ts.target_data for ts in test_sets])
        #print(out_test.source_data.shape,out_test.target_data.shape)
        # scale by channel
        scaler = StandardScaler()
        scaler.fit(out_train.source_data) # scale only on training data
        out_train.source_data = scaler.transform(out_train.source_data) # transform all data using that scaling
        out_test.source_data = scaler.transform(out_test.source_data) # transform all data using that scaling
        # sort out names
        out_train.datestr = outstr
        out_train.name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',outstr,'train13','fold'+str(fold)])
        out_test.datestr = outstr
        out_test.name = '_'.join(['+'.join(sensors),target,sampling+'sampling','datescaled','channelscaled',outstr,'test13','fold'+str(fold)])
        # save
        with open('datasets/%s.pickle' % out_train.name, 'wb') as handle:
            pickle.dump(out_train, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with open('datasets/%s.pickle' % out_test.name, 'wb') as handle:
            pickle.dump(out_test, handle, protocol=pickle.HIGHEST_PROTOCOL)

print('***DONE***')
