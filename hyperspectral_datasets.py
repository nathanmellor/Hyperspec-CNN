
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import platform
import os
import copy
from sklearn.model_selection import KFold


class HyperspectralDataset(Dataset):
    
    def __init__(self, datestr, sensors = ['VNIR'], target = 'auto', sampling = 'full',
                scale_by_date = True, scale_by_channel = True, nplots= 360, nsplits = 20):

        # set data directory
        if platform.system()=='Windows':
            rootdir = 'data' # change this
        else:
            rootdir = 'data'
        
        # set number of channels
        ch_counts = {'VNIR':273,'SWIR':269,'VNIR+SWIR':273+269,'SWIRnwb':213,'VNIR+SWIRnwb':273+213}
        
        self.ch_count = sum([ch_counts[sensor] for sensor in sensors])

        # get dates
        datesets = get_dates(sensors[-1]) # ensure SWIR is always second
        dates = datesets[datestr]

        # make empty array of correct size
        if sampling == 'full':
            nsplits = 1
        source_data=np.zeros([len(dates)*nplots*nsplits,self.ch_count])
        
        # loop on dates

        
        if sampling == 'full':
            datadir = 'stats_by_plot'
        elif sampling == 'split':
            datadir = 'stats_by_plot_split'
        
        for i,date in enumerate(dates):
            for j,sensor in enumerate(sensors):
                sdata = np.load('%s/%s/%s_%s_mean.npy' % (rootdir,datadir,sensor[:4],date)) # only use first four letters of sensor name for filename
                
                if sampling == 'full':
                    sdata = np.expand_dims(sdata, axis=0)

                if sensor=='SWIRnwb':
                    sdata = np.concatenate((sdata[:,:,:76],sdata[:,:,89:149],sdata[:,:,180:257]),axis=2)
                    
                if scale_by_date:
                    sdev = np.std(sdata)
                    smean = np.mean(sdata)
                    sdata = (sdata-smean)/sdev
                
                if j>0:
                    xdata = np.concatenate((xdata,sdata),axis=2)
                else:
                    xdata = sdata
                    
            # reorder axes to [plots, subplots, wavelengths]
            xdata = np.moveaxis(xdata,0,1)
            # reshape
            xdata = xdata.reshape([xdata.shape[0]*xdata.shape[1],xdata.shape[2]])
            source_data[i*(nsplits*nplots):(i+1)*(nsplits*nplots),:] = xdata

        
        if scale_by_channel:
            self.scaler = StandardScaler()
            self.scaler.fit(source_data)
            self.source_data = self.scaler.transform(source_data)
        else:
            self.source_data = source_data
            self.scaler = None

        # set target. we assume auto is for an autoencoder, otherwise field must be present in ground truth


        self.target_data=np.zeros(len(dates)*nplots*nsplits)
        
        for i,date in enumerate(dates):
            
            year = 2000+int(date/10000)
        
            df = pd.read_csv('%s/info/ground_truth_selected_reindexed_%s.csv' % (rootdir,year))
            
            df_targ = df[target]
            
            self.target_data[i*nsplits*nplots:(i+1)*nsplits*nplots] = np.repeat(np.array(df_targ),nsplits)

        # get rid of any missing target values

        self.source_data = self.source_data[~np.isnan(self.target_data),:]
        self.target_data = self.target_data[~np.isnan(self.target_data)]
                
        # sort data types
        self.source_data = self.source_data.astype(np.float32)
        
        if target == 'auto':
            self.target_data = self.source_data
            
        # set name
        datescaled = 'datescaled' if scale_by_date else 'dateunscaled'
        channelscaled = 'channelscaled' if scale_by_channel else 'channelunscaled'
        self.name = '_'.join(['+'.join(sensors),target,sampling+'sampling',datescaled,channelscaled,datestr])
        
        self.target_name = target
        self.sensors = sensors
        self.sampling = sampling
        self.datestr = datestr

    def custom_transform(self,custom_scaler):
        self.source_data = custom_scaler.transform(self.source_data)
        
    def VAE_encode(self,VAEmodel):
        
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        
        VAEmodel.to(device)
        VAEmodel.eval()

        batch_size = 360
        new_source = np.zeros([len(self),VAEmodel.latent_dim])
        self.stds = np.zeros([len(self),VAEmodel.latent_dim])
        d_loader = torch.utils.data.DataLoader(self,batch_size=batch_size)
        for batch_idx, (data,_) in enumerate(d_loader):
            data = data.unsqueeze(1)
            data = data.to(device)
            batch_source = VAEmodel.encode(data)[0]
            batch_source = np.array(batch_source.detach().cpu())
            new_source[batch_idx*batch_size:batch_idx*batch_size+data.shape[0],:]=batch_source
            
            #also store stds
            batch_std = VAEmodel.encode(data)[1]
            batch_std = np.array(batch_std.detach().cpu())
            self.stds[batch_idx*batch_size:batch_idx*batch_size+data.shape[0],:]=batch_std
            
        self.source_data = new_source
        
        self.ch_count = VAEmodel.latent_dim

    def __getitem__(self, index):
        return self.source_data[index], self.target_data[index]
        
    def __len__(self) -> int:
        return self.source_data.shape[0]


def HyperspectralDatasetRandomSplit(ratio, datestr, sensors = ['VNIR'], target = 'auto', sampling = 'full',
                scale_by_date = True, scale_by_channel = True, nplots= 360, nsplits = 20, seed = 13):

    if sampling == 'full':
        nsplits = 1

    all_data = HyperspectralDataset(datestr, sensors=sensors, target=target, sampling=sampling,
                    scale_by_date = scale_by_date, scale_by_channel = scale_by_channel, nplots = nplots, nsplits = nsplits)

    train_size = int(ratio * len(all_data))
    valid_size = len(all_data) - train_size
    
    nplots = int(len(all_data)/nsplits)

    # shuffle all indices
    np.random.seed(seed)
    all_refs = np.random.permutation(nplots)
    # take first train_prop refs from permutation
    train_refs = all_refs[:int(ratio*nplots)]
    # remaining indices
    test_refs = all_refs[int(ratio*nplots):]
    
    # empty arrays of zeros
    train_ids=np.zeros([nsplits*len(train_refs)]).astype(int)
    test_ids=np.zeros([nsplits*len(test_refs)]).astype(int)

    # subplots are in chunks through dataset (even if only of length 1)
    for i,xref in enumerate(train_refs):
        train_ids[nsplits*i:nsplits*(i+1)] = range(xref*nsplits,(xref+1)*nsplits)
    for i,xref in enumerate(test_refs):
        test_ids[nsplits*i:nsplits*(i+1)] = range(xref*nsplits,(xref+1)*nsplits)

    train_set = copy.copy(all_data)
    train_set.source_data = train_set.source_data[train_ids]
    train_set.target_data = train_set.target_data[train_ids]
    train_set.name = train_set.name+'_train'+str(seed)
    
    test_set = copy.copy(all_data)
    test_set.source_data = test_set.source_data[test_ids]
    test_set.target_data = test_set.target_data[test_ids]
    test_set.name = test_set.name+'_test'+str(seed)
    
    return train_set, test_set


def HyperspectralDatasetKFolds(n_folds, datestr, sensors = ['VNIR'], target = 'auto', sampling = 'full',
                scale_by_date = True, scale_by_channel = True, nplots= 360, nsplits = 20, seed = 13):

    kfold = KFold(n_splits = n_folds, shuffle = True, random_state = seed)
    

    full_plot_data = HyperspectralDataset(datestr, sensors=sensors, target=target, sampling='full',
                scale_by_date = False, scale_by_channel = False, nplots = nplots, nsplits = nsplits)
    
    all_folds = []
    
    # get dates
    datesets = get_dates(sensors[-1]) # ensure SWIR is always second
    dates = datesets[datestr]
    ndates = len(dates)
    nplots = int(len(full_plot_data)/(len(dates)))
    #print(nplots,datestr)
    for fold, (train_refs, test_refs) in enumerate(kfold.split(full_plot_data)):
        all_data = HyperspectralDataset(datestr, sensors=sensors, target=target, sampling=sampling,
                scale_by_date = False, scale_by_channel = False, nsplits = nsplits) # scale AFTER split and reset for each fold

        if sampling == 'split':
            # empty arrays of zeros
            train_ids=np.zeros([nsplits*len(train_refs)]).astype(int)
            test_ids=np.zeros([nsplits*len(test_refs)]).astype(int)

            # subplots are in chunks through dataset
            for i,xref in enumerate(train_refs):
                train_ids[nsplits*i:nsplits*(i+1)] = range(xref*nsplits,(xref+1)*nsplits)
            for i,xref in enumerate(test_refs):
                test_ids[nsplits*i:nsplits*(i+1)] = range(xref*nsplits,(xref+1)*nsplits)
        else:
            train_ids = train_refs
            test_ids = test_refs
        #print(datestr,fold,train_ids,len(train_ids))
        # scale by date if required
        if scale_by_date:
            for date in range(ndates):
                # use only indices from training set
                select = train_ids[np.where(np.logical_and(train_ids>=nsplits*nplots*date, train_ids<nsplits*nplots*(date+1)))]
                
                # get sd and mean
                sdev = np.std(all_data[select][0])
                smean = np.mean(all_data[select][0])
                date_mean = np.mean(all_data.source_data[nsplits*nplots*date:nsplits*nplots*(date+1)])
                date_std = np.std(all_data.source_data[nsplits*nplots*date:nsplits*nplots*(date+1)])
                #print(select,len(select),np.max(select))
                #print(nsplits*nplots*date,nsplits*nplots*(date+1))
                #print('date',date,'all mean',date_mean,'select mean',smean,'diff',abs(date_mean-smean))
                #print('date',date,'all std',date_std,'select std',sdev,'diff',abs(date_std-sdev))
                # scale all data from that date using that mean and sd
                all_data.source_data[nsplits*nplots*date:nsplits*nplots*(date+1)] = (all_data.source_data[nsplits*nplots*date:nsplits*nplots*(date+1)]-smean)/sdev
                
                # name

        # scale by channel if required
        if scale_by_channel:
            all_data.scaler = StandardScaler()
            #print(len(train_ids))
            #print(np.max(all_data.source_data[train_ids]))
            all_data.scaler.fit(all_data.source_data[train_ids]) # scale only on training indices
            all_data.source_data = all_data.scaler.transform(all_data.source_data) # transform all data using that scaling
        
        # reset name of Dataset
        datescaled = 'datescaled' if scale_by_date else 'dateunscaled'
        channelscaled = 'channelscaled' if scale_by_channel else 'channelunscaled'
        all_data.name = '_'.join(['+'.join(all_data.sensors),all_data.target_name,all_data.sampling+'sampling',datescaled,channelscaled,datestr])
        
        train_set = copy.copy(all_data)
        train_set.source_data = train_set.source_data[train_ids]
        train_set.target_data = train_set.target_data[train_ids]
        train_set.name = train_set.name+'_train'+str(seed)+'_fold'+str(fold)
        
        test_set = copy.copy(all_data)
        test_set.source_data = test_set.source_data[test_ids]
        test_set.target_data = test_set.target_data[test_ids]
        test_set.name = test_set.name+'_test'+str(seed)+'_fold'+str(fold)
        
        all_folds.append((train_set,test_set))
            
    return all_folds


class HyperspectralDatasetConcatenated(Dataset):
    
    def __init__(self, dsets):

        self.source_data = np.concatenate((dsets[0].source_data,dsets[1].source_data),axis=1)
        self.target_data = dsets[0].target_data
    
    def __getitem__(self, index):
        return self.source_data[index], self.target_data[index]
        
    def __len__(self) -> int:
        return self.source_data.shape[0]

# list of dates in the dataset
def get_dates(sensor):
    # available dates
    if sensor=='VNIR':
        tw21dates = [210527,210608,210615,210616,210709]# [210527,210608,210615,210616,210624,210709]
    else:
        tw21dates = [210527,210608,210615,210616,210709] # no SWIR data for 210624
        
    tw22dates = [220414,220418,220426,220503,220514,220602,220614,220621,220708]
    tw23dates = [230221,230404,230416,230426,230429,230507,230514,230518,230524,230528,230603,230608,230614,230623,230628,230707]
    
    alldates = tw21dates+tw22dates+tw23dates
    
    datesets = {str(date):[date] for date in alldates}
    
    datesets['2021'] = tw21dates
    datesets['2022'] = tw22dates
    datesets['2023'] = tw23dates
    datesets['alldates']= alldates
    datesets['2021part'] = tw21dates[:-1]
    datesets['2022part'] = tw22dates[4:-1]
    datesets['2023part'] = tw23dates[6:-1]
    datesets['3yr_sel'] = tw21dates[:-1]+tw22dates[4:-1]+tw23dates[6:-1]
    
    datesets['2021_2022'] = tw21dates+tw22dates
    datesets['2021_2023'] = tw21dates+tw23dates
    datesets['2022_2023'] = tw22dates+tw23dates
    
    datesets['2021part_2022part'] = tw21dates[:-1]+tw22dates[4:-1]
    datesets['2021part_2023part'] = tw21dates[:-1]+tw23dates[6:-1]
    datesets['2022part_2023part'] = tw22dates[4:-1]+tw23dates[6:-1]
    
    tw21_extradate = [210527,210608,210615,210616,210624,210709]
    datesets['210624'] = [210624]
    datesets['2021extradate'] = tw21_extradate
    datesets['2021partextradate'] = tw21_extradate[:-1]
    datesets['2021extradate_2022'] = tw21_extradate+tw22dates
    datesets['2021extradate_2023'] = tw21_extradate+tw23dates
    datesets['2021partextradate_2022part'] = tw21_extradate[:-1]+tw22dates[4:-1]
    datesets['2021partextradate_2023part'] = tw21_extradate[:-1]+tw23dates[6:-1]
    
    return datesets
