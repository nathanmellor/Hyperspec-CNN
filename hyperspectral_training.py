
#from sklearn.preprocessing import StandardScaler
#import pandas as pd
#import numpy as np
import torch
import torch.nn as nn
#from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
#import platform
import sys
from logger import Logger
import numpy as np
np.seterr(all="ignore")
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression,Ridge
from veg_indices_functions import get_indices,NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI
from VAE_models import VAE_regressor

def hyperspec_train(model, train_set, epochs, learning_rate=0.01, logstep = 5, printstep = 25,
                    validation_set = None, logger = False,
                    autoencoder = False,
                    batch_size = 360, shuffle = True):
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        print("cuda unavailable")
        device = torch.device("cpu")
        
    train_loader = torch.utils.data.DataLoader(train_set,batch_size=batch_size, shuffle = shuffle)
    #if validation_set is not None:
    #    validation_loader = torch.utils.data.DataLoader(validation_set,batch_size=batch_size, shuffle = shuffle)
    if model == VAE_regressor:
        train_name = '_'.join([model().__class__.__name__,str(train_set.ch_count),train_set.name])
        print('***',train_name)
    else:
        train_name = '_'.join([model().__class__.__name__,train_set.name])
    
    # TODO: check existing snapshot to set best loss
    try:
        temp_model = model(hsize=train_set.ch_count)
        temp_model.load_state_dict(torch.load('snapshots/%s_best.pt' % train_name, map_location=torch.device(device)))
        bestloss = hyperspec_validate(temp_model, train_set, autoencoder = autoencoder)
        print('found best loss of',bestloss)
    except FileNotFoundError:
        bestloss = 50.0

    
    # reset model
    model = model(hsize=train_set.ch_count)
    model.to(device)
    
    #optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    optimizer = optim.Adam(model.parameters())
    #optimizer = optim.RMSprop(model.parameters())

    # MSE loss will calculate Mean Squared Error between the inputs 
    loss_function = nn.MSELoss()    

    # intial output
    train_loss = hyperspec_validate(model, train_set, autoencoder = autoencoder)
    print('initial training loss =', train_loss)
    if validation_set is not None:
        valid_loss = hyperspec_validate(model, validation_set, autoencoder = autoencoder)
        print('initial validation loss =', valid_loss)

    if logger:
        
        if validation_set is not None:
            header = ['epoch','training_loss','validation_loss']
        else:
            header = ['epoch','training_loss']
            
        train_logger = Logger('logs/%s.log' % train_name, False, header)
        if validation_set is not None:
            log_result = {'epoch':0, 'training_loss':train_loss,'validation_loss':valid_loss}
        else:
            log_result = {'epoch':0, 'training_loss':train_loss}
        train_logger.log(log_result)

    print('====Training start====')
    sys.stdout.flush()
    for epoch in range(epochs):

        train_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            # prepare input data
            data = data.unsqueeze(1)
            data = data.to(device, dtype=torch.float)

            if autoencoder:
                target = data
            else:
                target = target.unsqueeze(1)
                target = target.to(device,dtype=torch.float)
            
            # set gradient to zero
            optimizer.zero_grad()
            
            # feed inputs into model
            recon_x = model(data)
            #print(recon_x.shape,target.shape)
            # calculating loss
            loss = loss_function(recon_x, target)
            
            # calculate gradient of each parameter
            loss.backward()
            train_loss += loss.item()*len(data)
            
            # update the weight based on the gradient calculated
            optimizer.step()
            
        train_loss=train_loss/len(train_loader.dataset)
        train_loss=np.sqrt(train_loss)
        
        if (epoch+1)%printstep==0:
            print('Epoch: {} Average loss: {:.9f}'.format(epoch+1, train_loss ))
            sys.stdout.flush()

        if (epoch+1)%logstep==0:
            # optional initial validation loss
            if validation_set is not None:
                valid_loss = hyperspec_validate(model, validation_set, autoencoder = autoencoder)
            train_loss = hyperspec_validate(model, train_set, autoencoder = autoencoder)

            if train_loss<bestloss:
                torch.save(model.state_dict(),  'snapshots/%s_best.pt' % train_name)
                bestloss=train_loss
                
            if logger:
                if validation_set is not None:
                    log_result = {'epoch':epoch+1, 'training_loss':train_loss,'validation_loss':valid_loss}
                else:
                    log_result = {'epoch':epoch+1, 'training_loss':train_loss}
                train_logger.log(log_result)
                
    print('====Training finish====')

    sys.stdout.flush()

    return model
    
    
def get_trained_model(model_handle, train_set, indices = [], alpha = 0.3):
    
    if model_handle == Ridge:
        
        alp=alpha
        
        x_train = train_set[:][0]
        y_train = train_set[:][1]

        # define and train model
        model = model_handle(alpha=alp)
        model.fit(x_train,y_train)

        return model
    
    elif model_handle == LinearRegression:
        x_train = get_indices(train_set[:][0],indices)
        y_train = train_set[:][1]

        # define and train model
        model = model_handle()
        model.fit(x_train,y_train)
        
        return model
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        
        if model_handle==VAE_regressor:
            train_name = '_'.join([model_handle().__class__.__name__,str(train_set.ch_count),train_set.name])
        else:
            train_name = '_'.join([model_handle().__class__.__name__,train_set.name])
        
        try:
            model = model_handle(hsize=train_set.ch_count)
            model.load_state_dict(torch.load('snapshots/%s_best.pt' % train_name, map_location=torch.device(device)))
            return model
            
        except FileNotFoundError:
            print('training run',train_name,'not found')
            import sys
            sys.exit()
    
def hyperspec_validate(model, validation_set, batch_size = 360, autoencoder = False):
    
    validation_loader = torch.utils.data.DataLoader(validation_set,batch_size=batch_size)
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    model.to(device)

    model.eval()

    test_loss = 0
    
    loss_function = nn.MSELoss()
    
    with torch.no_grad():
        for data, target in validation_loader:
            # prepare input data
            data = data.unsqueeze(1)
            data = data.to(device, dtype=torch.float32)      

            if autoencoder:
                target = data
            else:
                target = target.unsqueeze(1)
                target = target.to(device,dtype=torch.float)

            # feed inputs into model
            recon_x = model(data)
            
            # calculating loss 
            loss = loss_function(recon_x, target)
            test_loss += loss.item()*len(data)
    
    test_loss=test_loss/len(validation_loader.dataset)

    return(np.sqrt(test_loss))
"""
def hyperspec_predict_sklearn(model, dset,  nsplits = 1, ndates=1):
    
    xvals = dset[:][0]
    
    y_vals = model.predict(xvals)

    if nsplits > 1:
        y_vals = hyperspec_adjust_y_splits_dates(y_vals,nsplits=nsplits)

    if ndates > 1:
        y_vals = hyperspec_adjust_y_splits_dates(y_vals,ndates=ndates)

    return y_vals


def hyperspec_ridge_train(train_set,alp = 0.03):

    x_train = train_set[:][0]
    y_train = train_set[:][1]

    # define and train model
    model = Ridge(alpha=alp)
    model.fit(x_train,y_train)

    return model
    
def hyperspec_ridge_loss(model,dset,nsplits=1):
    
    x_vals = dset[:][0]
    y_vals = dset[:][1]
    
    y_pred = model.predict(x_vals)

    if nsplits>1:
        y_vals = hyperspec_adjust_y_splits_dates(y_vals,nsplits=nsplits)
        y_pred = hyperspec_adjust_y_splits_dates(y_pred,nsplits=nsplits)
        
    rmse = np.sqrt(mean_squared_error(y_vals,y_pred))
    
    return rmse
    
def hyperspec_MI_loss(model,x_vals,y_vals,nsplits=1):
    
    y_pred = model.predict(x_vals)

    if nsplits>1:
        y_vals = hyperspec_adjust_y_splits_dates(y_vals,nsplits=nsplits)
        y_pred = hyperspec_adjust_y_splits_dates(y_pred,nsplits=nsplits)
        
    rmse = np.sqrt(mean_squared_error(y_vals,y_pred))
    
    return rmse

"""
def hyperspec_predict(model,dataset, batch_size = 360, nsplits=1, ndates=1):
    
    dataloader = torch.utils.data.DataLoader(dataset,batch_size=batch_size)
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    model.to(device)
    model.eval()
    y_out = np.zeros([len(dataloader.dataset),1])
    with torch.no_grad():
        for idx,(data, target) in enumerate(dataloader):
            data = data.unsqueeze(1)
            data = data.to(device, dtype=torch.float)
            result = model(data)
            y_out[idx*dataloader.batch_size:idx*dataloader.batch_size+len(data)] = np.array(result.detach().cpu())
            
    y_out = np.squeeze(y_out)
    
    if nsplits>1:
        y_out = hyperspec_adjust_y_splits_dates(y_out,nsplits=nsplits)

    if ndates>1:
        y_out = hyperspec_adjust_y_splits_dates(y_out,ndates=ndates)

    return y_out

def hyperspec_predict_2(model, dataset, batch_size = 360, nsplits=1, ndates=1, indices=[]):
    
    if type(model)==Ridge:
        
        x_vals = dataset[:][0]
        y_vals = dataset[:][1]
        
        y_pred = model.predict(x_vals)

        if nsplits>1:
            #y_vals = hyperspec_adjust_y_splits_dates(y_vals,nsplits=nsplits)
            #y_pred = hyperspec_adjust_y_splits_dates(y_pred,nsplits=nsplits)
            y_vals = hyperspec_adjust_y_splits_dates(y_vals,nsplits=nsplits,ndates=ndates)
            y_pred = hyperspec_adjust_y_splits_dates(y_pred,nsplits=nsplits,ndates=ndates)
        #rmse = np.sqrt(mean_squared_error(y_vals,y_pred))
        
        return y_pred, y_vals
    
    elif type(model)==LinearRegression:
        
        x_vals = get_indices(dataset[:][0],indices)
        y_vals = dataset[:][1]
        
        y_pred = model.predict(x_vals)

        if nsplits>1:
            #y_vals = hyperspec_adjust_y_splits_dates(y_vals,nsplits=nsplits)
            #y_pred = hyperspec_adjust_y_splits_dates(y_pred,nsplits=nsplits)
            y_vals = hyperspec_adjust_y_splits_dates(y_vals,nsplits=nsplits,ndates=ndates)
            y_pred = hyperspec_adjust_y_splits_dates(y_pred,nsplits=nsplits,ndates=ndates)
            
        
        return y_pred, y_vals

    else:
        dataloader = torch.utils.data.DataLoader(dataset,batch_size=batch_size)
        
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        
        model.to(device)
        model.eval()
        y_out = np.zeros([len(dataloader.dataset),1])
        with torch.no_grad():
            for idx,(data, target) in enumerate(dataloader):
                data = data.unsqueeze(1)
                data = data.to(device, dtype=torch.float)
                result = model(data)
                y_out[idx*dataloader.batch_size:idx*dataloader.batch_size+len(data)] = np.array(result.detach().cpu())
                
        y_out = np.squeeze(y_out)
        
        if nsplits>1:
            y_out = hyperspec_adjust_y_splits_dates(y_out,nsplits=nsplits)

        if ndates>1:
            y_out = hyperspec_adjust_y_splits_dates(y_out,ndates=ndates)
        
        y_vals = dataset[:][1]
        y_vals = hyperspec_adjust_y_splits_dates(y_vals,nsplits=nsplits,ndates=ndates)
        
        return y_out, y_vals

def hyperspec_test(model, dataset, nsplits=1, ndates=1, indices=[]):
    
    if type(model)==Ridge:
        
        x_vals = dataset[:][0]
        y_vals = dataset[:][1]
        
        y_pred = model.predict(x_vals)

        if nsplits>1:
            y_vals = hyperspec_adjust_y_splits_dates(y_vals,nsplits=nsplits,ndates=ndates)
            y_pred = hyperspec_adjust_y_splits_dates(y_pred,nsplits=nsplits,ndates=ndates)
        rmse = np.sqrt(mean_squared_error(y_vals,y_pred))
        
        return rmse
    
    elif type(model)==LinearRegression:
        
        x_vals = get_indices(dataset[:][0],indices)
        y_vals = dataset[:][1]
        
        y_pred = model.predict(x_vals)

        if nsplits>1:
            y_vals = hyperspec_adjust_y_splits_dates(y_vals,nsplits=nsplits,ndates=ndates)
            y_pred = hyperspec_adjust_y_splits_dates(y_pred,nsplits=nsplits,ndates=ndates)
            
        rmse = np.sqrt(mean_squared_error(y_vals,y_pred))
        
        return rmse
        
    else:
        
        y_input = dataset[:][1]
        if nsplits>1:
            y_input = hyperspec_adjust_y_splits_dates(y_input,nsplits=nsplits)
        if ndates>1:
            y_input = hyperspec_adjust_y_splits_dates(y_input,ndates=ndates)

        y_predict = hyperspec_predict(model,dataset, nsplits=nsplits, ndates=ndates)

        test_loss = np.sqrt(mean_squared_error(y_input, y_predict))
        
        return test_loss
 
def hyperspec_adjust_y_splits_dates(yvals,nsplits=1,ndates=1):

    if nsplits > 1:
        yvals = yvals.reshape([int(yvals.shape[0]/nsplits),nsplits])
        yvals = np.mean(yvals,axis=1)

    if ndates > 1:
        yvals = yvals.reshape([ndates,int(yvals.shape[0]/ndates)])
        yvals = np.mean(yvals,axis=0)

    return yvals

