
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

def hyperspec_train_VAE(model, train_set, epochs, learning_rate=0.01, logstep = 5, printstep = 25,
                    validation_set = None, logger = False,
                    lspace = 50,
                    batch_size = 360, shuffle = True, kld_weight = 0.001):
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        print("cuda unavailable")
        device = torch.device("cpu")
        
    train_loader = torch.utils.data.DataLoader(train_set,batch_size=batch_size, shuffle = shuffle)
        
    train_name = '_'.join([model().__class__.__name__,str(lspace),train_set.name])
    
    # TODO: check existing snapshot to set best loss
    try:
        temp_model = model(in_channels = train_set.ch_count,latent_dim = lspace)
        temp_model.load_state_dict(torch.load('snapshots/%s_best.pt' % train_name, map_location=torch.device(device)))
        bestloss = hyperspec_validate_VAE(temp_model, train_set)
        print('found best loss of',bestloss)
    except FileNotFoundError:
        bestloss = 50.0

    
    # reset model
    model = model(in_channels = train_set.ch_count,latent_dim = lspace)
    model.to(device)
    
    #optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    optimizer = optim.Adam(model.parameters(), lr=0.00001)
    #optimizer = optim.RMSprop(model.parameters())

    # MSE loss will calculate Mean Squared Error between the inputs 
    #loss_function = nn.MSELoss()    

    # intial output
    train_loss = hyperspec_validate_VAE(model, train_set)
    print('initial training loss =', train_loss)
    if validation_set is not None:
        valid_loss = hyperspec_validate_VAE(model, validation_set)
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
            
            # set gradient to zero
            optimizer.zero_grad()

            # feed inputs into model
            results = model.forward(data)
            
            # calculating loss 
            loss = model.loss_function(*results, M_N=kld_weight)
            
            # calculate gradient of each parameter
            loss['loss'].backward()
            train_loss += loss['loss'].item()*len(data)
            
            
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
                valid_loss = hyperspec_validate_VAE(model, validation_set)
            train_loss = hyperspec_validate_VAE(model, train_set)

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


def hyperspec_validate_VAE(model, validation_set, batch_size = 360, kld_weight = 0.001):
    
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
        for data, _ in validation_loader:
            # prepare input data
            data = data.unsqueeze(1)
            data = data.to(device, dtype=torch.float)
            
            # feed inputs into model
            results = model.forward(data)
            
            # calculating loss 
            loss = model.loss_function(*results, M_N=kld_weight)
            test_loss += loss['loss'].item()*len(data)
    
    test_loss=test_loss/len(validation_loader.dataset)

    return(np.sqrt(test_loss))


def get_trained_model_VAE(model_handle, train_set, lspace = 50):

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    train_name = '_'.join([model_handle().__class__.__name__,str(lspace),train_set.name.replace(train_set.target_name,'auto')])
    
    try:
        model = model_handle(in_channels=train_set.ch_count, latent_dim = lspace)
        model.load_state_dict(torch.load('snapshots/%s_best.pt' % train_name, map_location=torch.device(device)))
        return model
        
    except FileNotFoundError:
        print('training run',train_name,'not found')
        import sys
        sys.exit()
