import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import datetime as dt
import numpy as np
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score
from veg_indices_functions import get_indices,NDVI,GNDVI,NPQI,NWI1,NWI2,NWI3,NWI4,PRI,RARSa,RARSb,RARSc,RNDVI,SIPI,SRa1,SRa2,WI
from hyperspectral_training import hyperspec_predict,hyperspec_adjust_y_splits_dates
import os
import copy
from hyperspectral_datasets import HyperspectralDataset, get_dates

from sklearn.linear_model import LinearRegression,Ridge

def train_test_plot(train_set,test_set,model,nsplits=1,out_dir = None, show=False, outtype = 'pdf', title = None, indices=[], outname=None, ylimits=None, av_by_date=True):
    sns.set_theme(style="darkgrid")
    fsize=16
    
    train_date = train_set.datestr
    test_date = test_set.datestr
    sensors = train_set.sensors
    datesets=get_dates(sensors[0])

    # calculate basic stats
    y_train = train_set[:][1]
    y_test = test_set[:][1]
    
    ndate_train = len(datesets[train_date]) if av_by_date else 1
    ndate_test = len(datesets[test_date]) if av_by_date else 1
    if nsplits>1:
        
        y_train = hyperspec_adjust_y_splits_dates(y_train,nsplits=nsplits,ndates=ndate_train)
        y_test = hyperspec_adjust_y_splits_dates(y_test,nsplits=nsplits,ndates=ndate_test)
        
    if type(model)in [Ridge,LinearRegression]:
        if len(indices)>0:
            x_train = get_indices(train_set[:][0],indices)
            x_test = get_indices(test_set[:][0],indices)
        else:
            x_train = train_set[:][0]
            x_test = test_set[:][0]
            
        y_train_pred = model.predict(x_train)
        y_test_pred = model.predict(x_test)
        
        if nsplits>1:
            y_train_pred = hyperspec_adjust_y_splits_dates(y_train_pred,nsplits=nsplits,ndates=ndate_train)
            y_test_pred = hyperspec_adjust_y_splits_dates(y_test_pred,nsplits=nsplits,ndates=ndate_test)
    else:
        y_train_pred = hyperspec_predict(model, train_set, nsplits=nsplits,ndates=ndate_train)
        y_test_pred = hyperspec_predict(model, test_set,nsplits=nsplits,ndates=ndate_test)

    # calculate basic stats
    acc=3
    rmse_train = np.format_float_positional(np.sqrt(mean_squared_error(y_train,y_train_pred)),precision=3)
    rmse_test = np.format_float_positional(np.sqrt(mean_squared_error(y_test,y_test_pred)),precision=3)
    r2test = np.format_float_positional(r2_score(y_test,y_test_pred),precision=3)
    r2train = np.format_float_positional(r2_score(y_train,y_train_pred),precision=3)

    
    # calculate axes limits
    yall = np.concatenate((y_train_pred,y_test_pred),axis=0)
    yrange=[np.min(yall),np.max(yall)]
    xall = np.concatenate((y_train,y_test),axis=0)
    xrange=[np.min(xall),np.max(xall)]

    ypos = xrange[1]-((xrange[1]-xrange[0])/20)
    ystep = (xrange[1]-xrange[0])/15
    xpos = xrange[0]
    
    plot_name = '_'.join([model.__class__.__name__,train_set.name])
    
    if title==None:
        plt.title(plot_name, loc='left', fontsize = fsize)
    else:
        plt.title(title, loc='left', fontsize = fsize)

    plt.plot(y_train,y_train_pred,'bx',label='training (%s)' % train_date[:4])
    plt.plot(y_test,y_test_pred,'rx',label='test (%s)' % test_date[:4],alpha=0.5)
    plt.plot(np.linspace(xrange[0],xrange[1]),np.linspace(xrange[0],xrange[1]),':',color='0.1',label='target')
    plt.text(xpos,ypos,'train rmse = %s' % rmse_train,fontsize=fsize-4)
    plt.text(xpos,ypos-ystep,'test rmse = %s' % rmse_test,fontsize=fsize-4)
    plt.text(xpos,ypos-2*ystep,'train $r^2$= %s' % r2train,fontsize=fsize-4)
    plt.text(xpos,ypos-3*ystep,'test $r^2$= %s' % r2test,fontsize=fsize-4)

    plt.xlabel('grain yield (t/ha)', fontsize=fsize)
    plt.ylabel('predicted grain yield (t/ha)',fontsize=fsize)
    plt.legend(loc='lower right',fontsize=fsize)
    if ylimits is not None:
        plt.ylim(ylimits)
    if outname is not None:
        plot_name = outname


    if out_dir is not None:
        if not os.path.exists(out_dir):
            os.mkdir(out_dir)
        plt.savefig('%s/%s_scatter.%s' % (out_dir,plot_name,outtype))

    if show:
        plt.show()
    plt.close()



def three_season_plot(train_set,test_set,model,nsplits=1,out_dir = None, show=False, outtype = 'pdf', title = None, indices=[], outname=None):
    
    sns.set_theme(style="darkgrid")
    fsize=16
    
    sensors = train_set.sensors
    datesets=get_dates(sensors[0])
    sampling = train_set.sampling
    train_dates = train_set.datestr
    target = train_set.target_name
    
    test_date = test_set.datestr
    
    train_names = train_dates.split('_')

    season_sizes={}
    for sname in train_names+[test_date]:
        season_sizes[sname]=len(HyperspectralDataset(sname, sensors = sensors, target = target, sampling = sampling))

    seasons={}
    
    train1 = copy.copy(train_set)
    train1.source_data = train1.source_data[:season_sizes[train_names[0]]]
    train1.target_data = train1.target_data[:season_sizes[train_names[0]]]
    seasons[train_names[0]]=train1
    
    train2 = copy.copy(train_set)
    train2.source_data = train2.source_data[season_sizes[train_names[0]]:]
    train2.target_data = train2.target_data[season_sizes[train_names[0]]:]
    seasons[train_names[1]]=train2

    seasons[test_date]=test_set

    yvals={sname:dset[:][1] for sname,dset in seasons.items()}

    if nsplits>1:
        for sname,yval in yvals.items():
            yvals[sname] = hyperspec_adjust_y_splits_dates(yval,nsplits=nsplits,ndates=len(datesets[sname]))

    if type(model)in [Ridge,LinearRegression]:
        xvals = {}
        if len(indices)>0:
            for sname,dset in seasons.items():
                xvals[sname] = get_indices(dset[:][0],indices)
        else:
            for sname,dset in seasons.items():
                xvals[sname] = dset[:][0]
                
        yvals_pred = {}

        for sname,xval in xvals.items():
            yvals_pred[sname] = model.predict(xval)
        
        if nsplits>1:
            for sname,yval_pred in yvals_pred.items():
                yvals_pred[sname] = hyperspec_adjust_y_splits_dates(yval_pred,nsplits=nsplits,ndates=len(datesets[sname]))

    else:
        yvals_pred = {}
        for sname,dset in seasons.items():
            yvals_pred[sname] = hyperspec_predict(model, dset, nsplits=nsplits,ndates=len(datesets[sname]))


    # calculate basic stats
    acc=3
    y_train = np.concatenate((yvals[train_names[0]],yvals[train_names[1]]),axis=0)
    y_train_pred = np.concatenate((yvals_pred[train_names[0]],yvals_pred[train_names[1]]),axis=0)

    y_test = yvals[test_date]
    y_test_pred = yvals_pred[test_date]

    rmse_train = np.format_float_positional(np.sqrt(mean_squared_error(y_train,y_train_pred)),precision=3)
    rmse_test = np.format_float_positional(np.sqrt(mean_squared_error(y_test,y_test_pred)),precision=3)
    r2train = np.format_float_positional(r2_score(y_train,y_train_pred),precision=3)
    r2test = np.format_float_positional(r2_score(y_test,y_test_pred),precision=3)
    
    # calculate axes limits
    yall = np.concatenate(tuple(yvals_pred.values()),axis=0)
    yrange=[np.min(yall),np.max(yall)]
    xall = np.concatenate(tuple(yvals.values()),axis=0)
    xrange=[np.min(xall),np.max(xall)]

    ypos = xrange[1]-((xrange[1]-xrange[0])/20)
    ystep = (xrange[1]-xrange[0])/15
    xpos = xrange[0]
    
    plot_name = '_'.join([model.__class__.__name__,train_set.name])

    if title==None:
        plt.title(plot_name, loc='left', fontsize = fsize)
    else:
        plt.title(title, loc='left', fontsize = fsize)

    style = ['bx','gx','rx']
    label = {test_date:'%s (test)' % test_date[:4], train_names[0]:'%s (train)' % train_names[0][:4], train_names[1]:'%s (train)' % train_names[1][:4]}

    for i,sname in enumerate(sorted(yvals.keys())):
        plt.plot(yvals[sname],yvals_pred[sname],style[i],label=label[sname],alpha=0.5)

    plt.plot(np.linspace(xrange[0],xrange[1]),np.linspace(xrange[0],xrange[1]),':',color='0.1',label='target')
    plt.text(xpos,ypos,'train rmse = %s' % rmse_train,fontsize=fsize-4)
    plt.text(xpos,ypos-ystep,'test rmse = %s' % rmse_test,fontsize=fsize-4)
    plt.text(xpos,ypos-2*ystep,'train $r^2$= %s' % r2train,fontsize=fsize-4)
    plt.text(xpos,ypos-3*ystep,'test $r^2$= %s' % r2test,fontsize=fsize-4)

    plt.xlabel('grain yield (t/ha)', fontsize=fsize)
    plt.ylabel('predicted grain yield (t/ha)',fontsize=fsize)
    plt.legend(loc='lower right',fontsize=fsize)

    if outname is not None:
        plot_name = outname


    if out_dir is not None:
        if not os.path.exists(out_dir):
            os.mkdir(out_dir)
        plt.savefig('%s/%s_scatter.%s' % (out_dir,plot_name,outtype))

    if show:
        plt.show()
    plt.close()


def plot_results_by_date(lines,sensors,datestr,title=None,savename=None,show=False,
                colours='gbrmcyk',
                markers='ov^sp*',
                lstyles=['-','--','-.',':','-'],
                fsize = 14,
                lwidth = 1,
                bsize = 3,
                msize = 5,
                dinterval = 7):
    # Apply Seaborn theme
    sns.set_theme(style="darkgrid")
    
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d/%m/%Y'))
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
    plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=dinterval))
    
    for i,(name,(vals,errs)) in enumerate(lines.items()):

        #datesets = get_dates('SWIR' if 'SWIR' in sensors[i] else 'VNIR')
        
        datesets = get_dates('VNIR')
        xdatestr = datestr
        #if datestr=='2021' and 'SWIR' not in sensors[i].split('_'):
        #    xdatestr='2021extradate'

        xdates = datesets[xdatestr]
        
        #if datestr=='2023':
        #    xdates=xdates[1:] # omit february date in 2023
        #    vals=vals[1:]
        #    errs=errs[1:]
        
        dates = [str(date) for date in xdates]
        x = [dt.datetime.strptime(d,'%y%m%d').date() for d in dates]

        plt.errorbar(x,vals,yerr=errs,color=colours[i],marker=markers[i], capsize=bsize, label = name,linewidth=lwidth,elinewidth=lwidth,markersize=msize,linestyle=lstyles[i])
    #plt.gca().set_xticks(x)
    plt.gcf().autofmt_xdate()
    
    if title is not None:
        plt.title(title,loc='left',fontsize=fsize)
    plt.ylabel('rmse predicted vs actual grain yield (t/ha)',fontsize=fsize-2)
    plt.legend(fontsize=fsize-4)

    if savename is not None:
        plt.savefig(savename)
    if show:
        plt.show()
    
    plt.close()
