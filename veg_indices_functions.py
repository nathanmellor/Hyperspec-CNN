import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# code to get the indices for NDVI wavelengths
file = open('data/info/wavelengths.pickle', 'rb')

waves = pickle.load(file)

waves['SWIR']=waves['SWIR'][:-1]




def smoothval(Vdata,wl,offset=2):
    
    wdiff = np.absolute(np.array(waves['VNIR'])-wl)
    xind = np.argmin(wdiff)
    
    return np.median(Vdata[:,xind-offset:xind+offset],axis=1)
    
    
# generalised function return index for any two wavelengths
def genVeg(Vdata,w1,w2,offset=2):
    V1 = smoothval(Vdata,w1,offset)
    V2 = smoothval(Vdata,w2,offset)
    return (V1 - V2)/(V1 + V2)

# NDVI - normalised difference vegetation index
# green area, photosynthetic capacity, N status
def NDVI(Vdata,offset=2):
    R900 = smoothval(Vdata,900,offset)
    R680 = smoothval(Vdata,680,offset)
    
    return (R900 - R680)/(R900 + R680)


# R-NDVI - red normalised difference vegetation index
# green area, photosynthetic capacity, N status
def RNDVI(Vdata,offset=2):
    R780 = smoothval(Vdata,780,offset)
    R670 = smoothval(Vdata,670,offset)

    return (R780 - R670)/(R780 + R670)

# G-NDVI - green normalised difference vegetation index
# green area, photosynthetic capacity, N status
def GNDVI(Vdata,offset=2):
    R780 = smoothval(Vdata,780,offset)
    R550 = smoothval(Vdata,550,offset)

    return (R780 - R550)/(R780 + R550)


# SRa - simple ratio
# Green biomass
def SRa1(Vdata,offset=2):
    R800 = smoothval(Vdata,800,offset)
    R680 = smoothval(Vdata,680,offset)
    return R800/R680
    
def SRa2(Vdata,offset=2):
    R900 = smoothval(Vdata,900,offset)
    R680 = smoothval(Vdata,680,offset)
    return R900/R680


# RARSa - Ratio analysis of reflectance spectra clorophyll a
# Chlorophyll a content
def RARSa(Vdata,offset=2):
    R700 = smoothval(Vdata,700,offset)
    R675 = smoothval(Vdata,675,offset)
    return R675/R700


# RARSb - Ratio analysis of reflectance spectra clorophyll b
# Chlorophyll b content
def RARSb(Vdata,offset=2):
    R700 = smoothval(Vdata,700,offset)
    R675 = smoothval(Vdata,675,offset)
    R650 = smoothval(Vdata,650,offset)
    return R675/(R650*R700)


# RARSc - Ratio analysis of reflectance spectra carotenoid
# Carotenoid
def RARSc(Vdata,offset=2):
    R760 = smoothval(Vdata,760,offset)
    R500 = smoothval(Vdata,500,offset)
    return R760/R500


# NPQI - Normalised pheophytinization index
# Normal chlorophyll degradation; can be used to estimate phenology, pest and diseases
def NPQI(Vdata,offset=2):
    R415 = smoothval(Vdata,415,offset)
    R435 = smoothval(Vdata,435,offset)
    return (R415-R435)/(R415+R435)

# SIPI - Structural independent pigment index
# senescence related to stress
def SIPI(Vdata,offset=2):
    R800 = smoothval(Vdata,800,offset)
    R435 = smoothval(Vdata,435,offset)
    R415 = smoothval(Vdata,415,offset)
    return (R800-R435)/(R415+R435)


# PRI - photochemical reflectance index
# dissipation of excess radiation
def PRI(Vdata,offset=2):
    R531 = smoothval(Vdata,531,offset)
    R570 = smoothval(Vdata,570,offset)
    return  (R531-R570)/(R531+R570)


# WI - water index
# plant water status
def WI(Vdata,offset=2):
    R970 = smoothval(Vdata,970,offset)
    R900 = smoothval(Vdata,900,offset)
    return R970/R900



# NWI-1 - normalised water index 1
# plant water status
def NWI1(Vdata,offset=2):
    R900 = smoothval(Vdata,900,offset)
    R970 = smoothval(Vdata,970,offset)
    return  (R970-R900)/(R970+R900)

# NWI-2 - normalised water index 2
# plant water status
def NWI2(Vdata,offset=2):
    R850 = smoothval(Vdata,850,offset)
    R970 = smoothval(Vdata,970,offset)
    return  (R970-R850)/(R970+R850)


# NWI-3 - normalised water index 3
# plant water status
def NWI3(Vdata,offset=2):
    R880 = smoothval(Vdata,880,offset)
    R970 = smoothval(Vdata,970,offset)
    return  (R970-R880)/(R970+R880)


# NWI-4 - normalised water index 4
# plant water status
def NWI4(Vdata,offset=2):
    R920 = smoothval(Vdata,920,offset)
    R970 = smoothval(Vdata,970,offset)
    return  (R970-R920)/(R970+R920)



def get_indices(Vdata,indices):
    all_indices = np.zeros([Vdata.shape[0],len(indices)])

    #print(Vdata.shape)

    for j,vegind in enumerate(indices):
        all_indices[:,j] = vegind(Vdata)
        
    return np.nan_to_num(all_indices)




