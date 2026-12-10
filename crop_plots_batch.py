import numpy as np

import rasterio
import geopandas
import rasterio.mask

import pickle
import sys
import platform

import copy

year=2021

if platform.system()=='Windows':
    shapefile_rootdir = '../Shared_DSW_data/Shapefiles%s' % year
    data_rootdir = '../Shared_DSW_data/Hyperspectral_data_%s' % year
else:
    shapefile_rootdir = '/data/sbznm/DSW/Shapefiles%s' % year
    data_rootdir = '/data/sbznm/DSW/Hyperspectral_data_%s' % year

# define dates
print(shapefile_rootdir,data_rootdir)

dates={2021:[(8,6),(9,7),(15,6),(16,6),(17,7),(24,6),(27,5)],
        2022:[(2,6),(3,5),(8,7),(14,4),(14,5),(14,6),(18,4),(21,6),(24,3),(26,4)],
        2023:[(3,6),(4,4),(7,5),(7,7),(8,6),(14,5),(14,6),(16,4),(18,5),(21,2),(23,6),(24,5),(26,4),(28,5),(28,6),(29,4)]}


# loop on years
for year in [2021,2022,2023]:
    #loop on dates
    for date in dates[year]:
        day=date[0]
        month=date[1]

        date1='%02d_%02d_%s' % (day,month,str(year))
        date2='%02d%02d%s' % (day,month,str(year)[-2:])

        outdate='%s%02d%02d' % (str(year)[-2:],month,day)

        # loop on sensor
        for sensor in ['VNIR','SWIR']:
            print(date1,date2,outdate,sensor)

            # get shape file for date/sensor
            if year==2023:
                shp = geopandas.read_file('%s/reindexed_25cm_outer_Buffer_Plots.geojson' % shapefile_rootdir) # SWIR and VNIR shapefiles are identical
                
            if year==2022:
                shp = geopandas.read_file('%s/resized_%02d%02d22_%s.geojson' % (shapefile_rootdir,day,month,sensor))

            if year==2021:
                shp = geopandas.read_file('%s/Diversity_%s_%s_Plots.geojson' % (shapefile_rootdir,date2,sensor))

            shp=shp.to_crs('epsg:4326')
            
            # make index - bsaed on numbering starting bottom left, then increasing up then down alternate columns
            npline=60
            nlines=6
            # container for plot ids
            lines = {1:[],2:[],3:[],4:[],5:[],6:[]}

            linenos=[1,2,3,4,5,6]

            count=1

            # 2021,2022 has increasing line labels from sensor north to south rather than south/north - i.e. line 6 is southernmost 
            if year in [2021,2022]:
                linenos.reverse()
                
            for position in range(npline):
                for line in linenos:
                    lines[line].append(count)
                    count=count+1
                linenos.reverse()
                
            # hack because the numbering system is different every year
            if year == 2021:
                lines = {1:list(range(1,61)),2:list(range(61,121)),3:list(range(121,181)),4:list(range(181,241)),5:list(range(241,301)),6:list(range(301,361))}

            transforms = {}
            # loop on sensor lines
            for line in range(1,nlines+1):
                print('line',line,lines[line])
                # loop through plots
                for plotid in lines[line]:
                    # get raster file 2022,2023 should have FULL all caps
                    with rasterio.open('%s/%s/Diversity_%s_%s_Line_%01d_Full' % (data_rootdir,date1,date2,sensor,line)) as src:
                        #print(sensor,'line',line,'number',plotid)
                        mask = shp.geometry[shp.plot_id==plotid].item()

                        out_image, out_transform = rasterio.mask.mask(src, [mask], crop=True)
                        # last wavelength in SWIR always zero
                        if sensor=='SWIR':
                            out_image = out_image[:-1,:,:]
                        np.save('%s/cropped_data/%s_%s_%03d.npy' % (data_rootdir,outdate,sensor,plotid),out_image)
                        transforms[plotid] = copy.copy(out_transform)
                        
            # not used but kept in case
            with open('%s/cropped_transforms/%s_%s.pickle' % (data_rootdir,sensor,outdate) , 'wb') as handle:
                pickle.dump(transforms, handle, protocol=pickle.HIGHEST_PROTOCOL)
                
            print('done')
            sys.stdout.flush()

        
