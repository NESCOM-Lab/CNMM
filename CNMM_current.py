# Convolutional Neural Mass Model Class Implementation for Transmembrane Current Prediction
# by Duy-Tan Jonathan Pham
# duytanph@usc.edu


import bases
import numpy as np
import h5py
import pickle
import time as cookie
from scipy import signal, stats
from itertools import product
from numba import jit
from sklearn.linear_model import Ridge
import importlib.util
import sys
import matplotlib
from matplotlib import pyplot as plt
import matplotlib.colors as clrs
import h5py
from CNMM import CNMM, link
from scipy.interpolate import interp1d

class CNMM_current(CNMM):
    
    def __init__(self, params_fname: str = None, *, params = None):
        
        # Check if params_fname was given or if params were directly given as a module
        # if BOTH are given, the given module is prioritized
        if params is not None:
            super().__init__(params = params)
        elif params_fname is not None:
            params = import_module_from_file(params_fname)
            super().__init__(params_fname = params_fname)
        else:
            raise ValueError("Either params or params_fname must be provided")
            
        
        
        # Set the y values to contain CURRENT, not spike density
        # params = import_module_from_file(params_fname)
        dir_data = params.dir_data
        tstart_train = params.tstart_train
        tstop_train = params.tstop_train
        coup_current = params.coup_current
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        self.layer_current = params.layer_current # what layer do we want to estimate current at?
        
        # Open currents data file
        with h5py.File(params.dir_current+'nmm_currents_w_area.h5', 'r') as dset:
            self.y = dset[self.layer_current]
            
            # INTERPOLATE TO TRES
            original_times = np.arange(0,self.tstop,1) # resolution of current data is 1 ms
            new_times = np.arange(0,self.tstop,self.tres)
            interp_func = interp1d(original_times, self.y, kind = 'linear', axis = 2)
            self.y = interp_func(new_times)
            
        try:
            tbin = int(np.ceil((tstop_train-tstart_train)/self.tres)) # number of time bins
            istart = int(tstart_train/self.tres)
        except TypeError:
            tbin = int(np.ceil((self.tstop-self.tstart)/self.tres)) # number of time bins
            istart = 0
    
        self.y = self.y[:,:,istart:istart+self.tbin]
        self.y_truth = self.y.copy()
        self.y_stand = np.zeros([self.y.shape[0],self.y.shape[1],self.y.shape[2]])
        self.y_stds = np.zeros([self.y.shape[0],self.y.shape[1]])
        self.y_means = np.zeros([self.y.shape[0],self.y.shape[1]]) # indexed by bby, bbx
        
        # Replace the feedback signals of spike density to CURRENT
        if coup_current: # Flag for making the coupling signal current or spike density
            self.x[:,:,:,2][:,:,1:] = self.y[:,:,:tbin-1]
        else: # else, only replace the feedback signal with current
            self.x[:,:,:,2][bb_y,bb_x,1:] = self.y[bb_y,bb_x,:tbin-1]
        
        # Standardize
        for bby in range(self.ybin):
            for bbx in range(self.xbin):
                # standardize y
                y_mean = np.mean(self.y[bby,bbx,:])
                y_std = np.std(self.y[bby,bbx,:])
                x_mean = np.mean(self.x[bby,bbx,:,2])
                x_std = np.std(self.x[bby,bbx,:,2])
                if y_std == 0: # set to 1 if all zeros (edge case)
                    y_std = 1
                self.y_means[bby,bbx] = y_mean
                self.y_stds[bby,bbx] = y_std
                self.y_stand[bby,bbx,:] = (self.y[bby,bbx,:] - y_mean)/y_std
                
                # record the new means and stds since they got replaced with current
                self.x_means[bby,bbx,2] = x_mean
                self.x_stds[bby,bbx,2] = x_std
        
        # Replace the STANDARDIZED feedback signals of spike density to CURRENT
        self.x_stand[:,:,:,2][:,:,1:] = self.y_stand[:,:,:tbin-1]
        
        
        
        self.y_val = self.y[bb_y,bb_x,self.idx_split+self.M:]
        
        if self.stand:
            self.y_linked, self.norm_factor = link(self.y_stand[bb_y, bb_x], self.linktype, swap_val = self.swap_val, ratio = params.logit_ratio)
        else:
            self.y_linked, self.norm_factor = link(self.y[bb_y, bb_x], self.linktype, swap_val = self.swap_val, ratio = params.logit_ratio)
        

    
        
      
def import_module_from_file(filepath):
    # Extract the module name from the file path
    module_name = filepath.rsplit('/', 1)[-1].replace('.py', '')
    
    # Create a module spec from the file path
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    
    return module





