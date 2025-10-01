# Convolutional Neural Mass Model Class Implementation for Spike Density Prediction
# by Duy-Tan Jonathan Pham
# duytanph@usc.edu

import bases
import numpy as np
import h5py
import pickle
from scipy import signal, stats
from numba import jit
from sklearn.linear_model import Ridge
import importlib.util
import sys
import gc
from matplotlib import pyplot as plt
import matplotlib.colors as clrs
import h5py
from types import SimpleNamespace

class CNMM():
    
    def __init__(self, params_fname: str = None, *, params = None):
        
        # Check if params_fname was given or if params were directly given as a module
        # if BOTH are given, the given module is prioritized
        
        if params is not None:
            self.load_data(params)
        elif params_fname is not None:
            params = import_module_from_file(params_fname)
            self.load_data(params)
        else:
            raise ValueError("Either params or params_fname must be provided")
        
    def load_data(self, params):
        """
        This function loads in parameters from the given params_fname to the class object
        
        params
            params_fname - string containing the name of the python file holding the parameter values
        """
        
        dir_data = params.dir_data
        data_fname = params.data_fname
        linktype = params.linktype
        btype_s = getattr(params,'btype_s','Chebyshev')
        btype_t = getattr(params,'btype_t','Laguerre')
        orth = params.orth
        gauss = params.gauss # gaussian normalization
        swap_val = params.swap_val
        M = params.M
        logit_ratio = params.logit_ratio
        dummy_mode = params.dummy_mode
        thresh = getattr(params,'thresh',1)
        round_flag = getattr(params,'round_flag',1)
        tstart_train = params.tstart_train
        tstop_train = params.tstop_train
        lambda_ridge = getattr(params,'lambda_ridge',1)
        coef_estimator = getattr(params,'coef_estimator','ridge')
        float_size = getattr(params,'float_size',np.float32)
        order_x_ks = params.order_x_ks
        order_y_ks = params.order_y_ks
        order_x_bs = params.order_x_bs
        order_y_bs = params.order_y_bs
        order_t_ks = params.order_t_ks
        order_t_bs = params.order_t_bs
        bin_mode = getattr(params,'bin_mode','center')
        fit_func = getattr(params,'fit_func','mse')
        num_alphas = getattr(params,'num_alphas',[2,2,1,2])
        kernel_labels = params.kernel_labels
        s_contained = getattr(params,'s_contained',[0,0,1,0])
        smooth_flags = getattr(params,'smooth_flags', [0,0,0])
        w_gauss = getattr(params,'w_gauss',[100,10,10])
        self.current_mode = getattr(params,'current_mode',0)
        
        stand = params.stand
        
        # retrieve the basic parameters from the input output data
        with h5py.File(dir_data+data_fname, 'r') as dset:
            if 'multi-res' in data_fname:
                res_key = params.res
                dset = dset[res_key]
            yres = dset.attrs['yres']
            ystop = dset.attrs['ystop']
            ystart = dset.attrs['ystart']
            xres = dset.attrs['xres']
            xstop = dset.attrs['xstop']
            xstart = dset.attrs['xstart']
            tres = dset.attrs['tres']
            tstart = dset.attrs['tstart']
            tstop = dset.attrs['tstop']
            x = dset['input'][:]  # spatio-temporal input firing pattern
            y = dset['output'][:] # spatio-temporal output firing pattern
            tvec = np.arange(tstart,tstop,tres)
            
            ybin = int(np.ceil((ystop-ystart)/yres)) # number of spatial bins in y
            xbin = int(np.ceil((xstop-xstart)/xres)) # number of spatial bins in x
            y_centers = ystart + (np.arange(ybin) + 0.5)*yres # y positions of all centers of spatial bins
            x_centers = xstart + (np.arange(xbin) + 0.5)*xres
            nrn_count_all = np.ones((ybin,xbin,3))
            
            try:
                tbin = int(np.ceil((tstop_train-tstart_train)/tres)) # number of time bins
                istart = int(tstart_train/tres)
            except TypeError:
                tbin = int(np.ceil((tstop-tstart)/tres)) # number of time bins
                istart = 0       
                
            try: # get the neuron count from the file
                nrn_count_all[:,:,0] = dset.attrs['input_count'][:,:,0]
                nrn_count_all[:,:,1] = dset.attrs['input_count'][:,:,1]
                nrn_count_all[:,:,2] = dset.attrs['nrn_count'][:,:]
            except KeyError:
                pass
                
            try: # check to see if this is a dummy data optimization
                dummy = dset.attrs['dummy']
                dummy_y = dset['dummy_output'][:]
                dummy_weights = dset.attrs['weights']
            except KeyError:
                dummy = False

        # truncate the data to only include tbin number of samples
        x = x[:,:,istart:istart+tbin]
        y = y[:,:,istart:istart+tbin] 
        
        # if using dummy data, use bb_y = 22, bb_x = 5
        if dummy:
            bb_y = 12
            bb_x = 4
            if not dummy_mode: # if dummy_mode == 0 then replace the original output data with the dummy data
                y[bb_y,bb_x,:] = dummy_y
                
        elif bin_mode == "custom":
            bb = params.bb
            bb_y = bb[0]
            bb_x = bb[1]
            # Add autoregressive term to input
            x[:,:,:,2][:,:,1:] = y[:,:,:tbin-1]
            
        else: # bin_mode = center
            # Find the x,y bin that gets you to approximately the center
            bb_y = int(ybin/2)
            bb_x = int(xbin/2)
            
            # Add autoregressive term to input
            x[:,:,:,2][:,:,1:] = y[:,:,:tbin-1]
        
        bb = (bb_y,bb_x)

        num_input = x.shape[-1]+1 # number of input kernels
        
        # Smooth signals
        x_smooth = x.copy()
        y_truth = y.copy()
        for i in range(len(smooth_flags)):
            if smooth_flags[i]:
                if i in [0,1]: # EC and DG cases
                    for ii in range(ybin):
                        for jj in range(xbin):
                            x_smooth[ii,jj,:,i] = gaussian_density(tvec,x_smooth[ii,jj,:,i],w_gauss[i],nrn_count_all[ii,jj,i])
                else: # CA3 case
                    for ii in range(ybin):
                        for jj in range(xbin):
                            # Smooth both the auto-regressive signals AND the output signal
                            x_smooth[ii,jj,:,i] = gaussian_density(tvec,x_smooth[ii,jj,:,i],w_gauss[i],nrn_count_all[ii,jj,i])
                            y_truth[ii,jj,:] = gaussian_density(tvec,y_truth[ii,jj,:],w_gauss[i],nrn_count_all[ii,jj,i])
                
        
        # standardize signals (group)
        y_stand = np.zeros([y.shape[0],y.shape[1],y.shape[2]])
        x_stand = np.zeros([x.shape[0],x.shape[1],x.shape[2],x.shape[3]])
        y_stds = np.zeros([y.shape[0],y.shape[1]])
        y_means = np.zeros([y.shape[0],y.shape[1]]) # indexed by bby, bbx
        x_stds = np.zeros([x.shape[0],x.shape[1],x.shape[3]]) # indexed by [bby, bbx, nn]
        x_means = np.zeros([x.shape[0],x.shape[1],x.shape[3]]) # indexed by [bby, bbx, nn]
        
        for bby in range(ybin):
            for bbx in range(xbin):
                # standardize y
                y_mean = np.mean(y_truth[bby,bbx,:])
                y_std = np.std(y_truth[bby,bbx,:])
                if y_std == 0: # set to 1 if all zeros (edge case)
                    y_std = 1
                y_means[bby,bbx] = y_mean
                y_stds[bby,bbx] = y_std
                y_stand[bby,bbx,:] = (y_truth[bby,bbx,:] - y_mean)/y_std
                
                for nn in range(num_input - 1):
                    x_mean = np.mean(x_smooth[bby,bbx,:,nn])
                    x_std = np.std(x_smooth[bby,bbx,:,nn])
                    if x_std == 0: # set to 1 if all zeros (edge case)
                        x_std = 1
                    x_means[bby,bbx,nn] = x_mean
                    x_stds[bby,bbx,nn] = x_std
                    x_stand[bby,bbx,:,nn] = (x_smooth[bby,bbx,:,nn] - x_mean)/x_std 


        split = params.split # the ratio between training data and validation data.
        if split: # case where there is an actual split between the data
            idx_split = int(split*tbin) # time index that is the border between training and validation
            val_split = tbin-idx_split  # number of samples in the validation data
        else: # case where the training data AND validation data are the same
            idx_split = tbin
            val_split = tbin

        # transform output data via link function
        if stand:
            y_linked, norm_factor = link(y_stand[bb_y, bb_x], linktype, swap_val = swap_val, ratio = logit_ratio)
        else:
            y_linked, norm_factor = link(y[bb_y, bb_x], linktype, swap_val = swap_val, ratio = logit_ratio)

        # If the CA3 data (output, feedback, and coupling) were smoothed, 
        # then we should validate against the smoothed signal
        if smooth_flags[2]:
            self.y_truth = y_truth # y_truth should represent the final signal that we are trying to recreate whereas y represents the raw spike density signal
        else:
            self.y_truth = y
        
        self.fit_func = fit_func
        self.data_fname = data_fname
        self.yres = yres
        self.ystop = ystop
        self.ystart = ystart
        self.xres = xres
        self.xstop = xstop
        self.xstart = xstart
        self.y_centers = y_centers
        self.x_centers = x_centers
        self.tres = tres
        self.tstart = tstart
        self.tstop = tstop
        self.x = x
        self.y = y
        self.x_stand = x_stand
        self.x_means = x_means
        self.x_stds = x_stds
        self.y_stand = y_stand
        self.y_means = y_means
        self.y_stds = y_stds
        self.xbin = xbin
        self.ybin = ybin
        self.tbin = tbin
        self.split = split
        self.idx_split = idx_split
        self.val_split = val_split
        self.bb = bb
        self.linktype = linktype
        self.swap_val = swap_val
        self.xstart = xstart
        self.norm_factor = norm_factor
        self.y_linked = y_linked
        self.orth = orth
        self.gauss = gauss
        self.M = M
        self.num_input = num_input
        self.btype_s = btype_s
        self.btype_t = btype_t
        self.s_contained = s_contained
        self.num_alphas = num_alphas
        self.dummy = dummy
        self.dummy_mode = dummy_mode
        self.thresh = thresh
        self.round_flag = round_flag
        self.orders = params.orders
        self.metaparam_labels = params.metaparam_labels
        self.upper_bounds = params.upper_bounds
        self.lower_bounds = params.lower_bounds
        self.lambda_ridge = lambda_ridge
        self.coef_estimator = coef_estimator
        self.float_size = float_size
        self.q = params.q
        self.stand = stand
        self.kernel_labels = kernel_labels
        self.t_trainstop = (idx_split-M)*tres
        self.t_train = np.arange(0,self.t_trainstop,tres) # time vector for training
        self.t_val = np.arange(0,(val_split-M)*tres,tres)
        self.y_val = self.y_truth[bb_y,bb_x,idx_split+M:]
        self.num_lmparams = params.num_lmparams
        self.kernels_used = getattr(params,'kernels_used',[1,1,1,1])
        self.wavelet_level = getattr(params,'wavelet_level',2)
        self.noise_frac = getattr(params,'noise_frac',0)
        self.std_noise = self.noise_frac*np.std(y_linked)
        self.nrn_count_all = nrn_count_all
        self.w_gauss = w_gauss
        self.btype_fb_t = getattr(params,'btype_fb_t',None)
        self.num_AR_lags = getattr(params,'num_AR_lags',0)

        if btype_t == "Shannon":
            self.pmax = params.pmax
            self.nump = params.nump
            self.numq = params.numq
        
        if dummy and dummy_mode:
            self.dummy_y = dummy_y
            self.dummy_weights = dummy_weights
            
    def create_basis_funcs(self,metaparams, cross = 1):
        basis_t = {}
        basis_s_y = {}
        basis_s_x = {}
        idx_s_y = {}
        idx_s_x = {}
        idx_b_y = {}
        idx_b_x = {}
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        
        # Loop through each kernel
        for nn in range(self.num_input):

            # Case for a spatio-temporal kernel
            if self.s_contained[nn] and self.kernels_used[nn]:
                
                assert len(metaparams[nn]) == self.num_alphas[nn] + 2, "Expected %i values, but received %i for the %s Kernel" %(self.num_alphas[nn] + 2, len(metaparams[nn]), self.kernel_labels[nn])
                
                order_t_ks = self.orders[nn]['order_t_ks'] # this is a list
                order_t_bs = self.orders[nn]['order_t_bs'] # this is a list
                order_s_k_y = self.orders[nn]['order_s_k_y']
                order_s_k_x = self.orders[nn]['order_s_k_x']
                order_s_b_y = self.orders[nn]['order_s_b_y']
                order_s_b_x = self.orders[nn]['order_s_b_x']
                r_y = metaparams[nn][0]
                r_x = metaparams[nn][1]
                alphas = metaparams[nn][2:]
                
                # Loop through all alpha values to create the temporal basis function
                for i,alpha in enumerate(alphas):
                    order_t_k = order_t_ks[i]
                    order_t_b = order_t_bs[i]
                    
                    if self.btype_t == "Coiflet":
                        params_basis_t = [order_t_b,alpha,self.M,self.wavelet_level]
                    elif self.btype_t == "Shannon":
                        # For Shannon, "alpha" actually modulates the qmax parameter which is the center frequency. The larger, the faster the dynamics. (inversely related to alpha)
                        params_basis_t = [self.pmax,alpha,self.M,self.nump,self.numq,self.wavelet_level]
                    else:
                        params_basis_t = [order_t_b,alpha,self.M,self.orth]
                        
                    # First one creates the real basis_t dictionary, which will be appended to for any subsequent alpha values
                    if i == 0:
                        
                        basis_t[nn] = bases.createBasisSet(self.btype_t,params_basis_t,order_t_k,cross = cross)
                    else:
                        # Compute basis set with subsequent alphas
                        temp_basis = bases.createBasisSet(self.btype_t,params_basis_t,order_t_k,cross = cross)
                        
                        
                        # Concatenate temp_basis with the rest!
                        for bo in temp_basis.keys():
                            if bo == 1: # if first order, leave out the first row
                                basis_t[nn][bo] = np.vstack((basis_t[nn][bo],temp_basis[bo][1:,:]))
                            else:
                                
                                try: # this try statement assumes that the key already exists
                                    basis_t[nn][bo] = np.vstack((basis_t[nn][bo],temp_basis[bo]))
                                    
                                except KeyError: # but if the key doesn't exist, make it!
                                    basis_t[nn][bo] = temp_basis[bo]
                                    
                
                # Process y indices
                snum_kern_y = int(np.round(2*r_y/self.yres))+1
                s_kern_y = np.linspace(-r_y,r_y,snum_kern_y)
                s_norm_y = s_kern_y/r_y
                basis_s_y[nn] = bases.createBasisSet(self.btype_s,[order_s_b_y,s_norm_y,self.gauss,self.orth],order_s_k_y,cross = cross)

                idx_s_y[nn] = np.round(s_kern_y/self.yres).astype(int)+bb_y
                idx_b_y[nn] = np.arange(snum_kern_y)

                # Eliminate negative out of bounds indices
                idx_c = idx_s_y[nn]>=0
                idx_s_y[nn] = idx_s_y[nn][idx_c]
                idx_b_y[nn] = idx_b_y[nn][idx_c]

                # Eliminate positive out of bounds indices
                idx_c = idx_s_y[nn]<self.ybin
                idx_s_y[nn] = idx_s_y[nn][idx_c]
                idx_b_y[nn] = idx_b_y[nn][idx_c]

                # Process x indices
                snum_kern_x = int(np.round(2*r_x/self.xres))+1
                s_kern_x = np.linspace(-r_x,r_x,snum_kern_x)
                s_norm_x = s_kern_x/r_x
                basis_s_x[nn] = bases.createBasisSet(self.btype_s,[order_s_b_x,s_norm_x,self.gauss,self.orth],order_s_k_x,cross = cross)

                idx_s_x[nn] = np.round(s_kern_x/self.xres).astype(int)+bb_x
                idx_b_x[nn] = np.arange(snum_kern_x)

                # Eliminate negative out of bounds indices
                idx_c = idx_s_x[nn]>=0
                idx_s_x[nn] = idx_s_x[nn][idx_c]
                idx_b_x[nn] = idx_b_x[nn][idx_c]

                # Eliminate positive out of bounds indices
                idx_c = idx_s_x[nn]<self.xbin
                idx_s_x[nn] = idx_s_x[nn][idx_c]
                idx_b_x[nn] = idx_b_x[nn][idx_c]

                # Remove autoregressive component in both x and y
                if nn == 2:
                    # y
                    idx_c_y = idx_s_y[nn] != bb_y
                    idx_s_y[nn] = idx_s_y[nn][idx_c_y]
                    idx_b_y[nn] = idx_b_y[nn][idx_c_y]

                    # x
                    idx_c_x = idx_s_x[nn] != bb_x
                    idx_s_x[nn] = idx_s_x[nn][idx_c_x]
                    idx_b_x[nn] = idx_b_x[nn][idx_c_x]


            elif self.kernels_used[nn]: # Case for only a temporal kernel
              
                assert len(metaparams[nn]) == self.num_alphas[nn], "Expected %i values, but received %i for the %s Kernel" %(self.num_alphas[nn], len(metaparams[nn]), self.kernel_labels[nn])
            
                order_t_ks = self.orders[nn]['order_t_ks'] # this is a list
                order_t_bs = self.orders[nn]['order_t_bs'] # this is a list
                alphas = metaparams[nn] # also holds num_delays
                
                # Check if the feedback kernel is supposed to be a free weighted Autoregressive kernel
                if (nn == 3) and (self.btype_fb_t == 'AR'): 
                    params_basis_t = [self.num_AR_lags,int(alphas[0]),self.M]
                    basis_t[nn] = bases.createBasisSet(self.btype_fb_t,params_basis_t, 0, cross = 0)
                    
                else: # else just do the regular code
                    
                
                    # Loop through all alpha values to create the temporal basis function
                    for i,alpha in enumerate(alphas):
                        order_t_k = order_t_ks[i]
                        order_t_b = order_t_bs[i]
                        
                        if self.btype_t == "Coiflet":
                            params_basis_t = [order_t_b,alpha,self.M,self.wavelet_level]
                        elif self.btype_t == "Shannon":
                            params_basis_t = [self.pmax,alpha,self.M,self.nump,self.numq,self.wavelet_level]
                        else:
                            params_basis_t = [order_t_b,alpha,self.M,self.orth]
    
                        
                        
                        # First one creates the real basis_t dictionary, which will be appended to for any subsequent alpha values
                        if i == 0:
                            
                            basis_t[nn] = bases.createBasisSet(self.btype_t,params_basis_t,order_t_k,cross = cross)
                            
                        else:
                            # Compute basis set with subsequent alphas

                            temp_basis = bases.createBasisSet(self.btype_t,params_basis_t,order_t_k,cross = cross)
                            
                            # Concatenate temp_basis with the rest!
                            for bo in temp_basis.keys():
                                if bo == 1: # if first order, leave out the first row
                                    basis_t[nn][bo] = np.vstack((basis_t[nn][bo],temp_basis[bo][1:,:]))
                                else:
                                    
                                    try: # this try statement assumes that the key already exists
                                        basis_t[nn][bo] = np.vstack((basis_t[nn][bo],temp_basis[bo]))
                                        
                                    except KeyError: # but if the key doesn't exist, make it!
                                        basis_t[nn][bo] = temp_basis[bo]
                                        
            else: # the case for kernels_used[nn] == 0
                pass

        # Convert to desired float size
        for basis in [basis_t, basis_s_y, basis_s_x]:
            for key in basis.keys():
                for key2 in basis[key].keys():
                    basis[key][key2] = basis[key][key2].astype(self.float_size)
        
        # store variables to the class
        self.basis_t = basis_t
        self.basis_s_y = basis_s_y
        self.basis_s_x = basis_s_x
        self.idx_s_y = idx_s_y
        self.idx_s_x = idx_s_x
        self.idx_b_x = idx_b_x
        self.idx_b_y = idx_b_y
         
    def estimate_weights(self):
        
        # y_temp = self.y_stand if self.stand else self.y
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        idx_split = self.idx_split
        float_size = self.float_size
        lambda_ridge = self.lambda_ridge
        
        if self.noise_frac: # noise_frac parameter is non-zero, add noise to the output signal
            noise = get_GWN(self.y_linked[:idx_split].astype(float_size), self.std_noise)
            y_linked_temp = self.y_linked[:idx_split].astype(float_size) - noise # subtract as to mimic that it was added with the other kernels, and the output data is the true output (not noise)
        else:
            y_linked_temp = self.y_linked[:idx_split].astype(float_size)
        
        if self.coef_estimator == 'ridge':
            self.weights = ridge_estimate(self.X_train, y_linked_temp, lambda_ridge)
        else:
            self.weights = linalg_estimate(self.X_train, y_linked_temp)

    def load_weights(self, dir_data):
        
        with open(dir_data + 'weights.pickle', "rb") as f:
            self.weights = pickle.load(f)
        

    def create_design_tensor(self):
        
        
        # decide whether to use standardized signal or not based on the flag
        x = self.x_stand if self.stand else self.x
        
        float_size = self.float_size
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        num_input = self.num_input
        idx_split = self.idx_split
        basis_t = self.basis_t
        basis_s_y = self.basis_s_y
        basis_s_x = self.basis_s_x
        idx_s_y = self.idx_s_y
        idx_s_x = self.idx_s_x
        idx_b_x = self.idx_b_x
        idx_b_y = self.idx_b_y
        
        design_size = 0
        design_sizes = np.zeros(num_input)
        # figure out the size of the design matrix (ie number of columns)
        for nn in range(num_input):
            
            if self.kernels_used[nn]:
            
                size_t = 0
                for ii in range(len(basis_t[nn])):
                    size_t += len(basis_t[nn][ii+1])
    
                if self.s_contained[nn]: # spatial component?
                    size_s_y = 0
                    for ii in range(len(basis_s_y[nn])):
                        size_s_y += len(basis_s_y[nn][ii+1])
    
                    size_s_x = 0
                    for ii in range(len(basis_s_x[nn])):
                        size_s_x += len(basis_s_x[nn][ii+1])
    
                    design_size += size_t*size_s_y*size_s_x+1
                    design_sizes[nn] = size_t*size_s_y*size_s_x+1
    
                else:
                    design_size += size_t+1
                    design_sizes[nn] += size_t+1
                    
            else:
                
                design_sizes[nn] = 0

        X_train = np.zeros((idx_split, design_size),dtype = float_size)

        # Fill in all of the data for the design matrix (X_train)
        ind_t = 0

        for nn in range(num_input):
            
            if self.kernels_used[nn]:
                X_train[:,ind_t] = 1
                ind_t += 1
                
            if self.s_contained[nn] and self.kernels_used[nn]: # case for containing spatial component in kernel
                for t_k in range(1,len(basis_t[nn])+1):
                    for t_b in range(len(basis_t[nn][t_k])):
                                tmp_t = np.zeros((len(idx_s_y[nn]), len(idx_s_x[nn]), idx_split))
                                for sy in range(len(idx_s_y[nn])):
                                    for sx in range(len(idx_s_x[nn])):
                                        tmp_t[sy][sx] += signal.fftconvolve(x[idx_s_y[nn][sy], idx_s_x[nn][sx], :idx_split, nn], basis_t[nn][t_k][t_b], mode='full')[:idx_split]
                                        
                                # Convolve with spatial basis functions
                                for ky in range(1,len(basis_s_y[nn])+1):
                                    for by in range(len(basis_s_y[nn][ky])):
                                        for kx in range(1,len(basis_s_x[nn])+1):
                                            for bx in range(len(basis_s_x[nn][kx])):
                                                tmp_st = tmp_t.copy()
                                                tmp_outer = np.outer(basis_s_y[nn][ky][by][idx_b_y[nn]], basis_s_x[nn][kx][bx][idx_b_x[nn]])
                                                for tt in range(idx_split):
                                                    tmp_st[:,:,tt] *= tmp_outer
        
                                                for sy in range(len(idx_s_y[nn])):
                                                    for sx in range(len(idx_s_x[nn])):
                                                        X_train[:,ind_t] += tmp_st[sy][sx]
        
                                                ind_t += 1
        
                del tmp_t,tmp_st
                gc.collect()

            elif nn != 3 and self.kernels_used[nn]: # case for a temporal-only kernel
                for t_k in range(1,len(basis_t[nn])+1):
                    for t_b in range(len(basis_t[nn][t_k])):
                        X_train[:,ind_t] = signal.fftconvolve(x[bb_y, bb_x, :idx_split, nn], basis_t[nn][t_k][t_b], mode='full')[:idx_split]
                        ind_t += 1
            elif self.kernels_used[nn]: # case for the feedback kernel
                for t_k in range(1,len(basis_t[nn])+1):
                    for t_b in range(len(basis_t[nn][t_k])):
                        X_train[:,ind_t] = signal.fftconvolve(x[bb_y, bb_x, :idx_split, 2], basis_t[nn][t_k][t_b], mode='full')[:idx_split]
                        ind_t += 1
                        
            else:
                pass

        self.design_sizes = design_sizes
        self.design_size = design_size
        self.X_train = X_train
      

    def get_design_size(self):
        
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        num_input = self.num_input
        idx_split = self.idx_split
        basis_t = self.basis_t
        basis_s_y = self.basis_s_y
        basis_s_x = self.basis_s_x
        idx_s_y = self.idx_s_y
        idx_s_x = self.idx_s_x
        idx_b_x = self.idx_b_x
        idx_b_y = self.idx_b_y
        
        design_size = 0
        design_sizes = np.zeros(num_input)
        
        for nn in range(num_input):
            
            if self.kernels_used[nn]:
            
                size_t = 0
                for ii in range(len(basis_t[nn])):
                    size_t += len(basis_t[nn][ii+1])
    
                if self.s_contained[nn]: # spatial component?
                    size_s_y = 0
                    for ii in range(len(basis_s_y[nn])):
                        size_s_y += len(basis_s_y[nn][ii+1])
    
                    size_s_x = 0
                    for ii in range(len(basis_s_x[nn])):
                        size_s_x += len(basis_s_x[nn][ii+1])
    
                    design_size += size_t*size_s_y*size_s_x+1
                    design_sizes[nn] = size_t*size_s_y*size_s_x+1
    
                else:
                    design_size += size_t+1
                    design_sizes[nn] += size_t+1
                    
            else:
                
                design_sizes[nn] = 0
                
        self.design_sizes = design_sizes
        self.design_size = design_size
  
    def validate(self,show_kernel = False):
        
        x = self.x
        # y = self.y
        y_truth = self.y_truth
        x_stand = self.x_stand
        y_stand = self.y_stand
        
        x_temp = x_stand if self.stand else x
        
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        split = self.split
        num_input = self.num_input
        idx_split = self.idx_split
        val_split = self.val_split
        linktype = self.linktype
        norm_factor = self.norm_factor
        swap_val = self.swap_val
        dummy = self.dummy
        dummy_mode = self.dummy_mode
        round_flag = self.round_flag
        thresh = self.thresh
        M = self.M
        fit_func = self.fit_func
        weights = self.weights
        basis_t = self.basis_t
        basis_s_x = self.basis_s_x
        basis_s_y = self.basis_s_y
        q = self.q
        idx_s_y = self.idx_s_y
        idx_s_x = self.idx_s_x
        idx_b_y = self.idx_b_y
        idx_b_x = self.idx_b_x

        if show_kernel:
            kernel_ests = {}
        
        if dummy and dummy_mode:
            dummy_y = self.dummy_y
        
        estimate = np.zeros((val_split))
        ind_t = 0
        for nn in range(num_input):
            
            if self.kernels_used[nn]:
            
                estimate += weights[ind_t]
                if show_kernel:
                    kernel_ests[nn] = np.zeros(val_split)
                    if nn == 3:
                        kernel_ests[nn] = np.zeros(val_split+M) # RIGHT WAY
                        kernel_ests[nn] += weights[ind_t]
                ind_t += 1
        
                if self.s_contained[nn]: # Case for kernels with a spatial component
                    for t_k in range(1,len(basis_t[nn])+1):
                        for t_b in range(len(basis_t[nn][t_k])):
                            tmp_t = np.zeros((len(idx_s_y[nn]), len(idx_s_x[nn]), val_split))
                            for sy in range(len(idx_s_y[nn])):
                                for sx in range(len(idx_s_x[nn])):
                                    if split:
                                        tmp_t[sy][sx] += signal.fftconvolve(x_temp[idx_s_y[nn][sy], idx_s_x[nn][sx], idx_split:, nn], basis_t[nn][t_k][t_b], mode='full')[:val_split]
                                    else:
                                        tmp_t[sy][sx] += signal.fftconvolve(x_temp[idx_s_y[nn][sy], idx_s_x[nn][sx], :, nn], basis_t[nn][t_k][t_b], mode='full')[:val_split]
        
                            for ky in range(1,len(basis_s_y[nn])+1):
                                for by in range(len(basis_s_y[nn][ky])):
                                    for kx in range(1,len(basis_s_x[nn])+1):
                                        for bx in range(len(basis_s_x[nn][kx])):
                                            tmp_st = weights[ind_t]*tmp_t.copy()
                                            tmp_outer = np.outer(basis_s_y[nn][ky][by][idx_b_y[nn]], basis_s_x[nn][kx][bx][idx_b_x[nn]])
                                            for tt in range(val_split):
                                                tmp_st[:,:,tt] *= tmp_outer
        
                                            for sy in range(len(idx_s_y[nn])):
                                                for sx in range(len(idx_s_x[nn])):
                                                    estimate += tmp_st[sy][sx]
                                                    if show_kernel:
                                                        kernel_ests[nn] += tmp_st[sy][sx] 
        
                                            ind_t += 1
        
                elif nn != 3: # Case for kernels with only a temporal component AND also NOT the feedback kernel
                    
                    for t_k in range(1,len(basis_t[nn])+1):
                        for t_b in range(len(basis_t[nn][t_k])):
       
                            estimate += weights[ind_t]*signal.fftconvolve(x_temp[bb_y, bb_x, idx_split:, nn],basis_t[nn][t_k][t_b],mode='full')[:val_split]
                            if show_kernel:
                                kernel_ests[nn] += weights[ind_t]*signal.fftconvolve(x_temp[bb_y, bb_x, idx_split:, nn],basis_t[nn][t_k][t_b],mode='full')[:val_split]
                            ind_t += 1
              
                else: # Case for feedback kernel
                    # For auto-regressive, pad the output with zeros, and then simulate every timestep to use
                    # the NMM's prediction
                    len_pre_pad = len(estimate) # length of estimate BEFORE padding with zeros
                    estimate = np.append(estimate,np.zeros(M))
                    
                    ## Instead of assuming a zero initial condition for the feedback kernel, use the first REAL autoregressive value!
                    estimate[0] += x_temp[bb_y, bb_x, idx_split,2]
                    
                    if self.noise_frac:
                        estimate += get_GWN(estimate,self.std_noise)
                    
                    for t_k in range(1,len(basis_t[nn])+1):
                        for t_b in range(len(basis_t[nn][t_k])):
    
                            for i in range(len_pre_pad - 1):
                                
                                y_prev = np.array([estimate[i]])
                                temp_impulse = weights[ind_t]*signal.fftconvolve(y_prev, basis_t[nn][t_k][t_b], mode = 'full')
                                estimate[i+1:i+1+M] += temp_impulse
                            
                                if show_kernel:
                                    kernel_ests[nn][i:i+M] += temp_impulse
                            ind_t += 1
            
            else: # case for an unused kernel
                
                if show_kernel: # if this kernel is unused, simply zero out its contribution
                    kernel_ests[nn] = np.zeros(val_split)
                    
                if nn == 3: # if the kernel is NOT used AND it's the feedback kernel, pad with zeros to make the sizing happy
                    estimate = np.append(estimate,np.zeros(M))       

        self.estimate_linked = estimate

        # "Unlink" the estimate and put it back into "standard" space
        estimate_stand = unlink([estimate], linktype, [norm_factor])[0]

        # multiply by the standard deviation and add the mean back in to the estimate
        # (unstandardize the signal back into its original space)
        
        if self.stand:
            estimate_unstand = estimate_stand * self.y_stds[bb_y,bb_x] + self.y_means[bb_y,bb_x]
        else:
            estimate_unstand = estimate_stand
        
        if thresh:
            estimate_unstand[estimate_unstand < 0] = 0 # threshold negative values to be 0
            
        if round_flag:
            estimate_unstand = np.round(estimate_unstand) # round to the nearest integer
        
        # Truncate the zero padding used for the auto regressive kernel
        estimate_unstand = estimate_unstand[M:-M] # RIGHT WAY
        # estimate_unstand = estimate_unstand[M:] # WRONG WAY
        
        # The first M timesteps are truncated because they don't have the full history of the kernel's convolution
        # The last M timesteps are removed because they are in excess of the original length due to the convolution operation.
        estimate_stand = estimate_stand[M:-M]

        # Calculate correlation coefficient
        slope, intercept, r_value, p_value, std_err = stats.linregress(y_truth[bb_y, bb_x, idx_split+M:], estimate_unstand)

        # Calculate quantile loss
        if fit_func == "quantile":
            q = self.q
            fitness = quantile_loss(estimate_unstand,y_truth[bb_y, bb_x, idx_split+M:],q)
        elif fit_func == "se":
            fitness = SE(estimate_unstand,y_truth[bb_y, bb_x, idx_split+M:])
        elif fit_func == "mse":
            fitness = MSE(estimate_unstand,y_truth[bb_y, bb_x, idx_split+M:])
        elif fit_func == "r":
            fitness = r_value
        else:
            fitness = NRMSE(estimate_unstand,y_truth[bb_y, bb_x, idx_split+M:])
            if np.isnan(fitness):
                fitness = 999

        self.estimate_unstand = estimate_unstand
        self.estimate_stand = estimate_stand
        self.fitness = fitness
        self.r_value = r_value

        if show_kernel:
            for i in kernel_ests:
                kernel_ests[i] = kernel_ests[i][M:val_split]
            self.kernel_ests = kernel_ests
            return estimate_unstand, estimate_stand, fitness, r_value, kernel_ests
        else:
            return estimate_unstand, estimate_stand, fitness, r_value, None
    
    def train_estimate(self):
        
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        fit_func = self.fit_func
        # y = self.y
        y_truth = self.y_truth
        idx_split = self.idx_split
        
        estimate_train = np.matmul(self.X_train,self.weights)
        
        estimate_train_stand = unlink([estimate_train], self.linktype, [self.norm_factor])[0]

        
        if self.stand:
            estimate_train_unstand = estimate_train_stand * self.y_stds[bb_y,bb_x] + self.y_means[bb_y,bb_x]
        else:
            estimate_train_unstand = estimate_train_stand
    
        if self.thresh:
            estimate_train_unstand[estimate_train_unstand < 0] = 0 # threshold negative values to be 0
            
        if self.round_flag:
            estimate_train_unstand = np.round(estimate_train_unstand) # round to the nearest integer
    
        # Calculate correlation coefficient
        slope, intercept, r_value, p_value, std_err = stats.linregress(y_truth[bb_y, bb_x, :idx_split], estimate_train_unstand)
    
        # Calculate quantile loss
        if fit_func == "quantile":
            q = self.q
            fitness = quantile_loss(estimate_train_unstand,y_truth[bb_y, bb_x, :idx_split],q)
        elif fit_func == "se":
            fitness = SE(estimate_train_unstand,y_truth[bb_y, bb_x, :idx_split])
        elif fit_func == "mse":
            fitness = MSE(estimate_train_unstand,y_truth[bb_y, bb_x, :idx_split])
        elif fit_func == "r":
            fitness = r_value
        else:
            fitness = NRMSE(estimate_train_unstand,y_truth[bb_y, bb_x, :idx_split])
            if np.isnan(fitness):
                fitness = 999
                
        self.estimate_train_unstand = estimate_train_unstand
        self.estimate_train_stand = estimate_train_stand
        self.fitness_train = fitness
        self.r_value_train = r_value
                
        return estimate_train_unstand, fitness
    
    def reestimate_fb_weights(self):
        # Function must be excuted after train_estimates() has been executed
        # This function is designed to estimate the weights of the feedback kernel in a fashion similar to what the model sees at validation time
        # This is because in the past, training and validation loss curves had a large margin between them
        # The hope of this function is to close that gap between validation and training loss
        
        idx_split = self.idx_split
        float_size = self.float_size
        design_sizes = self.design_sizes
        fb_signal = self.estimate_train_stand.copy() if self.stand else self.estimate_train_unstand.copy()
        basis_t = self.basis_t
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        fit_func = self.fit_func
        lambda_ridge = self.lambda_ridge
        y_linked = self.y_linked
        X_train = self.X_train
        # y = self.y
        y_truth = self.y_truth
        nn = int(3) # This is the index of the feedback kernels
        ff_size = int(self.design_size - design_sizes[nn])
        
        if self.kernels_used[3]: # check to see if the feedback kernel is even used
        
            # lag the training estimate (which is now the feedback signal)
            fb_signal[1:] = fb_signal[:-1]
            
            # Create mini design tensor for only the feedback kernel using the training estimate (standardized)
            X_fb = np.zeros((int(idx_split),int(design_sizes[nn])),dtype = float_size)
            ind_t = 0
            X_fb[:,ind_t] = 1
            ind_t += 1
            for t_k in range(1,len(basis_t[nn])+1):
                for t_b in range(len(basis_t[nn][t_k])):
                    X_fb[:,ind_t] = signal.fftconvolve(fb_signal, basis_t[nn][t_k][t_b], mode='full')[:idx_split]
                    ind_t += 1
            
            # Set up linear algebra equation by subtracting the feedforward estimates from the true output
            # X_fb * w_fb = y - X_ff * w_ff
            if self.noise_frac:
                noise = get_GWN(y_linked[:idx_split].astype(float_size), self.std_noise)
                RHS = y_linked[:idx_split].astype(float_size) - np.matmul(X_train[:,:ff_size],self.weights[:ff_size]) - noise
            else:
                RHS = y_linked[:idx_split].astype(float_size) - np.matmul(X_train[:,:ff_size],self.weights[:ff_size])
            
            # Compute new feedback weights
            if self.coef_estimator == 'ridge':
                self.weights_fb = ridge_estimate(X_fb, RHS.astype(float_size), lambda_ridge)
            else:
                self.weights_fb = linalg_estimate(X_fb, RHS.astype(float_size))
            
            # Make a second training estimate and compute the loss
            estimate_train2 = np.matmul(X_train[:,:ff_size],self.weights[:ff_size]) + np.matmul(X_fb,self.weights_fb)
            
            estimate_train_stand2 = unlink([estimate_train2], self.linktype, [self.norm_factor])[0]
    
            
            if self.stand:
                estimate_train_unstand2 = estimate_train_stand2 * self.y_stds[bb_y,bb_x] + self.y_means[bb_y,bb_x]
            else:
                estimate_train_unstand2 = estimate_train_stand2
        
            if self.thresh:
                estimate_train_unstand2[estimate_train_unstand2 < 0] = 0 # threshold negative values to be 0
                
            if self.round_flag:
                estimate_train_unstand2 = np.round(estimate_train_unstand2) # round to the nearest integer
        
            # Calculate correlation coefficient
            slope, intercept, r_value, p_value, std_err = stats.linregress(y_truth[bb_y, bb_x, :idx_split], estimate_train_unstand2)
        
            # Calculate quantile loss
            if fit_func == "quantile":
                q = self.q
                fitness = quantile_loss(estimate_train_unstand2,y_truth[bb_y, bb_x, :idx_split],q)
            elif fit_func == "se":
                fitness = SE(estimate_train_unstand2,y_truth[bb_y, bb_x, :idx_split])
            elif fit_func == "mse":
                fitness = MSE(estimate_train_unstand2,y_truth[bb_y, bb_x, :idx_split])
            elif fit_func == "r":
                fitness = r_value
            else:
                fitness = NRMSE(estimate_train_unstand2,y_truth[bb_y, bb_x, :idx_split])
                if np.isnan(fitness):
                    fitness = 999
                    
            self.estimate_train_unstand2 = estimate_train_unstand2
            self.estimate_train_stand2 = estimate_train_stand2
            self.fitness_train2 = fitness
            self.r_value_train2 = r_value
            self.X_fb = X_fb
                    
            return estimate_train_unstand2, fitness
        
        else: # feedback kernel is not even active. just return the original estimate train and fitness
            
            self.weights_fb = [] # the fb weights should be an empty list because the kernel does not exist
            self.r_value_train2 = self.r_value_train
            
            return self.estimate_train_unstand, self.fitness_train
        
    def update_fb_weights(self):
        # Updates the feedback kernel weights 
        
        assert hasattr(self,'weights_fb'), "weights_fb does not exist. Please run the CNMM.reestimate_fb_weights() method."
        
        if self.kernels_used[3]: # check if the feedback kernel is even used
            self.weights[-len(self.weights_fb):] = self.weights_fb
            
    
    
    def analyze_PSO(self, path_fit_data: str):
        """
        This function analyzes the PSO evolutionary data and finds the best candidate and its metaparameters
        
        params
            path_fit_data - string containing the file path to the h5 file holding the evolution
            
        return
            evol_data = dictionary holding the evolutionary data
            
            params_best = the optimal metaparameters that were found
        """
        
        fit_func = self.fit_func
        
        fit_data = h5py.File(path_fit_data,'r')
        
        if fit_func == "r":
            e_best = -1   # for r value fitness, you want low initial value
        else:
            e_best = 1e30 # for NRMSE< you want high initial value
        params_best = None
        indiv_best = None
        num_indivs = len(fit_data)
        num_lmparams = self.num_lmparams
        num_generations = fit_data.attrs['num_generations']
        
        evol_data = np.zeros((num_indivs,num_generations,num_lmparams+1)) # this array holds all individuals' evolutions
        evol_train_data = np.zeros((num_indivs,num_generations))
        evol_train_data2 = np.zeros((num_indivs,num_generations))
        evol_r_value = np.zeros((num_indivs,num_generations,3))
        timings = {'t_bf':np.zeros((num_indivs,num_generations)), # this dictionary holds the timings of each rank at every stage of PSO
                   't_dt':np.zeros((num_indivs,num_generations)),
                   't_w':np.zeros((num_indivs,num_generations)),
                   't_val':np.zeros((num_indivs,num_generations)),
                   't_gather':np.zeros((num_indivs,num_generations))}
        
        for indiv in fit_data:
            # get final single fitness and params of 
            i = int(indiv)
            fitness = fit_data[indiv]['fitness'][-1][()]
            params = np.array(fit_data[indiv]['params'][-1])
            
            # store ALL fitness data of this individual into evolutionary data array
            evol_data[i,:,:-1] = np.array(fit_data[indiv]['params'])
            evol_data[i,:,-1] = np.array(fit_data[indiv]['fitness'])
            evol_train_data[i,:] = np.array(fit_data[indiv]['train_fitness'])
            try:
                evol_train_data2[i,:] = np.array(fit_data[indiv]['train_fitness2'])
            except KeyError:
                pass
            
            # Store all r-value data
            try:
                evol_r_value[i,:] = fit_data[indiv]['r_value'][:] # stored as a tuple: (training, training2, validation)  
            except KeyError:
                pass
            
            
            # store all timing data
            try:
                for key_timing in timings.keys():
                    timings[key_timing][i,:] = np.array(fit_data[indiv][key_timing])
            except KeyError:
                pass
            
            # find the best individual
            if fit_func == "r":
                if fitness > e_best:
                    e_best = fitness
                    params_best = params
                    indiv_best = indiv
            else:
                if fitness < e_best:
                    e_best = fitness
                    params_best = params
                    indiv_best = indiv
                
        best_ind = np.argmin(evol_data[:,-1,-1])  # find the best individual at the end
        worst_ind = np.argmax(evol_data[:,-1,-1]) # find the worst individual at the end

        params_best_list = list(params_best)

        # create the metaparams dictionary
        params_best_dict = {}
        for nn in range(self.num_input):
            
            if self.kernels_used[nn]:
            
                params_best_dict[nn] = []
                
                # Add in spatial metaparameters (if they exist) to the metaparams dictionary
                if self.s_contained[nn]: params_best_dict[nn].extend([params_best_list.pop(0) for _ in range(2)])
                
                # Add in the temporal metaparameters, depending on how many alphas exist
                params_best_dict[nn].extend( [params_best_list.pop(0) for _ in range(self.num_alphas[nn])] )

        # print best results
        print('Best fitness was from individual %s with %s = %0.4f' %(indiv_best,fit_func,e_best))
        print('Population = %i' %(num_indivs))
        print('Generations = %i' %(num_generations))
        print("--- Best metaparameters ---")
        for i in range(num_lmparams):
            print("   %s = %f | [%f,%f]" %(self.metaparam_labels['all'][i],params_best[i],self.lower_bounds[i],self.upper_bounds[i]))
        
        self.evol_data = evol_data
        self.evol_train_data = evol_train_data
        self.evol_train_data2 = evol_train_data2
        self.evol_r_value = evol_r_value
        self.timings = timings
        self.params_best_list = params_best_list
        self.best_ind = best_ind
        self.worst_ind = worst_ind
        self.num_indivs = num_indivs
        self.num_generations = num_generations
        
        return evol_data, params_best, params_best_dict
    
    def get_metaparams(self,indiv,gen):
        # This function returns the metaparams from the provided individual and generation
        
        metaparams_list = list(self.evol_data[indiv,gen,:-1])
        metaparams_dict = {}
        for nn in range(self.num_input):
            
            if self.kernels_used[nn]:
            
                metaparams_dict[nn] = []
                
                # Add in spatial metaparameters (if they exist) to the metaparams dictionary
                if self.s_contained[nn]: metaparams_dict[nn].extend([metaparams_list.pop(0) for _ in range(2)])
                
                # Add in the temporal metaparameters, depending on how many alphas exist
                metaparams_dict[nn].extend( [metaparams_list.pop(0) for _ in range(self.num_alphas[nn])] )
            
        metaparams_list = list(self.evol_data[indiv,gen,:-1]) # redo since everything got popped
        return metaparams_list, metaparams_dict
    
    
    def plot_inputs(self):
        """
        This function plots the input spike density signals from EC, DG, and Feedback.
        """
        
        tres = self.tres
        idx_split = self.idx_split
        tbin = self.tbin
        num_input = self.num_input
        x = self.x
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        

        x_labels = ['EC','DG','Feedback']
        training_split_line = idx_split*tres
        t_x = np.arange(0,tbin*tres,tres)
        
        figs, axs = plt.subplots(num_input - 1, 1, sharex = True)
        
        for i in range(num_input - 1):
            axs[i].plot(num_input - 1,1,i+1)
            axs[i].plot(t_x,x[bb_y,bb_x,:,i],'k-',label = x_labels[i])
            axs[i].axvline(training_split_line,color = 'r',ls = '--', alpha = 0.6)
            axs[i].legend()
        plt.suptitle('Input signals')
        
        
    def plot_estimate(self, show_loss = False, **kwargs):
        """
        This function plots the CNMM's Estimate against the True Output.
        
        params
            show_loss - a boolean flag indicating whether to show the squared error loss as a function of time
            superimposed with the 2 signals
        """
        
        
        xlim = kwargs.get('xlim',[])
        figsize = kwargs.get('figsize',(10,6))
        estimate_unstand = self.estimate_unstand
        y_val = self.y_val
        t_val = self.t_val
        ylabel = 'Current (nA)' if self.current_mode else 'Spike Density'
        
        squared_error = (y_val - estimate_unstand)**2
        squared_error = squared_error/np.max(np.abs(squared_error)) # Normalize!
        squared_error = np.max(np.abs(y_val))*squared_error
        nrmse = NRMSE(estimate_unstand,y_val)
        
        plt.figure(figsize = figsize)
        
        if show_loss:
            plt.plot(t_val,squared_error, 'm--' ,label = "Squared error (normalized)", alpha = 0.3)

        plt.plot(t_val,y_val, color='k', linewidth=2, label='True Output')

        plt.plot(t_val,estimate_unstand, 'r--', label = 'CNMM Estimate | %s = %0.4f' %(self.fit_func,self.fitness))
        plt.xlabel('Time (msec)')
        plt.ylabel(ylabel)
        plt.title('CNMM Estimate vs True Output \nNRMSE = %0.4f | R-Value = %0.4f' %(nrmse,self.r_value))
        plt.xlim(xlim)
        plt.legend()

    
    def plot_train_estimate(self, show_loss = False):
        """
        This function plots the CNMM's Training Estimate against the True Output.
        
        params
            show_loss - a boolean flag indicating whether to show the squared error loss as a function of time
            superimposed with the 2 signals
        """
        
        
        
        estimate_train_unstand = self.estimate_train_unstand
        if hasattr(self,'estimate_train_unstand2'):
            
            estimate_train_unstand2 = self.estimate_train_unstand2
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        idx_split = self.idx_split
        y_train = self.y_truth[bb_y,bb_x,:idx_split]
        t_train = np.arange(0,idx_split*self.tres,self.tres)
        ylabel = 'Current (nA)' if self.current_mode else 'Spike Density'
        
        if hasattr(self,'estimate_train_unstand2'):
            squared_error = (y_train - estimate_train_unstand2)**2
            squared_error = squared_error/np.max(np.abs(squared_error)) # Normalize!
            squared_error = np.max(np.abs(y_train))*squared_error
            nrmse = NRMSE(estimate_train_unstand2,y_train)
        else:
            squared_error = (y_train - estimate_train_unstand)**2
            squared_error = squared_error/np.max(np.abs(squared_error)) # Normalize!
            squared_error = np.max(np.abs(y_train))*squared_error
            nrmse = NRMSE(estimate_train_unstand,y_train)
        
        plt.figure()
        
        if show_loss:
            plt.plot(t_train,squared_error, 'm--' ,label = "Squared error using new fb weights (normalized)", alpha = 0.3)

        plt.plot(t_train,y_train, color='k', linewidth=2, label='True Output (Training)')
        if hasattr(self,'estimate_train_unstand2'):
            plt.plot(t_train,estimate_train_unstand2, 'r--', label = 'CNMM Estimate (estimated feedback) | %s = %0.4f' %(self.fit_func,self.fitness_train))
        plt.plot(t_train,estimate_train_unstand, 'b:', label = 'CNMM Estimate (true feedback) | %s = %0.4f' %(self.fit_func,self.fitness_train))
        plt.xlabel('Time (msec)')
        plt.ylabel(ylabel)
        plt.title('CNMM Estimate vs True Output (TRAINING) \nNRMSE = %0.4f | R-Value = %0.4f' %(nrmse,self.r_value_train2))
        plt.legend()
        
    def plot_scatter(self, **kwargs):
        
        figsize = kwargs.get('figsize',(10,6))
        y_val = self.y_val
        estimate = self.estimate_unstand
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(y_val, estimate)
        max_val = np.max([np.max(estimate),np.max(y_val)]) # calculate the max value between both data and estimate
        
        min_val = np.min([np.min(estimate),np.min(y_val)])
        
        max_val_y = slope*max_val + intercept
        error = y_val - estimate
        
        # calculate heatmap density for better visualizations
        xy = np.vstack([y_val,estimate])
        color_map1 = stats.gaussian_kde(xy)(xy)
        xye = np.vstack([y_val,error])
        color_map2 = stats.gaussian_kde(xye)(xye)
        
        plt.figure(figsize = figsize)
        # Scatter
        plt.subplot(2,1,1)
        plt.title('Scatter Comparison \n y = %0.3f*x + %0.3f | R-value = %0.4f' %(slope, intercept, r_value))
        plt.scatter(y_val, estimate, alpha = 0.3, c = color_map1)
        plt.xlim([min_val - 5,max_val+5])
        plt.ylim([min_val - 5,max_val+5])
        plt.plot(plt.xlim(), plt.ylim(), color = 'k', linestyle = '-', scalex = False, scaley = False)
        plt.xlabel('True data')
        plt.ylabel('Estimate')
        plt.axis('square')
        
        # Error Scatter
        plt.subplot(2,1,2)
        plt.title('Error')
        plt.scatter(y_val, error, alpha = 0.3, c = color_map1)
        plt.xlim([min_val - 5,max_val+5])
        plt.ylim([min_val - 5,max_val+5])
        plt.xlabel('True data')
        plt.ylabel('Error')
        plt.axis('square')
        plt.tight_layout()
        
        
    def plot_exploration(self, num_cols: int = 4, **kwargs):
        """
        This function plots the exploration of the PSO over its generations in multiple subplots.
        Also plots the distribution (among all individuals) of the final value of each parameter
        
        params
            num_cols - number of columns for the subplots
        """
        
        assert hasattr(self,'evol_data'), "evol_data does not exist. Please run the CNMM.analyze_PSO() method."
        
        figsize = kwargs.get('figsize',(7,7))
        log_scale = kwargs.get('log_scale',0) # plot the colormap as log scale or not?
        clip_percentile = kwargs.get('clip_percentile',0)
        
        num_lmparams = self.num_lmparams
        num_generations = self.num_generations
        num_indivs = self.num_indivs
        evol_data = self.evol_data
        
        num_rows = (num_lmparams + num_cols - 1) // num_cols # ensure enough number of rows
        
        gens = list(range(num_generations))
        
        # normalize the parameter values to their respective min and max boundaries
        bounded_params = evol_data[:,:,:-1].copy()
        for pn in range(num_lmparams):
            
            if 'alpha' not in self.metaparam_labels['all'][pn]:
                upper_bound = self.upper_bounds[pn]
                lower_bound = self.lower_bounds[pn]
                bound_diff = upper_bound - lower_bound
                bounded_params[:,:,pn] = (bounded_params[:,:,pn] - lower_bound)/bound_diff
        
        # Plot the EXPLORATION of the parameter space
        fig = plt.figure(figsize = figsize)
        for pn in range(num_lmparams):
            plt.subplot(num_rows,num_cols,pn + 1)
            
            for indiv in range(num_indivs):
                colors = evol_data[indiv,:,-1]
                vmin = np.nanmin(evol_data[:,:,-1])
                vmax = np.nanpercentile(evol_data[:,:,-1],clip_percentile) if clip_percentile else np.nanmax(evol_data[:,:,-1]) # set the top clip of the colormap to be at the 95th percentile
                if log_scale:
                    im = plt.scatter(gens,evol_data[indiv,:,pn],c=colors,cmap = 'plasma', alpha = 0.6, norm=clrs.LogNorm(vmin=vmin, vmax=vmax))
                else:
                    im = plt.scatter(gens,evol_data[indiv,:,pn],c=colors,cmap = 'plasma', alpha = 0.6, vmin = vmin, vmax = vmax)
                
            plt.axhline(y=self.lower_bounds[pn], color='black', linestyle='-')
            plt.axhline(y=self.upper_bounds[pn], color='black', linestyle='-')
            
            plt.title(self.metaparam_labels['all'][pn])
            
        fig.colorbar(im, ax=fig.get_axes(), orientation = 'vertical')
        plt.suptitle('Exploration of parameter space')
        
        # Plot the scatterplot of the final value distribution of parameters (Normalized)
        xs = np.arange(0,num_lmparams)
        plt.figure(figsize = figsize)
        for indiv in range(num_indivs):
            colors = [evol_data[indiv,-1,-1] for i in range(num_lmparams)]
            vmin = np.nanmin(evol_data[:,-1,-1])
            vmax = np.nanpercentile(evol_data[:,-1,-1],clip_percentile) if clip_percentile else np.nanmax(evol_data[:,-1,-1])
            
            if log_scale:
                plt.scatter(xs,bounded_params[indiv,-1],c=colors,cmap = 'plasma', alpha = 0.6, norm=clrs.LogNorm(vmin=vmin, vmax=vmax))
            else:
                plt.scatter(xs,bounded_params[indiv,-1],c=colors,cmap = 'plasma', alpha = 0.6, vmin=vmin, vmax=vmax)

        plt.colorbar()
        plt.xticks(xs, self.metaparam_labels['all'], rotation = 45)
        plt.xlabel('Parameters')
        plt.ylabel('Final value (normalized)')
        plt.title('Distribution of final parameter values (Normalized)')
        
        
    def plot_fitness_evolution(self, num_cols: int = 4, **kwargs):
        """
        This function plots the fitness evolution of the PSO population over its generations.
        
        """
        
        assert hasattr(self,'evol_data'), "evol_data does not exist. Please run the CNMM.analyze_PSO() method."
        
        fit_func = self.fit_func
        num_lmparams = self.num_lmparams
        evol_data = self.evol_data
        log_scale = kwargs.get('log_scale',0)
        num_rows = (num_lmparams + num_cols - 1) // num_cols # ensure enough number of rows

        if fit_func == "r":
            fit_label = "R-Value"
            # best_indivs = evol_data[:,:,-1].argmax(axis = 0) # holds the individual with the best NRMSE at each generation
            best_indivs = np.nanargmax(evol_data[:,:,-1],axis = 0)
        elif fit_func == "se":
            fit_label = "Squared Error"
        elif fit_func == "quantile":
            fit_label = "Quantile Loss"
        elif fit_func == "mse":
            fit_label = "Mean Squared Error"
        else:
            fit_label = "NRMSE"
            # best_indivs = evol_data[:,:,-1].argmin(axis = 0) # holds the individual with the best NRMSE at each generation
            best_indivs = np.nanargmin(evol_data[:,:,-1],axis = 0)
        if fit_func == "r":
            worst_evol = np.nanmin(evol_data[:,:,-1],axis = 0)
            best_evol = np.nanmax(evol_data[:,:,-1],axis = 0)
            best_indivs = np.nanargmax(evol_data[:,:,-1],axis = 0)
        else:
            worst_evol = np.nanmax(evol_data[:,:,-1],axis = 0)
            best_evol = np.nanmin(evol_data[:,:,-1],axis = 0)
            best_indivs = np.nanargmin(evol_data[:,:,-1],axis = 0)
            
        best_train_evol = self.evol_train_data[best_indivs,np.arange(self.num_generations)]
        best_train_evol2 = self.evol_train_data2[best_indivs,np.arange(self.num_generations)]
        
        
        # Plot Fitness evolution of both validation and training
        plt.figure()
        plt.title('Population Fitness evolution')
        plt.plot(best_evol,alpha = 0.6, label = "Validation Loss")
        plt.plot(best_train_evol, alpha = 0.6, label = "Training loss (w/ true feedback)")
        plt.plot(best_train_evol2, alpha = 0.6, label = "Training loss (w/ predicted feedback)")
        plt.legend()
        plt.xlabel('Generation')
        plt.ylabel(fit_label)
        if log_scale: 
            plt.yscale('log')
        
        # Plot the r-values during optimization at training, training2, and validation


        # Plot the evolution of the metaparameters
        plt.figure()
        for pn in range(num_lmparams):
            plt.subplot(num_rows,num_cols,pn + 1)
            plt.title(self.metaparam_labels['all'][pn])
            plt.plot(evol_data[best_indivs,range(len(best_indivs)),pn])
            plt.axhline(y=self.lower_bounds[pn], color='black', linestyle='-')
            plt.axhline(y=self.upper_bounds[pn], color='black', linestyle='-')
        plt.suptitle('Population Metaparameter evolution')
        plt.tight_layout()
    
    def plot_r_values(self):
        """
        This function plots the r-value evolution of the PSO population over its generations.
        
        """
        
        #assert not (self.evol_r_value == None).all(), "R_values were not recorded properly, cannot plot them."
        
        fit_func = self.fit_func
        num_lmparams = self.num_lmparams
        evol_data = self.evol_data


        if fit_func == "r":
            fit_label = "R-Value"
            best_indivs = np.nanargmax(evol_data[:,:,-1],axis = 0)
        elif fit_func == "se":
            fit_label = "Squared Error"
        elif fit_func == "quantile":
            fit_label = "Quantile Loss"
        elif fit_func == "mse":
            fit_label = "Mean Squared Error"
        else:
            fit_label = "NRMSE"
            best_indivs = np.nanargmin(evol_data[:,:,-1],axis = 0)
        if fit_func == "r":

            worst_evol = np.nanmin(evol_data[:,:,-1],axis = 0)
            best_evol = np.nanmax(evol_data[:,:,-1],axis = 0)
            best_indivs = np.nanargmax(evol_data[:,:,-1],axis = 0)
        else:
            worst_evol = np.nanmax(evol_data[:,:,-1],axis = 0)
            best_evol = np.nanmin(evol_data[:,:,-1],axis = 0)
            best_indivs = np.nanargmin(evol_data[:,:,-1],axis = 0)
    
        # The r-values of the best individual at every generation
        best_r_vals = self.evol_r_value[best_indivs,np.arange(self.num_generations)]
        self.best_r_vals = best_r_vals
        
        # Plot r-values
        plt.figure()
        plt.title('R-Value evolution of best individuals')
        plt.plot(best_r_vals[:,2],alpha = 0.6, label = "Validation")
        plt.plot(best_r_vals[:,0],alpha = 0.6, label = "Training (w/ true feedback)")
        plt.plot(best_r_vals[:,1],alpha = 0.6, label = "Training (w/ predicted feedback)")
        
        plt.legend()
        plt.xlabel('Generation')
        plt.ylabel('R-Value')
        
        return best_r_vals
        
    
    def plot_population_stats(self):
        """
        This function plots the statistics of the population in PSO over generations.
        
        """
        
        assert hasattr(self,'evol_data'), "evol_data does not exist. Please run the CNMM.analyze_PSO() method."
        
        evol_data = self.evol_data
        fit_func = self.fit_func
        num_generations = self.num_generations
        
        plt.figure()

        if fit_func == "r":
            fit_label = "R-Value"
        elif fit_func == "se":
            fit_label = "Squared Error"
        elif fit_func == "mse":
            fit_label = "Mean Squared Error"
        elif fit_func == "quantile":
            fit_label = "Quantile Loss"
        else:
            fit_label = "NRMSE"

        if self.fit_func == "r":
            worst_evol = np.nanmin(evol_data[:,:,-1],axis = 0)
            best_evol = np.nanmax(evol_data[:,:,-1],axis = 0)
        else:
            worst_evol = np.nanmax(evol_data[:,:,-1],axis = 0)
            best_evol = np.nanmin(evol_data[:,:,-1],axis = 0)


        avg_evol = np.mean(evol_data[:,:,-1],axis = 0)
        stds = np.std(evol_data[:,:,-1],axis = 0)

        plt.plot(worst_evol, 'r-' , label = 'worst', alpha = 0.6)
        plt.plot(avg_evol, 'b-' , label = 'average', alpha = 0.6)
        plt.fill_between(range(num_generations),avg_evol+stds,avg_evol-stds, alpha = 0.3, color = 'b')
        plt.plot(best_evol, 'g-' , label = 'best', alpha = 1, linewidth = 3)
        plt.legend()
        plt.xlabel('Generation')
        plt.ylabel(fit_label)
        plt.title('Population Statistics')
        
    def plot_error_heatmap(self, num_bins = (20,20)):
        """
        This function plots 2-Dimensional heatmaps of the error with the x-axis 
        being the true spike density (Y), the y-axis being the derivative of the true spike density,
        and the color representing the normalized residual.
        
        params
            num_bins - a tuple defining the number of (ybins,xbins) in the heatmap
        
        """
        
        # 2D color plots with x axis being true spike density (Y) and the y-axis 
        # being delta spike density, and color = normalized residual
        
        y_hat = self.estimate_unstand
        y = self.y_val
        
        e = y_hat - y
        e_total = np.sum(np.abs(e))
        # Calculate slope using (y[i+1] - y[i-1]) / 2
        dy = (y[2:] - y[:-2])/2
        dy = np.insert(dy,0,0)
        dy = np.append(dy,0)
        
        # separate the negative and positive errors out
        e_pos = e.copy()
        e_pos[e_pos < 0 ] = 0
        e_pos_norm = e_pos.copy()/e_total
        
        e_neg = e.copy()
        e_neg[e_neg > 0 ] = 0
        e_neg = np.abs(e_neg)
        e_neg_norm = e_neg.copy()/e_total
        
        num_y_bins = num_bins[0]
        num_dy_bins = num_bins[1]
        y_binsize = int((y.max()-y.min())/num_y_bins)
        dy_binsize = int((dy.max()-dy.min())/num_dy_bins)
        
        # Define the number of bins for y and e
        y_bins = np.arange(y.min(), y.max()+y_binsize, y_binsize)
        dy_bins = np.arange(dy.min(), dy.max()+dy_binsize, dy_binsize)
        
        # Compute 2D histograms
        # These ones are normalized to show % contribution to total error
        # The positive and negative histogram should sum to 1
        histw_pos_norm, _, _ = np.histogram2d(y, dy, bins=[y_bins, dy_bins], weights = e_pos_norm)
        histw_neg_norm, _, _ = np.histogram2d(y, dy, bins=[y_bins, dy_bins], weights = e_neg_norm)
        
        # In these histograms, each bin contains the weighted sum of error (count * error)
        histw_pos, _, _ = np.histogram2d(y, dy, bins=[y_bins, dy_bins], weights = e_pos)
        histw_neg, _, _  = np.histogram2d(y, dy, bins=[y_bins, dy_bins], weights = e_neg)
        
        # In these histograms, each bin contains the COUNT
        hist_pos, _, _ = np.histogram2d(y, dy, bins=[y_bins, dy_bins])
        hist_neg, _, _  = np.histogram2d(y, dy, bins=[y_bins, dy_bins])
        
        # Divied in order to get the MEAN error for each bin
        histw_avg_pos = np.where(hist_pos != 0, histw_pos / hist_pos, 0)
        histw_avg_neg = np.where(hist_neg != 0, histw_neg / hist_neg, 0)
        
        # print("Check is the sum of histw_pos_norm + histw_neg_norm = 1?", np.sum(histw_pos_norm) + np.sum(histw_neg_norm))
        
        """ NORMALIZED CONTRIBUTION TO TOTAL ERROR PLOTS """
        # Create the POSITIVE heatmap
        plt.figure()
        plt.imshow(histw_pos_norm, cmap='viridis', origin='lower', extent=[y_bins.min(), y_bins.max(), dy_bins.min(), dy_bins.max()])
        plt.colorbar(label='Proportional Error Contribution')
        
        # Add labels and title
        plt.xlabel('True Spike Density')
        plt.ylabel('Slope')
        plt.title('Proportional Error Contribution vs spike density and slope (Overshooting) \n Positive error sum fraction = %0.4f' %(np.sum(histw_pos_norm)))
        
        # Create the NEGATIVE heatmap
        plt.figure()
        plt.imshow(histw_neg_norm, cmap='viridis', origin='lower', extent=[y_bins.min(), y_bins.max(), dy_bins.min(), dy_bins.max()])
        plt.colorbar(label='Proportional Error Contribution')
        
        # Add labels and title
        plt.xlabel('True Spike Density')
        plt.ylabel('Slope')
        plt.title('Proportional Error Contribution vs spike density and slope (Undershooting) \n Negative error sum fraction = %0.4f' %(np.sum(histw_neg_norm)))
        
        """ MEAN ERROR PLOTS """
        # Create the POSITIVE heatmap
        plt.figure()
        plt.imshow(histw_avg_pos, cmap='viridis', origin='lower', extent=[y_bins.min(), y_bins.max(), dy_bins.min(), dy_bins.max()])
        plt.colorbar(label='Mean Error')
        
        # Add labels and title
        plt.xlabel('True Spike Density')
        plt.ylabel('Slope')
        plt.title('Mean Error vs spike density and slope (Overshooting)')
        
        # Create the NEGATIVE heatmap
        plt.figure()
        plt.imshow(histw_avg_neg, cmap='viridis', origin='lower', extent=[y_bins.min(), y_bins.max(), dy_bins.min(), dy_bins.max()])
        plt.colorbar(label='Mean Error')
        
        # Add labels and title
        plt.xlabel('True Spike Density')
        plt.ylabel('Slope')
        plt.title('Mean Error vs spike density and slope (Undershooting)' )


    def compute_kernels(self):
        num_input = self.num_input
        M = self.M
        basis_s_y = self.basis_s_y
        basis_s_x  = self.basis_s_x
        basis_t =  self.basis_t
        weights = self.weights
        
        kernels = {}
        ind_st = 0
        for nn in range(num_input):
            
            if self.kernels_used[nn]:
            
                if self.s_contained[nn]:
                    
                    # Construct spatio-temporal kernel
                    kernels[nn] = np.zeros((basis_s_y[nn][1].shape[1], basis_s_x[nn][1].shape[1], basis_t[nn][1].shape[1]))
                    #kernels[nn] += weights[ind_st]
                    ind_st += 1
                    
                    for t_k in range(1,len(basis_t[nn])+1):
                        for t_b in range(len(basis_t[nn][t_k])):
                            for ky in range(1,len(basis_s_y[nn])+1):
                                for by in range(len(basis_s_y[nn][ky])):
                                    for kx in range(1,len(basis_s_x[nn])+1):
                                        for bx in range(len(basis_s_x[nn][kx])):
                                            #print(f'kernel_ST += weights[{ind_st}]*basis_s_y[{nn}][{ky}][{by}][:,None,None]*basis_s_x[{nn}][{kx}][{bx}][None,:,None]*basis_t[{nn}][{t_k}][{t_b}][None,None,:]')
                                            kernels[nn] += weights[ind_st]*basis_s_y[nn][ky][by][:,None,None]*basis_s_x[nn][kx][bx][None,:,None]*basis_t[nn][t_k][t_b][None,None,:]
                                            ind_st += 1
                else:
                    kernels[nn] = np.zeros(M)
                    #kernels[nn] += weights[ind_st]
                    ind_st += 1
                    
                    for t_k in range(1,len(basis_t[nn])+1):
                        for t_b in range(len(basis_t[nn][t_k])):
                            kernels[nn] += weights[ind_st]*basis_t[nn][t_k][t_b]
                            ind_st += 1
                        
        self.kernels = kernels

    def compute_kernel_freq_response(self,**kwargs):
        # Computes the FFTs and PSDs of the kernels
        
        nperseg = kwargs.get('nperseg',1024)
        num_input = self.num_input
        
        if not hasattr(self,'kernels'):
            self.compute_kernels()
            
        fs = 1/(self.tres*1e-3) # Sampling Frequency in Hz
        self.kernel_FFTs = {}
        self.kernel_PSDs = {}

        for nn in range(num_input):
            
            if self.kernels_used[nn]:
                
                if self.kernels[nn].ndim == 1:  # Case for a 1D Temporal Kernel
                    self.kernel_FFTs[nn] = np.fft.rfft(self.kernels[nn])
                    freqs_PSD, temp_PSD = signal.welch(self.kernels[nn], fs, nperseg = nperseg)
                    self.kernel_PSDs[nn] = temp_PSD
                    
                elif self.kernels[nn].ndim == 3: # Case for a 3D Spatio-Temporal Kernel
                    
                    # Create a placeholder for multiple temporal FFTs/PSDs at each lag
                    self.kernel_FFTs[nn] = np.zeros((self.kernels[nn].shape[0],self.kernels[nn].shape[1],int(np.floor(self.M/2)+1)))
                    self.kernel_PSDs[nn] = np.zeros((self.kernels[nn].shape[0],self.kernels[nn].shape[1],len(freqs_PSD)))
                    
                    for i in range(self.kernels[nn].shape[0]): # Loop through all of the y lags of the kernel
                    
                        for j in range(self.kernels[nn].shape[1]):   # Loop through all of the x lags of the kernel
                        
                            self.kernel_FFTs[nn][i,j,:] = np.fft.rfft(self.kernels[nn][i,j,:])
                            
                            freqs_PSD, temp_PSD = signal.welch(self.kernels[nn][i,j,:], fs, nperseg = nperseg)
                            self.kernel_PSDs[nn][i,j,:] = temp_PSD
                
        self.freqs_kernel_FFT = np.fft.rfftfreq(self.M,d = 1/fs)
        self.freqs_kernel_PSD = freqs_PSD
        
        return self.freqs_kernel_FFT, self.kernel_FFTs, self.freqs_kernel_PSD, self.kernel_PSDs

    def plot_kernels(self, num_columns = 3, tlim = 10,**kwargs):
        
        xlim = kwargs.get('xlim',[-10,500])
        
        if not hasattr(self,'kernels'):
            self.compute_kernels()
            
        kernels = self.kernels
        
        # Plot the spatio temporal kernels as heatmaps in separate subplot/figures
        num_columns = 3 # desired number of columns for subplots
        tlim = 10 # ms (how far in time do we want to see the kernels?)
        cmap_rb = clrs.LinearSegmentedColormap.from_list('custom', ['blue', 'white', 'red'])
        fig_kernel_labels = ['Entorhinal Cortex', 'Dentate Gyrus', 'Coupling','Feedback']
        
        # Plot each kernel
        for nn in kernels.keys():
            
            if self.kernels_used[nn]:
            
                if self.s_contained[nn]: # case for ST kernels
                    
                    self.plot_ST_kernel(kernels[nn], fig_kernel_labels[nn], num_columns, tlim)
                    
                else: # case for temporal kernels
                    
                    plt.figure()
                    plt.title('%s Kernel Visualization' %(fig_kernel_labels[nn]))
                    t_vec = np.arange(len(kernels[nn])) * self.tres
                    plt.plot(t_vec,kernels[nn])
                    plt.xlabel('Time (ms)')
                    plt.ylabel('Amplitude')
                    plt.xlim(xlim)

    def plot_kernel_PSDs(self,**kwargs):
        # Plot the PSDs of kernels
        
        xlim = kwargs.get('xlim',[-1, 30])
        figsize = kwargs.get('figsize',(10,5))
        bigfigsize = kwargs.get('bigfigsize',(14,8))
        kernel_labels = ['Entorhinal Cortex', 'Dentate Gyrus', 'CA3 Coupling', 'Feedback']
        
        if not hasattr(self,'kernel_PSDs'):
            self.compute_kernel_freq_response()
        
        for nn in range(self.num_input):
            if self.kernels_used[nn]:
                if self.kernel_PSDs[nn].ndim == 1:
                    plt.figure(figsize = figsize)
                    plt.title('Power Spectral Density of %s Kernel' %(kernel_labels[nn]))
                    plt.plot(self.freqs_kernel_PSD,self.kernel_PSDs[nn])
                    plt.xlabel('Frequency (Hz)')
                    plt.xlim(xlim)
                    
                elif self.kernel_PSDs[nn].ndim == 3: # 3D case. Plot all temporal kernels across spatial lags
                    num_rows = self.kernel_PSDs[nn].shape[0]
                    num_cols = self.kernel_PSDs[nn].shape[1]
                    fig,axs = plt.subplots(num_rows, num_cols, sharex = True, figsize = bigfigsize)
                    plt.suptitle('Power Spectral Density of %s Kernel ' %(kernel_labels[nn]))
                    
                    
                    for ii in range(num_rows):
                        for jj in range(num_cols):
                            axs[ii][jj].plot(self.freqs_kernel_PSD,self.kernel_PSDs[nn][num_rows - 1 - ii,jj,:]) # reverse the order of the rows with num_rows - 1 - ii so that the bottom row represents y = ystart
                            
                    fig.text(0.5, 0.02, 'Frequency (Hz)', ha='center', va='center', fontsize=12)
                    plt.xlim(xlim)
                    
                    # Plot the mean PSD to look at a single trace
                    avg_PSD = np.mean(self.kernel_PSDs[nn],axis = (0,1))
                    plt.figure(figsize = figsize)
                    
                    plt.title('Power Spectral Density of %s Kernel Averaged Across Spatial Lags' %(kernel_labels[nn]))
                    plt.plot(self.freqs_kernel_PSD,avg_PSD)
                    plt.xlabel('Frequency (Hz)')
                    plt.xlim(xlim)
                    
                    # plt.tight_layout()
                
        

    def plot_ST_kernel(self, kernel, label, num_columns = 3, tlim = 10):
        
        cmap_rb = clrs.LinearSegmentedColormap.from_list('custom', ['blue', 'white', 'red'])
        num_ybins = kernel.shape[0] 
        num_xbins = kernel.shape[1]
        
        # obtain the indices that represent the first, middle, and last spatial lags in both x and y
        ixs = np.array([0,int(num_xbins/2),-1]) # indices for holding x constant
        iys = np.array([0,int(num_ybins/2),-1]) # indices for holding y constant
        
        # find the ends of the kernel in terms of msec and mm
        y_end = self.yres/2*kernel.shape[0] # mm
        x_end = self.xres/2*kernel.shape[1] # mm
        t_end = self.tres*kernel.shape[2]   # msec
        
        y_lags = [y_end,0,-y_end]
        x_lags = [x_end,0,-x_end]
        t_lags = np.array([0,6,10])
        its = (np.array(t_lags/self.tres)).astype(int) # time indices for holding time constant
        
        plt.figure()
        plt.suptitle('%s Kernel Visualization' %(label))
        # Plot the first row of subplots, which holds x constant
        for i in range(num_columns):
            plt.subplot(3,3,i+1)
            plt.title('x-lag = %0.2f mm' %(x_lags[i]))
            kernel_norm = kernel[:,ixs[i],:]/np.max(np.abs(kernel[:,ixs[i],:]))
            
            plt.imshow(kernel_norm, cmap = cmap_rb, aspect = 'auto', norm = clrs.CenteredNorm(), interpolation = 'spline36', 
                       extent = [0,t_end,-y_end,y_end])
            plt.xlim([0,tlim])
            plt.xlabel('Time (ms)')
            if i == 0:
                plt.ylabel('y-spatial lag \n (mm)')
                
        # Remove the last plot in the top right in case there aren't enough x-samples ( < 3 )
        if num_xbins < 3:
            plt.subplot(3,3,2)
            plt.gcf().get_axes()[1].remove()
            
        # Plot the second row of subplots, which holds y constant
        for i in range(num_columns):
            plt.subplot(3,3,i+4)
            plt.title('y-lag = %0.2f mm' %(y_lags[i]))
            kernel_norm = kernel[iys[i],:,:]/np.max(np.abs(kernel[iys[i],:,:]))
            
            plt.imshow(kernel_norm, cmap = cmap_rb, aspect = 'auto', norm = clrs.CenteredNorm(), interpolation = 'spline36', 
                       extent = [0,t_end,-x_end,x_end])
            plt.xlim([0,tlim])
            plt.xlabel('Time (ms)')
            
            
            if i == 0:
                plt.ylabel('x-spatial lag \n (mm)')
                
        # Plot the third row of subplots, which holds y constant
        for i in range(num_columns):
            plt.subplot(3,3,i+7)
            plt.title('time lag = %0.1f ms' %(t_lags[i]))
            kernel_norm = kernel[:,:,its[i]]/np.max(np.abs(kernel[:,:,its[i]]))
            
            plt.imshow(kernel_norm, cmap = cmap_rb, aspect = 'auto', norm = clrs.CenteredNorm(), interpolation = 'spline36', 
                       extent = [-y_end,y_end,-x_end,x_end])

            plt.xlabel('x-spatial lag \n (mm)')
            
            if i == 0:
                plt.ylabel('y-spatial lag \n (mm)')

        plt.tight_layout()    

    def plot_kernel_outputs(self,**kwargs):
        
        figsize = kwargs.get('figsize',(10,6))
        kernel_ests = self.kernel_ests
        fig_kernel_labels = ['Entorhinal Cortex', 'Dentate Gyrus', 'Coupling','Feedback']
        t_val = self.t_val
        y_val = self.y_val
        estimate = self.estimate_unstand
        
        
        """Plot Kernel Outputs + Estimate (Validation)"""
        fig,axs = plt.subplots(5,1,sharex = True, figsize = figsize)
        plt.suptitle("Kernel Outputs and Estimate Comparison (Validation)")
        for i,ax in enumerate(axs[:4]):
            ax.plot(t_val,kernel_ests[i], label = fig_kernel_labels[i] + ' Kernel')
            ax.legend()

        axs[4].plot(t_val,y_val,'k-',alpha = 0.6, label = 'Reference')
        axs[4].plot(t_val,estimate,'r--',alpha = 0.6, label = 'NMM Estimate')
        axs[4].set_xlabel("Time (msec)")
        axs[4].legend()
        
        
    def calculate_kernel_energy(self):
        kernel_energy = [np.sqrt(np.sum(self.kernels[nn]**2)/self.kernels[nn].size) if self.kernels_used[nn] else 0 for nn in self.kernel_ests ]
        kernel_output_energy = [np.sum(self.kernel_ests[nn]**2) if self.kernels_used[nn] else 0 for nn in self.kernel_ests]
        
        self.kernel_energy = kernel_energy
        self.kernel_output_energy = kernel_output_energy
        
    def plot_kernel_energy(self,**kwargs):
        # Plots both Kernel Energy and Kernel Output Energy
        # must run validate() first in order for self.kernel_ests to exist
        
        figsize = kwargs.get('figsize',(8,5))
        
        if not hasattr(self,'kernel_energy'):
            self.calculate_kernel_energy()

        kernel_energy = self.kernel_energy
        kernel_output_energy = self.kernel_output_energy
        
        # Plot Kernel Energy
        plt.figure(figsize = figsize)
        plt.title('Kernel Energy')
        plt.bar(self.kernel_labels,kernel_energy,edgecolor = 'black')
        
        # Plot Kernel Output Energy
        plt.figure(figsize = figsize)
        plt.title('Kernel Output Energy')
        plt.bar(self.kernel_labels,kernel_output_energy,edgecolor = 'black')
        
        
        self.kernel_energy = kernel_energy
        self.kernel_output_energy = kernel_output_energy
        
        return kernel_energy, kernel_output_energy
        
        
    def plot_kernel_training_outputs(self):
        num_input = self.num_input
        M = self.M
        
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        idx_split = self.idx_split
        y_train = self.y[bb_y,bb_x,:idx_split]
        fig_kernel_labels = ['Entorhinal Cortex', 'Dentate Gyrus', 'Coupling','Feedback']
        estimate_train_unstand = self.estimate_train_unstand2
        t_train = self.t_train
        
        # Compute the kernel output estimations at TRAINING
        kernel_ests_train = {}
        start_ind = 0
        for nn in range(num_input):
            end_ind = int(start_ind + self.design_sizes[nn])
            kernel_ests_train[nn] = np.matmul(self.X_train[M:,start_ind:end_ind],self.weights[start_ind:end_ind])
            # kernel_ests_train_sum += kernel_ests_train[nn]
            start_ind = end_ind
        
        self.kernel_ests_train = kernel_ests_train
        
        """Plot Kernel Outputs (Training)"""
        fig,axs = plt.subplots(5,1,sharex = True)
        plt.suptitle("Kernel Outputs and Estimate Comparison (Training)")
        for i,ax in enumerate(axs[:4]):
            ax.plot(t_train,kernel_ests_train[i], label = fig_kernel_labels[i] + ' Kernel')
            ax.legend()

        t_train2 = np.arange(0,idx_split*self.tres,self.tres)
        axs[4].plot(t_train2,y_train,'k-',alpha = 0.6, label = 'Reference')
        axs[4].plot(t_train2,estimate_train_unstand,'r--',alpha = 0.6, label = 'NMM Estimate')
        axs[4].set_xlabel("Time (msec)")
        axs[4].legend()
        
    def plot_coup_comparison(self):
        coup_kernel_output = self.kernel_ests[2]
        bb_y = self.bb[0]
        bb_x = self.bb[1]
        t_val = self.t_val
        y_val = self.y_val
        coup_kern_output_unstand = coup_kernel_output*self.y_stds[bb_y,bb_x] + self.y_means[bb_y,bb_x]
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(y_val, coup_kern_output_unstand)
        
        plt.figure()
        plt.plot(t_val,y_val,'k-',alpha = 0.6, label = 'Reference')
        plt.plot(t_val,coup_kern_output_unstand,'r--', label = "Coupling Kernel output")
        plt.title("R-Value = %0.4f" %(r_value))
        plt.xlabel('Time (msec)')
        plt.legend()

    def plot_freq_analysis(self,**kwargs):
        labels = ['EC', 'DG-GC', 'Coupling CA3', 'Auto-Regressive', 'CA3 Output']
        figsize = kwargs.get('figsize',(7,7))
        xlim = kwargs.get('xlim',[-5,60])
        tres = self.tres
        idx_split = self.idx_split
        split = self.split
        val_split = self.val_split
        bb_y, bb_x = self.bb
        M = self.M
        x_temp = self.x_stand if self.stand else self.x
        kernel_ests = self.kernel_ests
        num_input = self.num_input
        
        # Get the timestamps
        t_valstop = val_split*tres # how long the validation series is in time (msec)
        t = np.arange(0,t_valstop,tres) # time vector for validation
        t_trainstop = idx_split*tres # how long the training series is in time (msec)
        t_train = np.arange(0,t_trainstop,tres) # time vector for training
        fs = 1 / (t[1] - t[0]) * 1e3 # Convert to Hz
        
        # Compute the kernel output estimations at TRAINING
        kernel_ests_train = {}
        start_ind = 0
        for nn in range(num_input):
            end_ind = int(start_ind + self.design_sizes[nn])
            kernel_ests_train[nn] = np.matmul(self.X_train[M:,start_ind:end_ind],self.weights[start_ind:end_ind])
            # kernel_ests_train_sum += kernel_ests_train[nn]
            start_ind = end_ind
        
        # Compute the training estimate
        estimate_train = (np.matmul(self.X_train,self.weights))[M:]
        
        # Get the frequencies based on timesteps
        fft_val = []
        fft_train = []
        psds_val = []
        psds_train = []
        psds_x_train = []
        psds_x_val = []

        # Compute PSDs on Kernel outputs
        for nn in range(num_input):
            freqs, psd_val = signal.welch(kernel_ests[nn],fs, nperseg = 1024)
            freqs, psd_train = signal.welch(kernel_ests_train[nn],fs, nperseg = 1024)
            
            psds_val.append(psd_val)
            psds_train.append(psd_train)
            
        # Compute PSD on NMM estimate
        freqs, psd_val = signal.welch(self.estimate_stand,fs, nperseg = 1024)
        freqs, psd_train = signal.welch(estimate_train,fs, nperseg = 1024)
        
        psds_val.append(psd_val)
        psds_train.append(psd_train)
        
        # Compute PSD on True Data
        freqs, psd_val_true = signal.welch(self.y_stand[bb_y,bb_x,idx_split+M:],fs, nperseg = 1024)
        freqs, psd_train_true = signal.welch(self.y_stand[bb_y,bb_x,M:idx_split],fs, nperseg = 1024)
        
        # Compute PSDs on raw input signals
        for i in range(num_input - 1):
            freqs, psd_x_train = signal.welch(x_temp[bb_y,bb_x,:idx_split,i], fs, nperseg = 1024)
            freqs, psd_x_val = signal.welch(x_temp[bb_y,bb_x,idx_split:,i], fs, nperseg = 1024)
            
            # Append the interpolated versions of the PSDs so that I can take the difference between PSDs
            psds_x_train.append(psd_x_train)
            psds_x_val.append(psd_x_val)
        
     
        # Training PSD plots
        fig,axs = plt.subplots(5,1,sharex = True, figsize = figsize)
        plt.suptitle("Power Spectrum (Training)")
        for i,ax in enumerate(axs):
            ax.plot(freqs,psds_train[i],label = labels[i])
            if i == 4:
                ax.plot(freqs,psd_train_true, 'k-' , label = 'True CA3 Output', alpha = 0.6)
            ax.legend()
        ax.set_xlabel("Frequency (Hz)")
        ax.set_xlim(xlim)
        
        # Validation PSD plots
        fig2,axs2 = plt.subplots(5,1,sharex = True, figsize = figsize)
        plt.suptitle("Power Spectrum (Validation)")
        for i,ax in enumerate(axs2):
            ax.plot(freqs,psds_val[i],label = labels[i])
            if i == 4:
                ax.plot(freqs,psd_val_true, 'k-', label = 'True CA3 Output', alpha = 0.6)
            ax.legend()
        ax.set_xlabel("Frequency (Hz)")
        ax.set_xlim(xlim)
        
        ### Plots of JUST the PSDs of the Outputs (training and validation/estimate and true output) and their differences ###
        fig,axs = plt.subplots(2,2,sharex = True)
        plt.suptitle("Power Spectrum")
        # Training
        axs[0][0].set_title("Training PSDs")
        axs[0][0].plot(freqs,psd_train_true, 'k-', label = 'True CA3 Output', alpha = 0.6)
        axs[0][0].plot(freqs,psds_train[4], label = "CNMM Estimate", alpha = 0.6)
        axs[0][0].legend()
        # Validation
        axs[1][0].set_title("Validation PSDs")
        axs[1][0].plot(freqs,psd_val_true, 'k-', label = 'True CA3 Output', alpha = 0.6)
        axs[1][0].plot(freqs,psds_val[4], label = "CNMM Estimate", alpha = 0.6)
        axs[1][0].legend()
        axs[1][0].set_xlabel("Frequency (Hz)")
        
        # Plot the difference in PSDs
        psd_diff_train = np.abs(psds_train[4]) - np.abs(psd_train_true)
        psd_diff_val = np.abs(psds_val[4]) - np.abs(psd_val_true)
        
        axs[0][1].set_title("Power Spectrum Diff (Training)")
        axs[0][1].plot(freqs, psd_diff_train, "r")
        axs[0][1].axhline(y=0, color='black', linestyle='-')
        

        axs[1][1].set_title("Power Spectrum Diff (Validation)")
        axs[1][1].plot(freqs, psd_diff_val, "r")
        axs[1][1].axhline(y=0, color='black', linestyle='-')
        axs[1][1].set_xlabel("Frequency (Hz)")
        ######################################################################################################################
        
        # Plot the PSDs of the raw input signals during TRAINING
        # Normalize the PSDs
        psds_x_train_norm = []
        psds_train_norm = []
        for i in range(len(psds_x_train)):
            psds_x_train_norm.append(psds_x_train[i]/np.max(psds_x_train[i]))
            psds_train_norm.append(psds_train[i]/np.max(psds_train[i]))
        
        input_labels = ['EC','DG','Auto-Regressive']
        fig,axs = plt.subplots(3,2,sharex = True)
        plt.suptitle("Comparison of Power Spectrum of Raw Input Signals and Kernel Outputs (TRAINING, NORMALIZED)")
        for i in range(3):
            for j in range(2):
                if j == 0:
                    axs[i][j].plot(freqs, psds_x_train_norm[i], 'b-', alpha = 0.5, label = 'Raw input from %s' %(input_labels[i]))
                    axs[i][j].plot(freqs, psds_train_norm[i], 'r-', alpha = 0.5, label = 'Output from %s Kernel' %(input_labels[i]))
                else:
                    diff = psds_train[i] - psds_x_train[i]
                    axs[i][j].plot(freqs,diff, 'g-', alpha = 0.5, label = "Difference in PSD at %s" %(input_labels[i]))
                axs[i][j].legend()
                    
        # set titles
        axs[i][0].set_xlabel("Frequency (Hz)")
        axs[i][1].set_xlabel("Frequency (Hz)")
        axs[0][0].set_title('PSDs')
        axs[0][1].set_title('Difference in PSDs')
        
        # Plot the PSDs of the raw input signals during VALIDATION
        # Normalize the PSDs
        psds_x_val_norm = []
        psds_val_norm = []
        for i in range(len(psds_x_val)):
            psds_x_val_norm.append(psds_x_val[i]/np.max(psds_x_val[i]))
            psds_val_norm.append(psds_val[i]/np.max(psds_val[i]))
        
        fig,axs = plt.subplots(3,2,sharex = True)
        plt.suptitle("Comparison of Power Spectrum of Raw Input Signals and Kernel Outputs (VALIDATION, NORMALIZED)")
        for i in range(3):
            for j in range(2):
                if j == 0:
                    axs[i][j].plot(freqs, psds_x_val_norm[i], 'b-', alpha = 0.5, label = 'Raw input from %s' %(input_labels[i]))
                    axs[i][j].plot(freqs, psds_val_norm[i], 'r-', alpha = 0.5, label = 'Output from %s Kernel' %(input_labels[i]))
                else:
                    diff = psds_val[i] - psds_x_val[i]
                    axs[i][j].plot(freqs,diff, 'g-', alpha = 0.5, label = "Difference in PSD at %s" %(input_labels[i]))
                axs[i][j].legend()
                    
        # set titles
        axs[i][0].set_xlabel("Frequency (Hz)")
        axs[i][1].set_xlabel("Frequency (Hz)")
        axs[0][0].set_title('PSDs')
        axs[0][1].set_title('Difference in PSDs')
        
        # return freqs_train, freqs_val, fft_train, fft_val, fft_train_true, fft_val_true
        return freqs, psds_train, psds_val, psd_train_true, psd_val_true, psds_x_train, psds_x_val
        
    
    def plot_timings(self):
        # Plot the timings of each individual
        
        timings = self.timings # rows = individuals or ranks | cols = generations
        t_labels = ['Basis Functions','Design Tensor','Weight Esimation', 'Validation','Comm.Gather()']
        timings_keys = list(timings.keys())
        
        # Make a dictionary with only time samples (don't care about the individuals)
        timings_flat = {key_timing:timings[key_timing].flatten() for key_timing in timings_keys}
        
        # Plot timings as histogram
        plt.figure()
        plt.suptitle('Timings of PSO stages')
        for i,key_timing in enumerate(list(timings_keys)):
            plt.subplot(2,3,i+1)
            plt.title(t_labels[i] + " | Mean = %0.2f | STD = %0.2f" %(np.mean(timings_flat[key_timing]), np.std(timings_flat[key_timing])))
            plt.hist(timings_flat[key_timing], bins = 20, edgecolor = 'black')
        
            if i > 2:
                plt.xlabel('Time (minutes)')
                
        # Plot bar graphs
        # Calculate means, mins, and maxs
        means = [np.mean(timings_flat[key]) for key in timings_keys]
        mins = [np.min(timings_flat[key]) for key in timings_keys]
        maxs = [np.max(timings_flat[key]) for key in timings_keys]

        # Calculate the error bars (distance from mean to min and max)
        errors = [[mean - min_val, max_val - mean] for mean, min_val, max_val in zip(means, mins, maxs)]
        errors = np.array(errors).T  # Need to transpose to match the format expected by plt.bar

        # Create the bar plot
        plt.figure(figsize=(10, 6))
        bars = plt.bar(t_labels, means, yerr=errors, capsize=10, color='skyblue')

        # Add text labels on top of each bar to show the mean value
        for bar, mean in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f'{mean:.2f}', ha='center', va='bottom')

        # Set labels and title
        plt.xlabel('Tasks')
        plt.ylabel('Time (Minutes)')
        plt.title('Average Time Spent in PSO Stages')

        # Display the plot
        plt.tight_layout()
        plt.show()
        
    def plot_basis_t(self, nn = 2, num_per_order = 3):
        # Plot the first few bases in time domain of the nnth kernel
        
        basis_t = self.basis_t[nn]
        order_k = len(basis_t)
        t = np.arange(0,self.M*self.tres,self.tres)
        
        fig, axs = plt.subplots(order_k,1, sharex = True)
        plt.suptitle("Visualization of temporal basis at %s kernel" %(self.kernel_labels[nn]))
        for order in np.arange(1,order_k+1):
            for i in range(num_per_order):
                axs[order-1].set_title("Kernel Order: %i" %(order))
                axs[order-1].plot(t,basis_t[order][i+1], label = "Basis Order = %i" %(i+1))
                axs[order-1].legend()
        axs[-1].set_xlabel("Time (msec)")
        
        plt.xlim([-10,50])
        plt.tight_layout()
        
    def check_fb_stability(self):
        """
        Check if a feedback kernel is stable by computing the roots of the characteristic equation.
        
        Parameters:
        weights (numpy.ndarray): Feedback kernel weights [w_0, w_1, ..., w_p].
        
        Returns:
        bool: True if stable (all roots inside unit circle), False if unstable.
        float: Maximum absolute root magnitude.
        """
        # Exclude the first weight if it's zero, as it doesn't contribute to feedback
        # If w_0 is meant to be part of the feedback, include it
        feedback_weights = self.weights_fb[1:] if self.weights_fb[0] == 0 else self.weights_fb
        
        # Form the characteristic polynomial: [1, -w_1, -w_2, ..., -w_p]
        # For an AR model: 1 - w_1 z^-1 - w_2 z^-2 - ... - w_p z^-p = 0
        # In polynomial form: z^p - w_1 z^(p-1) - ... - w_p = 0
        poly_coeffs = [1] + [-w for w in feedback_weights]
        
        # Compute roots of the characteristic equation
        roots = np.roots(poly_coeffs)
        
        # Compute the absolute values (magnitudes) of the roots
        root_magnitudes = np.abs(roots)
        
        # Check if any root has magnitude >= 1
        max_magnitude = np.max(root_magnitudes)
        is_stable = max_magnitude < 1.0
        
        return is_stable
        
        
    def save_estimate(self,path):
        
        
        with open(path+'estimate.pickle','wb') as f:
            pickle.dump(self.estimate_unstand, f)
            
        print("Saved estimate!")
        
      
def import_module_from_file(filepath):
    # Extract the module name from the file path
    module_name = filepath.rsplit('/', 1)[-1].replace('.py', '')
    
    # Create a module spec from the file path
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    
    return module

def mod2sns(module):
    """
    Convert a module's attributes to a SimpleNamespace, raising an error for unpickleable attributes.
    
    Args:
        module: A Python module object.
        
    Returns:
        SimpleNamespace: A SimpleNamespace with the module's non-private attributes.
        
    Raises:
        TypeError: If any attribute is unpickleable, including the attribute name.
    """
    params_dict = {}
    for key, value in module.__dict__.items():
        if key.startswith('_'):
            continue
        try:
            pickle.dumps(value)  # Test pickleability
            params_dict[key] = value
        except (TypeError, pickle.PicklingError) as e:
            # raise TypeError(f"Attribute '{key}' is unpickleable: {str(e)}")
            continue
    return SimpleNamespace(**params_dict)

@jit
# @profile
def NRMSE(x,y):
    if np.all(y == 0) and np.all(x == 0):
        return 0.0
    elif np.all(y == 0):
        return np.inf
    else:
        return np.sqrt( np.sum( (x-y)**2 ) / np.sum( y**2 ) )

                       
@jit
# @profile
def SE(x,y):
    return np.sum( (x-y)**2 )

@jit
def MSE(x,y):
    return np.mean( (x-y)**2 )

@jit
def quantile_loss(x,y,q):
    error = y - x
    # (q-1) is used in order to make the "negative" error term into a positive term
    loss = np.maximum(q*error , (q - 1) * error)
    return np.sum(loss)
    
def log_link(y):
    # new implementation to simply add 1 to prevent taking the log of 0
    return np.log(y+1)

def log_link_old(y,swap_val):
    # this old implementation swaps out values of 0 with swap_val
    y_train = y.copy()
    y_train[y_train == 0] = swap_val # replace values that are 0 with swap_val
    y_train = np.log(y_train)        # take the log
    
    return y_train
    
def logit_link(y, swap_val = 0.03, ratio = 1):
    """
    Function that transforms data and "links" it using the logit function.
    
    Bounds the linked function between 0 and 1.
    
    10/28/2022 JPham: edited to only output a single logit_link rather than a list of logit_links

    Parameters
    ----------
    y : 1-D array
        The original data that the logit-link is performed on.
    swap_val : Float, optional
        The value used to replace any instances of 0. Should be a positive number close to 0. The default is 0.03.
    ratio : Float, optional
        The fraction of the max value of y to normalize the logit-link output to. 
        
        For example, the output will be normalized to ratio*max(y). 
        
        If ratio < 1, then values > ratio*max(y) get mapped to 0.9999. The default is 1.

    Returns
    -------
    y_linked : 1-D array
        Array containing the logit-linked version of y.
        
    norm_factor : float
        Number used to normalize the data to.

    """

    norm_factor = ratio * np.max(y)
    y_norm = y/norm_factor
    if ratio <= 1: # need to threshold values if ratio is less than one
        y_norm[y_norm >= 1] = 0.9999 # threshold to a value close to one 
    y_norm[y_norm == 0] = swap_val    # swap all zero values
    y_linked = np.log(y_norm/(1-y_norm)) # take the logit
            
    return y_linked, norm_factor
        
def get_GWN(data, std_noise = 0.05):
    # Data is used to get the shape and datatype which can be either added or subtracted
    
    noise = np.random.normal(0, std_noise, size=data.shape).astype(data.dtype)
    return noise

def logistic(y):
    return(1/(1+np.exp(-y))) # undo logit with logistic

def link(y, linktype, swap_val = 0.03, ratio = 1):
    """
    Link a given dataset (1D array) by transforming it using log, logit, or identity.
    
    10/28/2022 JPham: edited to only output a single link rather than a list of linked functions
    Parameters
    ----------
    y : 1-D array
        The original data that the link is performed on.
    linktype : str
        String denoting the desired linking function to use.
    swap_val : Float, optional
        The value used to replace any instances of 0. Should be a positive number close to 0. The default is 0.03.

    Returns
    -------
    y_linked : 1-D array
        Array containing the linked version of y.
    norm_factor : float
        Number used to normalize the data to.

    """
    norm_factor = None
    
    if linktype == 'log':
        # y_linked = log_link(y,swap_val)
        y_linked = log_link(y)
        
    elif linktype == 'logit':
        y_linked, norm_factor = logit_link(y, swap_val, ratio)
        
    elif linktype == 'identity':
        y_linked = y
        
    else:
        raise ValueError('Invalid link function type')
    
    return y_linked, norm_factor

# @profile
def unlink(estimates, linktype, norm_factors = []):
    
    if linktype == 'log':
        estimates_unlinked = []
        for i in range(len(estimates)):
            # subtract 1 because I added 1 in log_link()
            estimates_unlinked.append(np.exp(estimates[i])-1)
        
        
    elif linktype == 'identity':
        estimates_unlinked = np.array(estimates[0])
        estimates_unlinked = [estimates_unlinked]
        
    # this case is for sweeping over multiple normalization factors
    elif linktype == 'logit':
        estimates_unlinked = []
        for i in range(len(estimates)):
            estimates_unlinked.append(logistic(estimates[i]))
            estimates_unlinked[-1] = norm_factors[i]*estimates_unlinked[-1]
        
    else:
        raise ValueError('Invalid link function type')
    
    return estimates_unlinked

def ridge_estimate(x,y,alpha):
    # model = Ridge(alpha = alpha)
    model = Ridge(alpha = alpha, solver = 'lsqr', tol=0.0001)
    model.fit(x,y)
    return model.coef_

@jit(nopython=True)
def linalg_estimate(x,y):
    # weights = np.linalg.lstsq(x, y, rcond=None)[0]
    weights = np.linalg.lstsq(x, y)[0] # remove rcond to get Numba to work
    return weights

def find_closest_index(array, value):
    # debugging function to try and find certain fitnesses that the PSO script is reporting
    # Calculate the absolute difference between each element and the specified value
    differences = np.abs(array - value)
    
    # Find the index of the smallest difference
    index = np.argmin(differences)
    
    return index

def find_closest_index_2d(array, value):
    # Calculate the absolute difference between each element and the specified value
    differences = np.abs(array - value)
    
    # Find the index of the smallest difference
    index_flat = np.argmin(differences)
    
    # Convert the flattened index to a 2D index
    index_2d = np.unravel_index(index_flat, array.shape)
    
    return index_2d

def sliding_window(signal, window_size, operation=np.mean):
    """
    Apply a sliding time window to a signal and return the transformed signal.
    
    Parameters:
    - signal (numpy.ndarray): Input signal.
    - window_size (int): Size of the sliding window (must be odd for symmetry).
    - operation (function): Function to apply within each window (e.g., np.mean, np.median).
    
    Returns:
    - numpy.ndarray: Transformed signal with the same length as the input.
    """
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd for symmetric windowing.")
    if window_size < 1:
        raise ValueError("window_size must be at least 1.")
    
    # Half-window for padding
    half_window = window_size // 2
    
    # Pad the signal at the edges to handle boundary conditions
    padded_signal = np.pad(signal, (half_window, half_window), mode='edge')
    
    # Apply the sliding window operation
    output = np.array([
        operation(padded_signal[i:i + window_size])
        for i in range(len(signal))
    ])
    
    return output

def gaussian_density(t, spike_hist, w, n):
    """
    Convolves spike histogram with Gaussian kernel using FFT convolution,
    returning result with same size as input.
    
    Args:
        t: Uniformly spaced time vector (1D array)
        spike_hist: Spike counts/density (1D array)
        w: Kernel bandwidth (standard deviation)
        n: number of trials/neurons (used to divide at the end)
    
    Returns:
        Convolved density estimate (same size as input)
    """
    
    if n == 0: n = 1
    
    # Validate uniform spacing
    dt = t[1] - t[0]
    if not np.allclose(np.diff(t), dt):
        raise ValueError("Time vector must be uniformly spaced")

    # Create Gaussian kernel
    n_sigma = 4  # Kernel coverage in standard deviations
    s_max = n_sigma * w
    s_vals = np.arange(-s_max, s_max + dt/2, dt)
    
    # Ensure odd-length symmetric kernel
    if len(s_vals) % 2 == 0:
        s_vals = s_vals[:-1]
        
    # Gaussian kernel (Eq. 3)
    kernel = (1/(np.sqrt(2*np.pi)*w)) * np.exp(-s_vals**2/(2*w**2))
    kernel *= dt  # Normalization for density scaling

    # FFT-based convolution with full output
    full_conv = signal.fftconvolve(spike_hist, kernel, mode='full')*1e3/n # Multiply by 1000 to convert to Hz (because time is in msec, not seconds)
    
    # Calculate truncation indices to maintain original size
    conv_len = len(full_conv)
    target_len = len(spike_hist)
    start_idx = (conv_len - target_len) // 2
    
    # Slice central portion matching input length
    return full_conv[start_idx:start_idx + target_len]