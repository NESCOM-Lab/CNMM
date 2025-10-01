# plot_CNMM_PSO_results.py
# Plot the results of a specific CNMM after Optimization (spike density)
# by Duy-Tan Jonathan Pham
# duytanph@usc.edu

from CNMM import CNMM, import_module_from_file, mod2sns
from CNMM_current import CNMM_current
import time
import h5py
from matplotlib import pyplot as plt
import matplotlib.colors as clrs
import pickle
import numpy as np
import os

print("Running plot_CNMM_PSO.py...")

# Directory containing optimized data (from PSO) and parameters
dir_data = './CNMM_PSO_0.50yres_0.20xres_2.0tres_bby13_bbx11_2025-08-08_14-08/'
params_path = dir_data + 'CNMM_params.py'
params = import_module_from_file(params_path)
params = mod2sns(params)
path_fit_data = dir_data + 'CNMM_pso_mpi_results.h5' # Data from PSO file
    

use_saved_weights = 1
log_scale = 1 # flag for plotting fitness levels using log scale
clip_percentile = 95 # the upper bounds of the colormap corresponds to this percentile value, 0 means use the absolute max

    
# Ensure that I am getting correct spatial bin from .h5 file (bb)
with h5py.File(path_fit_data, 'r') as f:
    params.bb = list(f.attrs['bb'])

if params.current_mode:
    print("Current Mode!", flush = True)
    model = CNMM_current(params = params) # new way of using params_module
    # model = GLNMM_current(params_path) # using legacy params path name
else:
    print("Spike Density Mode!", flush = True)
    model = CNMM(params = params) # new way of using params_module
    # model = GLNMM(params_path) # using legacy params path name


evol_data, params_best_list, best_metaparams = model.analyze_PSO(path_fit_data)
metaparams_dict  =  best_metaparams
    
# Print which neural mass is being used
bby, bbx = model.bb
print("bby = %i out of %i | Septo-temporal position = %0.2f mm [%0.2fmm, %0.2fmm]" %(bby, model.ybin, model.y_centers[bby], model.ystart, model.ystop))
print("bbx = %i out of %i | Transverse position = %0.2f mm [%0.2fmm, %0.2fmm]" %(bbx, model.xbin, model.x_centers[bbx], model.xstart, model.xstop))
    

print("Number of CA3 PCs contained in this neural mass = %i" %(model.nrn_count_all[bby,bbx,2]))

print("Link type = %s" %(model.linktype))

# Print the bandwidths for the EC, DG, CA3 kernels!
print("EC, DG, CA3 kernel bandwidths = ", model.w_gauss, " ms")

print('Creating Basis functions...')
model.create_basis_funcs(metaparams_dict, cross = params.cross)
t_dt0 = time.time()

# See if weights.pickle exists and load it
if use_saved_weights:
    try: 
        model.load_weights(dir_data)
        model.get_design_size()
        print("Loaded weights.pickle!")
        
    # Otherwise, calculate it yourself
    except FileNotFoundError: 
        print("weights.pickle not found... Calculating manually...")
        print("Creating Design Tensor...")
        model.create_design_tensor()
        print('Time for design tensor = %0.2f minutes' %((time.time() - t_dt0)/60))
        
        t_w0 = time.time()
        print("Estimating weights...")
        model.estimate_weights()
        print('Time for estimating weights = %0.2f minutes' %((time.time() - t_w0)/60))
        
        model.train_estimate()
        
        if params.recalc_fb_weights:
            model.reestimate_fb_weights()
            
            model.update_fb_weights()
        
else:
    print("Creating Design Tensor...")
    model.create_design_tensor()
    print('Time for design tensor = %0.2f minutes' %((time.time() - t_dt0)/60))
    
    t_w0 = time.time()
    print("Estimating weights...")
    model.estimate_weights()
    print('Time for estimating weights = %0.2f minutes' %((time.time() - t_w0)/60))
    
    model.train_estimate()
    
    if params.recalc_fb_weights:
        model.reestimate_fb_weights()
        
        model.update_fb_weights()

t_val0 = time.time()
print("Validating...")
estimate_unstand, estimate_stand, fitness, r_value, kernel_ests = model.validate(show_kernel = True)
print("Fitness = %f" %(fitness))
print('Time for validating = %0.2f minutes' %((time.time() - t_val0)/60))

# Print information on design sizes:
for nn in range(model.num_input):
    print("Number of %s basis functions: %i" %(model.kernel_labels[nn], model.design_sizes[nn]))
print("Total number of basis functions: %i" %(model.design_size) )

model.plot_estimate(show_loss = False, xlim = [2800,3800], figsize = (10,6))

model.plot_scatter()

model.plot_exploration(log_scale = log_scale, clip_percentile = clip_percentile, figsize = (7,7))

model.plot_fitness_evolution(log_scale = log_scale)

best_r_vals = model.plot_r_values()

model.plot_kernels()

model.plot_kernel_outputs()