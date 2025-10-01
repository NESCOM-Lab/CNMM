# CNMM_params.py
# Defines the parameters of the CNMM
# by Duy-Tan Jonathan Pham
# duytanph@usc.edu

import numpy as np


layers_current = ["CA3 lm lec","CA3 lm mec","CA3 luc","CA3 ori dist","CA3 ori prox",
                  "CA3 rad","CA3 soma"] # Used when executing GLNMM_PSO_multi.py and current_mode = 1
dir_data = ''

data_fname = 'data_inputoutputdata_multi-res_gridfields_0-80cm_noise_50Hzmax.h5'

scale = 10 # scale of data (for naming purposes). E.g., 10 means 1/10th scale
orth = 0   # flag for orthogonalization of Chebyshev basis functions
gauss = 0  # flag for Gaussian normalization in use of Chebyshev basis functions
M = 500    # memory window for convolution
linktype = 'identity' # choices are 'log', 'logit', and 'identity'
swap_val = 0.03     # when using log or logit link, values of 0 are swapped with this value
stand = 1 # flag for standardizing signals to their respective means and standard deviations
logit_ratio = 1
kernel_labels = ['EC','DG','coup','fb']
num_input = len(kernel_labels)
current_mode = 0 # Flag to use current mode (estimate current). 0 means estimate spike density
recalc_fb_weights = 1 # Flag to recalculate feedback weights during training using estimate feedback instead of true feedback
coup_current = 0 # Flag to use current in coupling calculation. 0 means use spike density. 1 means use current
cross = 0 # Flag to cross multiply basis functions of different basis orders. If 0, will only multiply bases with itself (no cross terms)
noise_frac = 0 # Fraction of the standard deviation of the output data that will be added as Gaussian White Noise
smooth_flags = [1, 1, 1] # flags for using gaussian smoothing on densities [EC, DG, CA3/feedback/coupling]
w_gauss = [100, 10, 10] # ms, the width of the gaussian smoothing kernels [EC, DG, CA3/feedback/coupling]
clamp_fit_val = 1e30 # if fitness value is greater than this value (or inf or NaN), then clamp it to this value

# Define which type of basis functions to use in space and time
# btype_t choices: 'Laguerre', 'Coiflet', 'Shannon'
btype_s = 'Chebyshev'
btype_t = 'Laguerre'

""" STATIC METAPARAMETERS """
# Index mappings = [EC,DG,Coupling,Feedback]

# Define which kernels (inputs) will actually be used
kernels_used = [1,1,1,1]

btype_fb_t = 'AR'
    # if set to 'AR' (AutoRegressive), the GLNMM will use a "free weighted" autoregressive kernel with
    # number of lags determined by "num_AR_lags"
    # Choice so far is only 'AR'. Any other string will be ignored and btype_t will be used for feedback kernels 
    
num_AR_lags = 100
    # Number of lags included in the autoregressive kernel. Only works if btype_fb_t = 'AR'
    
# num_AR_delays = 2 # DEPRECATED, SEE THE METAPARAMETER _num_delays
    # Number of initial zero paddings in the AR kernel. Only works if btype_fb_t = 'AR'

# Define which kernels contain spatial components as a boolean list
s_contained = [0,0,1,0]

# Define which kernels will split the alpha parameter space evenly
    # 1 means it will be split, 0 means all alphas will have their boundaries span the full range
split_alpha = [0,0,0,0]

# Spatial Kernel orders (What power are the basis functions taken up to?)
# A value of 0 means the basis function does not exist in that spatial dimension
order_y_ks = [1,2,2,0]
order_x_ks = [1,2,2,0]

# Spatial Basis orders (What order of the basis functions taken up to?)
order_y_bs = [2,2,2,0] 
order_x_bs = [2,2,2,0] 

# Temporal Kernel and Basis Orders
num_alphas = [1,1,1,1] # number of different alphas per kernel| 
order_t_ks = [[5],[5],[3],[5]] # each entry should be a list, where each list has a length equal to num_alphas of corresponding index
order_t_bs = [[8],[8],[3],[8]]


# if using any Wavelet temporal basis function, define the level (higher level -> better temporal resolution)
wavelet_level = 10

# If using Shannon temporal basis, use these parameters:
if btype_t == "Shannon":
    pmax = 3
    nump = 3
    numq = 4
    

float_size = np.float32
    # determines if float64, float32, or float16 is used in the design tensor and weight estimation
    # choices are np.float64, np.float32, and np.float16
	
tstart_train = 100
tstop_train = 40000
	# ms, defines at which time point to partition the training set


bin_mode = 'custom'
	# string that flags if the bin to optimize to should be the center, or if it should be a specific bin
	# "custom"
	# "center"
	
bb = [10,8]
	# if bin_mode = "custom", then use the spatial bin defined by this parameter
	# bb = [bb_y,bb_x]

inertia = 0.25
	# PSO parameter that determines weight on going on the same direction from previous step
	# default = 0.5
	
cognitive_rate = 2.0
	# PSO parameter that determines the weight on going in the same direction as the particle's personal best fitness
	# default = 2.1
	
social_rate = 1.0
	# PSO parameter that determines the weight on going in the same direction as the neighborhood's best fitness
	# default = 2.1

lambda_ridge = 10
	# weight for penalizing coefficients in RIDGE regression
    

res = "0.50,0.20,2.0"
	# string that defines the yres,xres,tres of the dataset to optimize to
	# This assumes that fname = data_inputoutputdata_multi-res_EC-DG-CA3-40000ms.h5
	# This string will ensure that the correct dataset is used (corresponding to the ST-resolution)

split = 0.8
	# fractional split of data between training and validation
	# value = 0 means all data is used for training and validation
	# E.g., value of 0.8 means 80% of data used for training, and 20% used for validation

thresh = 0
	# flag for thresholding identity at 0 (no negative numbers)
	# value of 0 - no thresholding
	# value of 1 - thresholding
	
round_flag = 0
	# flag for rounding output to integers

dummy_mode = 0
	# flag for dummy optimization and plotting
	# value of 0 - optimization will use dummy data when estimating weights using lstsq
	# value of 1 - optimization will use original data when estimating weights, but then use dummy data for calculating NRMSE

coef_estimator = 'ridge'
	# determines which algorithm to use for weight estimation
	# choices are:
		# "lstsq" - least squares estimation (default)
		# "ridge" - Ridge Regression (must provide an alpha value aka lambda_ridge)

fit_func = 'mse'
	# which objective function to use for fitness
	# Choices are:
		# "nrmse" (default)
		# "se"  squared error
        # "mse" mean squared error
		# "r"   for correlation coefficient
		# "quantile" for quantile loss (must define a value of q)
		
q  = 0.75
	# quantile value for quantile loss, must range from (0,1) (not inclusive)
	# q > 0.5 will bias penalties on undershooting
	# q < 0.5 will bias penalties on overshooting
	# q of 0.5 is effectively the same as the residual (y-y_hat)

# population = 140 
	# population of particles (must match cpus-per-task)
	# DEPRECATED, CAN JUST MAKE THE NMM MPI script based on comm.Get_size()
	
maxtime_term = [2,0,0]
	# Maximum time of simulation until termination [Hours, Minutes, Seconds] 
	
maxgen_term = 2
	# Maximum generations to evaluate until termination
	
terminator = 'time_termination'
	# decides which type of termination to us
	# Choices are: 
	#  "generation_termination"
	#  "time_termination"
	
topology = 'ring'
	# determines the type of topology for the PSO "neighborhood"
	# 'star' means ALL particles are part of the same neighborhood (default)
	# 'ring' means the particles within a certain distance are part of the same neighborhood
		# distance is defined by 'neighborhood_size'
	
neighborhood_frac = 0.1
	# defines the size of the ring topology neighboorhood as a % fraction of the total number of particles
	
outputfile='data_estimate_error.h5'

"""GL-NMM CURRENT PARAMETERS"""
dir_current = '../LSM-NMM_data/Network_1x_gridfields_centered_partialnoise_50Hzmax_gridsfixed/'
layer_current = "CA3 soma"
    # Choices are:
        # "CA3 lm lec"
        # "CA3 lm mec"
        # "CA3 luc"
        # "CA3 ori dist"
        # "CA3 ori prox"
        # "CA3 rad"
        # "CA3 soma"

""" PRE-PROCESSING OF PARAMETERS """
# Extract the yres, xres, and tres parameters from the res string
res_components = res.split(',')

yres = float(res_components[0])

xres = float(res_components[1])

tres = float(res_components[2])

# Calculate number of learnable metaparameters automatically
num_lmparams = 0
for nn in range(len(kernel_labels)):
    
    if kernels_used[nn]:
    
        # add 2 params for each space containing kernel
        if s_contained[nn]: num_lmparams += 2
        
        # add appropriate number of alphas
        num_lmparams += num_alphas[nn]
    
# set up metaparameters having to do with order into a dictionary and also the labels of all of the learnable meta parameters
orders = {}
metaparam_labels = {'all':[]}
for i in range(num_input):
    
    assert num_alphas[i] == len(order_t_ks[i]), "The number of alphas designated in the parameter num_alphas must match the length of the tuple given in order_t_ks"
    assert num_alphas[i] == len(order_t_bs[i]), "The number of alphas designated in the parameter num_alphas must match the length of the tuple given in order_t_bs"
    
    if kernels_used[i]:
    
        # Kernel and Basis order
        orders[i] = {}
        orders[i]['order_t_ks'] = order_t_ks[i] # these are lists!
        orders[i]['order_t_bs'] = order_t_bs[i] # these are lists!
        
        if i < 3:
            orders[i]['order_s_k_y'] = order_y_ks[i]
            orders[i]['order_s_k_x'] = order_x_ks[i]
            orders[i]['order_s_b_y'] = order_y_bs[i]
            orders[i]['order_s_b_x'] = order_x_bs[i]
            
        # Labels for learnable metaparameters
        metaparam_labels[i] = []
        if s_contained[i]: metaparam_labels[i].extend([kernel_labels[i]+'_ry', kernel_labels[i]+'_rx']) 
        
        for num_alpha in range(num_alphas[i]):
            if (i == 3) and (btype_fb_t == 'AR'): # case for feedback kernel == 'AR'
                metaparam_labels[i].append(kernel_labels[i] + '_num_delays')
            elif num_alpha == 0: # case for Laguerre feedback kernel
               metaparam_labels[i].append(kernel_labels[i]+'_alpha')
            else:
                metaparam_labels[i].append(kernel_labels[i]+'_alpha%i' %(num_alpha + 1))
               
        metaparam_labels['all'].extend(metaparam_labels[i]) # add to the "full" flattened list of metaparams

## Learnable metaparameters Boundaries for PSO ##
lower = 1e-6
lower_ry = yres
lower_rx = xres
upper_ry = 10 # mm
upper_rx = 4  # mm
lower_num_delays = 0
upper_num_delays = 20

if btype_t == "Coiflet":
    upper_alpha = 3
elif btype_t == "Shannon":
    upper_alpha = 4
else:
    upper_alpha = 0.9999

lower_bounds = []
upper_bounds = []

for i in range(num_input):
    
    if kernels_used[i]:
    
        # add bounds for spatial metaparameters
        if s_contained[i]: 
            lower_bounds.extend([lower_ry, lower_rx])
            upper_bounds.extend([upper_ry,upper_rx])
    
        # add bounds for alpha and also divide up the space depending on the number of alphas as to not overlap
        if split_alpha[i]:
            for num_alpha in range(num_alphas[i]):
                
                if num_alpha == 0: # if it's the first alpha, the lower bound is 1e-6
                    lower_bounds.append(lower)
                else: # otherwise, the lower bound is the previous upper bound!
                    lower_bounds.append(upper_bounds[-1])
                    
                upper_bounds.append((num_alpha+upper_alpha)/num_alphas[i]) 
            
        else:
            
            if (i == 3) and (btype_fb_t == 'AR'): # case for fb kernel == 'AR'
                lower_bounds.append(lower_num_delays)
                upper_bounds.append(upper_num_delays)
            else: # case for fb kernel using Laguerre
                for num_alpha in range(num_alphas[i]):
                    if i == 3: # HARDCODING FOR FEEDBACK KERNEL
                        lower_bounds.append(0.9)
                        upper_bounds.append(upper_alpha)
                    else:   
                        lower_bounds.append(lower)
                        upper_bounds.append(upper_alpha)
            
        
        
        
        
        