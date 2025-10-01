# Implements different basis functions

import numpy as np
import pywt
from math import factorial
from scipy import linalg, signal
from scipy.interpolate import interp1d
from numba import jit
from itertools import combinations_with_replacement as cwr
import gc

'''
Create general basis function
'''
def createBasisSet(basistype,params,order_k, cross = 1):
    order_b = params[0]
    basis_set = {}
    
    if basistype == 'Laguerre':
        basis_set[1] = Laguerre(*params)
        flag = 't'
    elif basistype == 'Coiflet':
        basis_set[1] = Coiflet(*params)
        flag = 't'
    elif basistype == 'Shannon':
        basis_set[1] = Shannon(*params)
        flag = 't'
    elif basistype == 'AR':
        basis_set[1] = createAutoregression(*params)
        flag = 't'
    elif basistype == 'RaisedCosine':
        basis_set[1] = RaisedCosine(*params)
        flag = 't'
    elif basistype == 'Chebyshev':
        basis_set[1] = Chebyshev(*params)
        flag = 's'
    elif basistype == 'Legendre':
        basis_set[1] = Legendre(*params)
        flag = 's'
    elif basistype == 'Hermite':
        basis_set[1] = Hermite(*params)
        flag = 's'
    else:
        raise ValueError("Incompatible basistype")
    
    # if basistype != 'AR':
    
    # Need to add the identity term
    if flag == 't':
        # Put the one at the beginning for time (causal)
        identity = np.zeros(len(basis_set[1][0]))
        identity[0] = 1
    
    elif flag == 's':
        # Put the one in the middle for space (non-causal)
        identity = np.zeros(len(basis_set[1][0]))
        identity[len(basis_set[1][0])//2] = 1
    
    if basistype != 'AR':
        basis_set[1] = np.vstack([identity,basis_set[1]])

    # Jpham: systematically multiplying basis functions together with "combinations_with_replacement"
    if (order_k >= 2 and flag == 't' and cross) or (order_k >= 2 and flag == 's'):
        for temp_order in np.arange(2,order_k+1): # loops through all kernel orders (2nd power, 3rd power, etc)
            temp_basis = []
            for base_combo in cwr(basis_set[1][1:,:],temp_order): # Loops through all element combinations that need to be multiplied together
                temp_product = np.ones(len(basis_set[1][0]))
                for base in base_combo: # Loop through each basis in the chosen combination and multiply them together
                    temp_product *= base
                
                temp_basis.append(temp_product)
                
            basis_set[temp_order] = np.array(temp_basis)
            
    # In this case, we exclude any cross terms and only consider raising the power of a basis to itself
    # The reasoning is because the basis functions are orthogonal, so any cross products will be approx. a flat zero line
    elif (not cross) and (order_k >= 2) and flag == 't':
    
        for temp_order in np.arange(2,order_k+1): # loops through all kernel orders (2nd power, 3rd power, etc)
            temp_basis = []
            for i in range(basis_set[1].shape[0] - 1): # Loops through all first order bases
                temp_basis.append(np.power(basis_set[1][i+1,:],temp_order)) # raise the basis to the power
                
            basis_set[temp_order] = np.array(temp_basis)
                    
    return basis_set



def createDelayedSet(basistype,params,delay,M):
    basis_set = {}
    if basistype == 'DelayedLaguerre':
        for dd in range(delay+1):
            basis_set[dd] = {}
            basis_set[dd][1] = DelayedLaguerre(params[dd*3],params[dd*3+1],dd,M)
    else:
        raise ValueError("Incompatible basistype")
    
    # Need to add the identity term
    # Put the one at the beginning for time (causal)
    for dd in range(delay+1):
        order_k = params[dd*3+2]
        identity = np.zeros(len(basis_set[dd][1][0]))
        identity[dd] = 1
        basis_set[dd][1] = np.vstack([identity,basis_set[dd][1]])
        
        if order_k >= 2:
            basis_2 = []
            for ii in range(1,len(basis_set[dd][1])):
                for jj in range(ii,len(basis_set[dd][1])):
                    basis_2.append(basis_set[dd][1][ii]*basis_set[dd][1][jj])
            
            basis_set[dd][2] = np.array(basis_2)
        
        if order_k >= 3:
            basis_3 = []
            for ii in range(1,len(basis_set[dd][1])):
                for jj in range(ii,len(basis_set[dd][1])):
                    for kk in range(jj,len(basis_set[dd][1])):
                        basis_3.append(basis_set[dd][1][ii]*basis_set[dd][1][jj]*basis_set[dd][1][kk])
            
            basis_set[dd][3] = np.array(basis_3)
    
    return basis_set

def createAutoregression(num_AR_lags, num_AR_delays, M):
    # num_AR_lags is the number of learnabled weights in the kernel
    # num_AR_delays is how many of the first timesteps of the kernel are padded as zeros
    
    matrix = np.zeros((num_AR_lags, M))
    np.fill_diagonal(matrix, 1)
    matrix = matrix[num_AR_delays:,:]
    
    basis_set = matrix
    
    return basis_set

# def createAutoregression(order):
#     basis_set = {}
#     basis_set[1] = np.eye(order,order)
#     return basis_set

'''
Laguerre basis function
'''
def nCr(n,r):
    f_n = factorial(n)
    f_r = factorial(r)
    f_nr = factorial(n-r)
    return f_n/(f_r*f_nr)

def nCr_repetition(n,r):
    return factorial(n+r-1) / factorial(r) / factorial(n-1)

def Laguerre(order, alpha, M, orth=1):
    basis = np.zeros((order,M))
    for j in range(1,order+1):
        for tau in range(1,M+1):        
            k_sum = 0.0
            if tau < j:
                coeff = ((-1)**j) * (alpha**(0.5*(j-tau))) * ((1-alpha)**0.5)    
                for k in range(tau+1):
                    k_sum += ((-1)**k)*nCr(tau,k)*nCr(j,k)*(alpha**(tau-k))*((1-alpha)**k)
                
                basis[j-1][tau-1] = coeff*k_sum            
                
            elif tau >= j:
                coeff = ((-1)**j)*(alpha**(0.5*(tau-j)))*((1-alpha)**0.5)
                for k in range(j+1):
                    k_sum += ((-1)**k)*nCr(tau,k)*nCr(j,k)*(alpha**(j-k))*((1-alpha)**k)
                
                basis[j-1][tau-1] = coeff*k_sum
    
    if orth:
        basis_orth = linalg.orth(basis.T).T
        return basis_orth
    else:
        return basis

def Coiflet(order, a, M, level = 2):

    # Initialize bases
    basis = np.zeros((order,M))
    
    for temp_order in range(order):
        # Obtain coiflet wavelet
        coiflet, _, _ = pywt.Wavelet('coif%i' %(temp_order + 1)).wavefun(level=level)
        coiflet = coiflet/2 # Divide by 2 to orthoNORMALIZE the basis
        
        # pad or truncate to length M
        if len(coiflet) < M:
            # pad with zeros if the length is less than M
            coiflet = np.pad(coiflet, (0, M - len(coiflet)))
        else:
            # else, truncate
            coiflet = coiflet[:M]
            
        # Compress or stretch by "a"
        if a != 1:
            coiflet = stretch_vector(coiflet,a)
            
        basis[temp_order,:] = coiflet
        
    return basis

def Shannon(pmax, qmax, M, nump = 5, numq = 5, level = 10):

    # p = Bandwidth
    # q = Center Frequency    
    
    basis = [] # List that will hold all shannon basis functions
    plist = np.linspace(1,pmax,nump)
    qlist = np.linspace(1,qmax,numq)

    for p in plist:
        for q in qlist:

            shannon_name = 'shan{%.6f}-{%.6f}' %(p,q)
            wavelet = pywt.ContinuousWavelet(shannon_name)
            shannon, _ = wavelet.wavefun(level = level)
            
            # Truncate the wavelet for right half only. Also only take the half
            center_index = len(shannon) // 2
            shannon = np.real(shannon[center_index:])
            
            # pad or truncate to length M
            if len(shannon) < M:
                # pad with zeros if the length is less than M
                shannon = np.pad(shannon, (0, M - len(shannon)))
            else:
                # else, truncate
                shannon = shannon[:M]
                
            basis.append(shannon)
            
    basis = np.array(basis)
    
    return basis
    

def DelayedLaguerre(order, alpha, delay, M, orth=1):
    basis = np.zeros((order,M+delay))
    for j in range(1,order+1):
        for tau in range(1,M+1):
            k_sum = 0.0
            if tau < j:
                coeff = ((-1)**j) * (alpha**(0.5*(j-tau))) * ((1-alpha)**0.5)
                for k in range(tau+1):
                    k_sum += ((-1)**k)*nCr(tau,k)*nCr(j,k)*(alpha**(tau-k))*((1-alpha)**k)
                
                basis[j-1][tau-1+delay] = coeff*k_sum
            
            elif tau >= j:
                coeff = ((-1)**j)*(alpha**(0.5*(tau-j)))*((1-alpha)**0.5)
                for k in range(j+1):
                    k_sum += ((-1)**k)*nCr(tau,k)*nCr(j,k)*(alpha**(j-k))*((1-alpha)**k)
                
                basis[j-1][tau-1+delay] = coeff*k_sum
    
    if orth:
        basis_orth = linalg.orth(basis.T).T
        return basis_orth
    else:
        return basis

'''
Raised cosine basis function
'''
# Define nonlinear time axis stretching function and its inverse
def nlin(x):
    return np.log(x+1e-20)

def invnl(x):
    return np.exp(x)-1e-20

# Function for single raised cosine basis function
def ff(x,c,dc):
    aa = (x-c)*np.pi/dc/2
    aa[aa>np.pi] = np.pi
    aa[aa<-np.pi] = -np.pi
    return (np.cos(aa) + 1)/2

# nh - number of basis vectors
# endpoints - [tstart,tstop] temporal position of center of 1st and last cosine basis vectors
# b - offset for nonlinear stretching of x axis: y = log(x+b) (larger b -> more nearly linear)
# dt - time bin size
# zflag - flag that (if set to 1) sets first basis vector to 1 for all time points prior to 
# the first peak (useful basis for refractory effects in GLM)
def RaisedCosine(nh,endpoints,b,dt,zflag=0,orth=1):
    # first and last endpoints in stretched time coordinates
    yendpoints = nlin(endpoints+b)
    # spacing between raised cosine peaks
    dctr = np.diff(yendpoints)/(nh-1)
    # centers for cosine basis vectors
    ctrs = np.arange(yendpoints[0],yendpoints[1]+dctr,dctr)
    # maximum time bin (where last basis vector stops)
    maxt = invnl(yendpoints[1]+3*dctr)-b
    # Round down to nearest dt
    maxt -= maxt%dt
    # time grid
    ttgrid = np.arange(0,maxt+dt,dt)
    # number of time points in basis
    nt = len(ttgrid)
    # vector of raised cosine centers
    B_ctrs = invnl(ctrs)
    
    # Make the basis
    tt,cc = np.meshgrid(nlin(ttgrid+b),ctrs)
    
    basis = ff(tt,cc,dctr)
    
    # If necessary set the first basis vector to 1 before first peak
    if zflag:
        idx = ttgrid <= endpoints[0]    # indices to set to 1
        basis[0,idx] = 1  # set first basis vector to constant before peak
    
    # Compute orthogonalized basis
    if orth:
        basis_orth = linalg.orth(basis.T).T
        return basis_orth
    else:
        return basis

'''
Chebyshev Polynomial - recursively constructed (recurrence relation) | Wolfram Alpha
'''
def Chebyshev(n,X,gauss=0,orth=1):
    output = np.zeros((n,)+np.shape(X))
    output[0] = X
    if n > 1:
        Pnm1 = np.ones(np.shape(X))
        Pn = X
        for nn in range(1,n):
            Pnp1 = 2*X*Pn - Pnm1
            output[nn] = Pnp1
            Pnm1 = Pn
            Pn = Pnp1
    
    if gauss:
        for ii in range(n):
            output[ii] *= Gauss(X,0.3)
    
    # Need to make basis set symmetric
    basis = []
    for ii in range(n):
        basis.append(output[ii])
        if ii%2 == 0:
            if np.abs(output[ii]-output[ii][::-1]).sum() > 1e-3: 
                basis.append(output[ii][::-1])
    
    basis = np.array(basis)
    
    if orth:
        basis_orth = linalg.orth(basis.T).T
        return basis_orth
    else:
        return basis

'''
Legendre Polynomial - recursively constructed (recurrence relation) | Wolfram Alpha
'''
def Legendre(n,X,gauss=0,orth=1):
    output = np.zeros((n,)+np.shape(X))
    output[0] = X
    if n > 1:
        Pnm1 = np.ones(np.shape(X))
        Pn = X
        for nn in range(1,n):
            Pnp1 = ((2*nn+1)*X*Pn - nn*Pnm1) / (nn+1)
            output[nn] = Pnp1
            Pnm1 = Pn
            Pn = Pnp1
    
    if gauss:
        for ii in range(n):
            output[ii] *= Gauss(X,0.3)
    
    # Need to make basis set symmetric
    basis = []
    for ii in range(n):
        basis.append(output[ii])
        if ii%2 == 0:
            if np.abs(output[ii]-output[ii][::-1]).sum() > 1e-3: 
                basis.append(output[ii][::-1])
    
    basis = np.array(basis)
    
    if orth:
        basis_orth = linalg.orth(basis.T).T
        return basis_orth
    else:
        return basis

'''
Hermite Polynomial - recursively constructed (recurrence relation) | Wolfram Alpha
'''
def Hermite(n,X,gauss=0,orth=1):
    output = np.zeros((n,)+np.shape(X))
    output[0] = 2*X
    if n > 1:
        Pnm1 = np.ones(np.shape(X))
        Pn = 2*X
        for nn in range(1,n):
            Pnp1 = 2*X*Pn - 2*nn*Pnm1
            output[nn] = Pnp1
            Pnm1 = Pn
            Pn = Pnp1
    
    if gauss:
        for ii in range(n):
            output[ii] *= Gauss(X,0.3)
    
    # Need to make basis set symmetric
    basis = []
    for ii in range(n):
        basis.append(output[ii])
        if ii%2 == 0:
            if np.abs(output[ii]-output[ii][::-1]).sum() > 1e-3: 
                basis.append(output[ii][::-1])
    
    basis = np.array(basis)
    
    if orth:
        basis_orth = linalg.orth(basis.T).T
        return basis_orth
    else:
        return basis

'''
Gaussian
'''
def Gauss(x,sigma):
    return np.exp(-0.5*(x/sigma)**2)/(sigma*np.sqrt(2*np.pi))

def stretch_vector(vector, a = 1):
    """
    Stretches or compresses a time series vector by a factor of a.
    
    Parameters:
    vector (array-like): The input time series data.
    b (float): Scaling factor. a > 1 stretches the data; a < 1 compresses the data.
    
    Returns:
    numpy.ndarray: The time-scaled vector with the same length as the original.
    """
    
    # Original time indices
    original_len = len(vector)
    original_time = np.linspace(0, 1, original_len)

    # New time indices for scaling
    scaled_time = np.linspace(0, 1, int(original_len * a))

    # Interpolate the data at scaled time points
    interp_func = interp1d(original_time, vector, kind='linear', fill_value="extrapolate")
    new_vector = interp_func(scaled_time)
    
    # Ensure that the returned vector has the same length as the new vector
    if len(new_vector) < original_len:
        # pad with zeros if the length is less than the original vector
        new_vector = np.pad(new_vector, (0, original_len - len(new_vector)))
    else:
        new_vector = new_vector[:original_len]
    
    return new_vector

'''
Create Design Tensor (Jpham, copied from Gene's main code')
'''
@jit
def design_tensor(num_input,x,xbin,ybin,basis_t,basis_s_y,basis_s_x,idx_split,idx_s_y,idx_s_x,idx_b_y,idx_b_x):
    
    design_size = np.int64(0)
    for nn in range(num_input):
        size_t = 0
        for ii in range(len(basis_t[nn])):
            size_t += len(basis_t[nn][ii+1])
        
        if nn < 2:
            size_s_y = 0
            for ii in range(len(basis_s_y[nn])):
                size_s_y += len(basis_s_y[nn][ii+1])
            
            size_s_x = 0
            for ii in range(len(basis_s_x[nn])):
                size_s_x += len(basis_s_x[nn][ii+1])
            
            design_size += size_t*size_s_y*size_s_x
        
        else:
            design_size += size_t

    X_train = np.zeros((idx_split, design_size+1))
    ind_t = 0
    X_train[:,ind_t] = 1
    ind_t += 1
    for nn in range(num_input):
        if nn < 2:
            for t_k in range(1,len(basis_t[nn])+1):
                for t_b in range(len(basis_t[nn][t_k])):
                    tmp_t = np.zeros((len(idx_s_y[nn]), len(idx_s_x[nn]), idx_split))
                    for sy in range(len(idx_s_y[nn])):
                        for sx in range(len(idx_s_x[nn])):
                            # Jpham: I believe this convolves the input spike times with the temporal basis functions and adds it to the design matrix
                            tmp_t[sy][sx] += signal.fftconvolve(x[idx_s_y[nn][sy], idx_s_x[nn][sx], :idx_split, nn], basis_t[nn][t_k][t_b], mode='full')[:idx_split]
                    
                    for ky in range(1,len(basis_s_y[nn])+1):
                        for by in range(len(basis_s_y[nn][ky])):
                            for kx in range(1,len(basis_s_x[nn])+1):
                                for bx in range(len(basis_s_x[nn][kx])):
                                    tmp_st = tmp_t.copy()
                                    for tt in range(idx_split):
                                        tmp_st[:,:,tt] *= np.outer(basis_s_y[nn][ky][by][idx_b_y[nn]], basis_s_x[nn][kx][bx][idx_b_x[nn]])
                                    
                                    for sy in range(len(idx_s_y[nn])):
                                        for sx in range(len(idx_s_x[nn])):
                                            X_train[:,ind_t] += tmp_st[sy][sx]
                                    
                                    ind_t += 1
            
            # del tmp_t,tmp_st
            gc.collect()
        
        else:
            for t_k in range(1,len(basis_t[nn])+1):
                for t_b in range(len(basis_t[nn][t_k])):
                    X_train[:,ind_t] = signal.fftconvolve(x[ybin, xbin, :idx_split, 1], basis_t[nn][t_k][t_b], mode='full')[:idx_split]
                    ind_t += 1
                    
    return X_train

'''
Create general basis function (LEGACY CODE)
'''
def createBasisSet_old(basistype,params,order_k):
    order_b = params[0]
    basis_set = {}
    
    if basistype == 'Laguerre':
        basis_set[1] = Laguerre(*params)
        flag = 't'
    elif basistype == 'RaisedCosine':
        basis_set[1] = RaisedCosine(*params)
        flag = 't'
    elif basistype == 'Chebyshev':
        basis_set[1] = Chebyshev(*params)
        flag = 's'
    elif basistype == 'Legendre':
        basis_set[1] = Legendre(*params)
        flag = 's'
    elif basistype == 'Hermite':
        basis_set[1] = Hermite(*params)
        flag = 's'
    else:
        raise ValueError("Incompatible basistype")
    
    # Need to add the identity term
    if flag == 't':
        # Put the one at the beginning for time (causal)
        identity = np.zeros(len(basis_set[1][0]))
        identity[0] = 1
    
    elif flag == 's':
        # Put the one in the middle for space (non-causal)
        identity = np.zeros(len(basis_set[1][0]))
        identity[len(basis_set[1][0])//2] = 1
    
    basis_set[1] = np.vstack([identity,basis_set[1]])
    
    if order_k >= 2:
        basis_2 = []
        for ii in range(1,len(basis_set[1])):
            for jj in range(ii,len(basis_set[1])):
                basis_2.append(basis_set[1][ii]*basis_set[1][jj])
        
        basis_set[2] = np.array(basis_2)
    
    if order_k >= 3:
        basis_3 = []
        for ii in range(1,len(basis_set[1])):
            for jj in range(ii,len(basis_set[1])):
                for kk in range(jj,len(basis_set[1])):
                    basis_3.append(basis_set[1][ii]*basis_set[1][jj]*basis_set[1][kk])
        
        basis_set[3] = np.array(basis_3)
    
    if order_k >= 4:
        basis_4 = []
        for ii in range(1,len(basis_set[1])):
            for jj in range(ii,len(basis_set[1])):
                for kk in range(jj,len(basis_set[1])):
                    for mm in range(kk,len(basis_set[1])):
                        basis_4.append(basis_set[1][ii]*basis_set[1][jj]*basis_set[1][kk]*basis_set[1][mm])
        
        basis_set[4] = np.array(basis_4)
    
    return basis_set