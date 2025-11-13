import tensorflow as tf
import numpy as np
from tensorflow.keras import backend as K

# import tensorflow_probability as tfp

def cosineSimilarity(y_true, y_pred):
    norm_true = tf.norm(y_true)
    norm_pred = tf.norm(y_pred)
    norm = norm_true * norm_pred
    return 1 - tf.tensordot(y_true, y_pred,2) / norm


def angleMSE(y_true, y_pred):
    mse = tf.reduce_mean(tf.math.square(y_true-y_pred), axis=-1)
    return  cosineSimilarity(y_true, y_pred) + mse

def mseNorm(y_true, y_pred):
    # mse, but scaled by the true value. Interpreted as % error so that inner predictions penalized as high as outer ones
    se = tf.math.divide(y_true-y_pred, tf.norm(y_true))
    #se = tf.math.multiply(se, tf.divide(1, tf.norm(y_true) )
    se = tf.math.square(se)
    loss = tf.reduce_mean(se, axis=-1)
    return loss

def paddedMSE(y_true, y_pred):
    mask = tf.math.logical_not(tf.math.equal(y_true[:,0], 0)) #if one component of y_true is 0, they all should be
    loss_ = tf.keras.losses.MeanSquaredError(reduction='none')
    loss = loss(y_true, y_pred)
    mask = tf.cast(mask, dtype=loss_.dtype)
    loss_ *= mask

def detectorClassification(outputs, targets):
    loss = {"volume": "categorical_cross_entropy", "layer":"categorical_cross_entropy"}
    return loss

def masked_mse(output, target):
    mask = K.not_equal(target,0)
    mask = K.cast(mask,K.floatx())
    mse = tf.math.square(output - target)
    mse = tf.math.multiply(mse, mask)
    mse_reduced = tf.math.reduce_sum(mse)
    return mse_reduced/K.sum(mask)

def gaussian_nll_loss(y_true, y_pred):
    """
    Gaussian negative-log-liklihood loss
    To be used with NN which predicts means and covariance matrix
    """
    means = tf.cast(y_pred[:,:3], dtype=tf.float32)
    means = tf.reshape(means, (-1,3))
    y_true = tf.reshape(y_true, (-1,3))
    y_true = tf.cast(y_true, dtype=tf.float32)
    variance =  tf.cast(y_pred[:,3:6],dtype=tf.float32)
    covariance =  tf.cast(y_pred[:,6:],dtype=tf.float32)
    batch_shape = tf.shape(means)[0]

    error = y_true - means

    # Build covariance matrix as lower triangluar matrix
    # vec = tf.constant([variance[:,2], covariance[:,2], covariance[:,1], variance[:,0], variance[:,1], covariance[:,0]])

    var11 =   tf.reshape(variance[:,0],[-1, 1])
    var22 =   tf.reshape(variance[:,1],[-1, 1])
    var33 =   tf.reshape(variance[:,2],[-1, 1])
    covar12 = tf.reshape(covariance[:,0],[-1,1])
    covar13 = tf.reshape(covariance[:,1],[-1,1])
    covar23 = tf.reshape(covariance[:,2],[-1,1])

    # Construct rows of the covariance matrix    
    row1 = tf.concat([var11, covar12, covar13], axis=1)  # First row
    row2 = tf.concat([covar12, var22, covar23], axis=1)  # Second row
    row3 = tf.concat([covar13, covar23, var33], axis=1)  # Third row
    cov_matrix = tf.stack([row1, row2, row3], axis=1) # shape = (batch_size, 3,3)

    # # Ensure matrix is positive-semi definite by regularizing the eigenvalues 
    epsilon=1e-6
    # eigenvalues, eigenvectors = tf.linalg.eigh(cov_matrix)
    # positive_eigenvalues = tf.nn.relu(eigenvalues) + epsilon
    # cov_matrix = tf.matmul(eigenvectors, tf.matmul(tf.linalg.diag(positive_eigenvalues), tf.transpose(eigenvectors)))
    
    # add identity to matrix to garauntee it is invertible
    eye = epsilon*tf.eye(3,3,(batch_shape,), dtype=tf.float32)
    cov_matrix = cov_matrix+eye
    
    L1 = tf.math.log(abs(tf.linalg.det(cov_matrix)))

    # Solve with Cholesky decomp
    L = tf.linalg.cholesky(cov_matrix)
    alpha = tf.linalg.cholesky_solve(L, error)
    L2 = tf.reduce_sum(tf.square(alpha), axis=[1, 2])

    # Solve with standard equation
    cov_matrix_inv = tf.linalg.inv(cov_matrix)
    error = tf.expand_dims(error, axis=1)
    L2 = tf.linalg.matmul(cov_matrix_inv, tf.transpose(error, perm=[0,2,1]))
    L2 = tf.linalg.matmul(error, L2)
    return tf.math.reduce_mean(L1+L2)

def gaussian_nll_diagonal_loss(y_true, y_pred):

    """
    Gaussian negative-log-liklihood loss
    To be used with NN which predicts means and variance.
    Assumes covariance terms are 0
    """
    pred_vector = y_pred[:,0:3]
    covar_matrix = y_pred[:,3:] + 1e-8

    # Compute log determinant of covariance matrix
    log_det = tf.math.log(covar_matrix)

    # Compute quadratic term: error^T * covar^-1 * error
    quad_term =  tf.math.subtract(y_true, pred_vector)
    quad_term = tf.math.square(quad_term)
    quad_term = tf.math.divide(quad_term, covar_matrix)

    # Full negative log likelihood
    # -0.5 * (3 * log(2π) + log|Σ| + (y-μ)^T Σ^-1 (y-μ))
    # constant term uncessary 
#     nll = 0.5 * (3.0 * tf.math.log(2.0 * np.pi) + log_det + quad_term)
    nll = log_det + quad_term
    
    # Average over batch
    return tf.reduce_mean(nll)