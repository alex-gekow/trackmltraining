import tensorflow as tf
from tensorflow.keras.layers import Dense, Flatten, Input, Reshape
from tensorflow.keras.models import Sequential

"""
Define here any and all variations of MLP models 
"""

def mlp(window_size=3, n_inputFeatures=3, n_outputFeatures=3):
    #window_size refers to the number of hits included in a data sample used for prediction
    #n_feautres refers to the number of features per hit, ex. 3 for x,y,z
    model  = Sequential([
        Input((window_size, n_inputFeatures)),
        Flatten(), 
        Dense(32, activation='relu'),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(n_outputFeatures, activation='tanh')
    ])
    return model

def mlpTan(window_size=3, n_inputFeatures=3, n_outputFeatures=3):
    #window_size refers to the number of hits included in a data sample used for prediction
    #n_feautres refers to the number of features per hit, ex. 3 for x,y,z
    model  = Sequential([
        Input((window_size, n_inputFeatures)),
        Flatten(), 
        Dense(32, activation='tanh'),
        Dense(64, activation='tanh'),
        Dense(32, activation='tanh'),
        Dense(n_outputFeatures, activation='tanh')
    ])
    return model

def mlpWithBatch(window_size=3, n_inputFeatures=3, n_outputFeatures=3):

    input_hits = tf.keras.Input(shape=(window_size, n_inputFeatures)) # track hits
    flat_hits = Reshape( (window_size*n_inputFeatures,) )(input_hits)
    # flat_hits = tf.keras.layers.BatchNormalization()(flat_hits)
    x = tf.keras.layers.Dense(64, kernel_initializer='glorot_normal', activation='tanh')(flat_hits)
    # x = tf.keras.layers.Dropout(rate=0.1)(x)
    x = tf.keras.layers.Dense(32, kernel_initializer='glorot_normal', activation='tanh')(x)
    # x = tf.keras.layers.Dense(32, kernel_initializer='glorot_normal', activation='tanh')(x)
    # x = tf.keras.layers.Dense(32, kernel_initializer='glorot_normal', activation='tanh')(x)
    # x = tf.keras.layers.Dense(32, kernel_initializer='glorot_normal', activation='tanh')(x)
    # x = tf.keras.layers.Dropout(rate=0.1)(x)
    output = tf.keras.layers.Dense(n_outputFeatures, kernel_initializer='glorot_normal', activation='tanh')(x)
    model = tf.keras.Model(inputs=[input_hits], outputs=[output])

    return model


def MLPExtrapolatorDirect(window_size=3, n_inputFeatures=3, n_outputfeatures=3, n_detector=210, nnType = "nom"):

    input_hits = tf.keras.Input(shape=(window_size, n_inputFeatures)) # track hits
    flat_hits = Reshape( (window_size*n_inputFeatures,) )(input_hits)
    x = tf.keras.layers.Dense(64, activation='relu')(flat_hits)
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    output_detector = tf.keras.layers.Dense(n_detector, activation='softmax', name='detectorOut')(x)

    # model = tf.keras.Model(inputs=[input_hits], outputs=[output])


    merge = tf.keras.layers.Concatenate(axis=1)([flat_hits, output_detector])
    
    if (nnType == "big_noDrop"):
        x = tf.keras.layers.Dense(256, activation='relu')(merge)
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        x = tf.keras.layers.Dense(64, activation='relu')(x)
        x = tf.keras.layers.Dense(32, activation='relu')(x)
    elif (nnType == "superBig"):
        x = tf.keras.layers.Dense(256, activation='tanh')(merge)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
    else:
        x = tf.keras.layers.Dense(64, activation='relu')(merge)
        x = tf.keras.layers.Dense(32, activation='relu')(x)

    if ("linear" in nnType):
        output = tf.keras.layers.Dense(3, activation='linear', name='positionOut')(x)
    else:
        output = tf.keras.layers.Dense(3, activation='tanh', name='positionOut')(x)
    model = tf.keras.Model(inputs=[input_hits], outputs=[output, output_detector])
    preModel = tf.keras.Model(inputs=[input_hits] , outputs=output_detector)


    return model, preModel

def mlpClassifier(window_size=3, n_inputFeatures=3, n_outputFeatures=3):
    #window_size refers to the number of hits included in a data sample used for prediction
    #n_feautres refers to the number of features per hit, ex. 3 for x,y,z
    # model  = Sequential([
    #     Input((window_size, n_inputFeatures)),
    #     Flatten(), 
    #     Dense(32, activation='relu'),
    #     Dense(64, activation='relu'),
    #     Dense(32, activation='relu'),
    #     Dense(n_outputFeatures, activation='sigmoid')
    # ])

    input_hits = tf.keras.Input(shape=(window_size, n_inputFeatures)) # track hits
    x = Reshape( (window_size*n_inputFeatures,) )(input_hits)
    
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    output = tf.keras.layers.Dense(n_outputFeatures, activation='sigmoid')(x)

    model = tf.keras.Model(inputs=[input_hits], outputs=[output])


    return model

def mlp_wide(window_size=3, n_features=3):
    #window_size refers to the number of hits included in a data sample used for prediction
    #n_feautres refers to the number of features per hit, ex. 3 for x,y,z
    model  = Sequential([
        #Flatten(), 
        Dense(128, activation='relu'),
        Dense(256, activation='relu'),
        Dense(128, activation='relu'),
        Dense(n_features, activation='tanh')
    ])
    return model

def mlp_deep(window_size=3, n_features=3):
    #window_size refers to the number of hits included in a data sample used for prediction
    #n_feautres refers to the number of features per hit, ex. 3 for x,y,z
    model  = Sequential([
        #Flatten(), 
        Dense(32, activation='relu'),
        Dense(64, activation='relu'),
        Dense(64, activation='relu'),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(n_features, activation='tanh')
    ])
    return model

def MLPExtrapolatorBig(window_size=3, n_features=3, n_detector=210):
    """
    Extrapolator takes in window of hits and an expected next hit detector ID.
    n_detector is the maximum class label (number of classes)
    """
    input_hits = tf.keras.Input(shape=(window_size, n_features)) # track hits
    input_detector = tf.keras.Input(shape=(n_detector,)) # OHE detector id 
    # x = tf.keras.layers.Flatten()(input_hits)
    x = Reshape( (window_size*n_features,) )(input_hits)
    merge = tf.keras.layers.Concatenate(axis=1)([x, input_detector])
    x = tf.keras.layers.Dense(256, activation='relu')(merge)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    output = tf.keras.layers.Dense(3, activation='tanh')(x)
    model = tf.keras.Model(inputs=[input_hits, input_detector], outputs=output)

    return model

def MLPExtrapolator(window_size=3, n_features=3, n_detector=210, nnType = "nom"):
    """
    Extrapolator takes in window of hits and an expected next hit detector ID.
    n_detector is the maximum class label (number of classes)
    """

    
    # input_hits = tf.keras.Input(shape=(window_size, n_features)) # track hits
    # input_detector = tf.keras.Input(shape=(n_detector,)) # OHE detector id 

    # x = Reshape( (window_size*n_features,) )(input_hits)
    # merge = tf.keras.layers.Concatenate(axis=1)([x, input_detector])
    input_size = window_size * n_features + n_detector
    merge = tf.keras.Input(shape=(input_size,))
    
    if (nnType == "big_noDrop"):
        x = tf.keras.layers.Dense(256, activation='relu')(merge)
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        x = tf.keras.layers.Dense(64, activation='relu')(x)
    elif (nnType == "superBig"):
        x = tf.keras.layers.Dense(256, activation='relu')(merge)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
    elif (nnType == "bigtanH"):
        x = tf.keras.layers.Dense(256, activation='tanh')(merge)
        x = tf.keras.layers.Dense(128, activation='tanh')(x)
        x = tf.keras.layers.Dense(64, activation='tanh')(x)
    elif (nnType == "superBigtanH"):
        x = tf.keras.layers.Dense(256, activation='tanh')(merge)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
        x = tf.keras.layers.Dense(256, activation='tanh')(x)
    else:
        x = tf.keras.layers.Dense(64, activation='relu')(merge)
        x = tf.keras.layers.Dense(32, activation='relu')(x)

    if ("linear" in nnType):
        output = tf.keras.layers.Dense(3, activation='linear')(x)
    else:
        output = tf.keras.layers.Dense(3, activation='tanh')(x)
    model = tf.keras.Model(inputs=merge, outputs=output)

    return model

def MLPDetectorClassifier_v2(window_size=3, n_features=3):
    """
    Use if detector ID is composed of individual volume & layer ID
    window_size refers to the number of hits included in a data sample used for prediction
    n_feautres refers to the number of features per hit, ex. 3 for x,y,z
    inputs = Input(shape=(window_size,n_inputFeatures))
    """
    inputs = Input(shape=(window_size*n_features,))
    x = Dense(32, activation='relu')(inputs)
    x = Dense(32, activation='relu')(x)
    layerClass = Dense(30, activation='softmax')(x) #30 possible layers
    volumeClass = Dense(15, activation='softmax')(x) #15 volumes in ITK

    return tf.keras.Model(inputs=inputs, outputs=[volumeClass, layerClass])

def MLPDetectorClassifier(window_size=3, n_features=3, n_detector=210):
    """
    Use if detector ID is composed of a single ID number
    window_size refers to the number of hits included in a data sample used for prediction
    n_feautres refers to the number of features per hit, ex. 3 for x,y,z
    inputs = Input(shape=(window_size,n_inputFeatures))
    n_detector = maximum number of detector layer classes
    """
    inputs = Input(shape=(window_size,n_features))
    flatten = Reshape( (window_size*n_features,) )(inputs)
    x = Dense(32, activation='relu')(flatten)
    x = Dense(32, activation='relu')(x)
    layerClass = Dense(n_detector, activation='softmax')(x) # n possible layers

    return tf.keras.Model(inputs=inputs, outputs=layerClass)

class ClassifyAndExtrap(tf.keras.Model):
    def __init__(self, classModel, extrapModel):
        super().__init__()
        self.classModel = classModel
        self.extrapModel = extrapModel
        self.concat = tf.keras.layers.Concatenate()
    
    #@tf.function
    def call(self, inputs):
        
        #Classification
        vol,layer = self.classModel(inputs)
        
        #Extrapolation
        x = self.concat((inputs,vol,layer))
        x = self.extrapModel(x)
        
        return x
    
class GaussianNN(tf.keras.Model):
    """
    returns predictions, variance, and covariance
    """
    def __init__(self, hidden_units=[32, 64, 32], window_size=3, n_features=3, n_detector=216):
        super(GaussianNN, self).__init__()

        self.input_hits = tf.keras.Input(shape=(window_size, n_features)) # track hits
        self.input_detector = tf.keras.Input(shape=(n_detector,)) # OHE detector id 
        self.flatten = tf.keras.layers.Flatten()
        self.reshape = tf.keras.layers.Reshape((window_size*n_features,))
        self.concat_1 = tf.keras.layers.Concatenate(axis=1)
        # Shared layers for feature extraction
        self.shared_layers = [
            tf.keras.layers.Dense(units, activation='relu')
            for units in hidden_units
        ]
        
        # Layers for prediction vector
        self.prediction_layer = tf.keras.layers.Dense(3, activation='tanh')
        
        # Layers for covariance matrix
        # We'll output the elements of the covariance matrix in two layers
        # First layer is variance
        # Second layer is covariance 
        self.covariance_layer = tf.keras.layers.Dense(3, activation='relu')
        self.variance_layer = tf.keras.layers.Dense(3)
        self.concatenate = tf.keras.layers.Concatenate()
        
    def call(self, inputs):
        hits, layers = inputs
        # Pass through shared layers
        hits = self.flatten(hits)
        hits = self.reshape(hits)
        x = hits
        x = self.concat_1([hits,layers])
                
        for layer in self.shared_layers:
            x = layer(x)
            
        # Get prediction vector
        prediction = self.prediction_layer(x)
        # Get covariance matrix elements
        covar_elements = self.covariance_layer(x)
        var_elements = self.variance_layer(x)
        # Force variance to be positive
        var_elements = tf.math.exp(var_elements)
        
        output = self.concatenate([prediction, var_elements, covar_elements])
        return output

class GaussianDiagonalNN(tf.keras.Model):
    """
    returns predictions and variance terms.
    Covariant terms assumed to be 0
    """
    def __init__(self, hidden_units=[32, 64, 32], window_size=3, n_features=3, n_detector=216):
        super(GaussianNN, self).__init__()

        self.input_hits = tf.keras.Input(shape=(3, 3)) # track hits
        self.input_detector = tf.keras.Input(shape=(216,)) # OHE detector id 
        self.flatten = tf.keras.layers.Flatten()
        self.reshape = tf.keras.layers.Reshape((9,))
        self.concat_1 = tf.keras.layers.Concatenate(axis=1)
        # Shared layers for feature extraction
        self.shared_layers = [
            tf.keras.layers.Dense(units, activation='relu')
            for units in hidden_units
        ]
        
        # Layers for prediction vector
        self.prediction_layer = tf.keras.layers.Dense(3, activation='tanh')
        
        # Layers for covariance matrix
        # We'll output the elements of the covariance matrix in two layers
        # First layer is variance
        # Second layer is covariance 
        self.covariance_layer = tf.keras.layers.Dense(3)
        self.concatenate = tf.keras.layers.Concatenate()
        
    def call(self, inputs):
        hits, layers = inputs
        # Pass through shared layers
        hits = self.flatten(hits)
        hits = self.reshape(hits)
        x = hits
        x = self.concat_1([hits,layers])
                
        for layer in self.shared_layers:
            x = layer(x)
            
        # Get prediction vector
        prediction = self.prediction_layer(x)
        # Get covariance matrix elements
        covar_elements = self.covariance_layer(x)
        covar_elements = tf.math.exp(covar_elements)
        
        output = self.concatenate([prediction, covar_elements])
        return output
