import tensorflow as tf
from qkeras import QDense, QActivation
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Flatten
from tensorflow.keras.layers import Reshape, Concatenate


def qmlp_old(window_size=3, n_features=3, bits=8):

    input_layer = tf.keras.Input(shape=(window_size,n_features))

    x = tf.keras.layers.Flatten()(input_layer)
    x = QDense(64,
               kernel_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits),
               bias_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits))(x)
    x = QActivation('quantized_relu({},0)'.format(bits))(x)
    x = QDense(32,
               kernel_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits),
               bias_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits))(x)
    x = QActivation('quantized_relu({},0)'.format(bits))(x)
    x = QDense(1,
               kernel_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits),
               bias_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits))(x)

    output = tf.keras.layers.Activation('tanh')(x)

    model = tf.keras.Model(inputs=[input_layer], outputs=[output])

    return model

def qMLP(window_size=3, n_inputFeatures=3, n_outputFeatures=3, weight_bits=8, activation_bits=8):
    # window_size refers to the number of hits included in a data sample used for prediction
    # n_features refers to the number of features per hit, ex. 3 for x,y,z
    model = Sequential([
        Input((window_size, n_inputFeatures)),
        Flatten(),
        QDense(32, 
               activation=None, 
               kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
               bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)"),
        QActivation(f"quantized_relu({activation_bits})"),
        QDense(64, 
               activation=None, 
               kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
               bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)"),
        QActivation(f"quantized_relu({activation_bits})"),
        QDense(32, 
               activation=None, 
               kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
               bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)"),
        QActivation(f"quantized_relu({activation_bits})"),
        QDense(n_outputFeatures, 
               activation=None, 
               kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
               bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)"),
        QActivation("quantized_tanh()")
    ])
    return model


def qMLPExtrapolator(window_size=3, n_features=3, n_detector=210, nnType="nom", weight_bits=8, activation_bits=8):
    """
    Extrapolator takes in window of hits and an expected next hit detector ID.
    n_detector is the maximum class label (number of classes).
    """

    # Inputs
    # input_hits = tf.keras.Input(shape=(window_size, n_features))  # Track hits
    # input_detector = tf.keras.Input(shape=(n_detector,))  # One-hot encoded detector ID

    # # Reshape and merge inputs
    # x = Reshape((window_size * n_features,))(input_hits)
    # merge = Concatenate(axis=1)([x, input_detector])
    # merge = tf.keras.layers.InputLayer(input_shape=(window_size * n_features + n_detector,))
    merge = tf.keras.Input(shape=(window_size * n_features + n_detector,))
    # Define layers based on nnType
    if nnType == "big_noDrop":
        x = QDense(256, 
                   activation=None, 
                   kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
                   bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(merge)
        x = QActivation(f"quantized_relu({activation_bits})")(x)
        x = QDense(128, 
                   activation=None, 
                   kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
                   bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(x)
        x = QActivation(f"quantized_relu({activation_bits})")(x)
        x = QDense(64, 
                   activation=None, 
                   kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
                   bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(x)
        x = QActivation(f"quantized_relu({activation_bits})")(x)
    else:
        x = QDense(64, 
                   activation=None, 
                   kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
                   bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(merge)
        x = QActivation(f"quantized_relu({activation_bits})")(x)
        x = QDense(32, 
                   activation=None, 
                   kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
                   bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(x)
        x = QActivation(f"quantized_relu({activation_bits})")(x)

    # Output layer
    if "linear" in nnType:
        output = QDense(3, 
                        activation=None, 
                        kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
                        bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(x)
        output = QActivation("quantized_linear()")(output)
    else:
        output = QDense(3, 
                        activation=None, 
                        kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
                        bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(x)
        output = QActivation("quantized_tanh()")(output)

    # Create and return the model
    model = tf.keras.Model(inputs=merge, outputs=output)

    return model


def qMLPDetectorClassifier(window_size=3, n_inputFeatures=3, n_detector=210, weight_bits=8, activation_bits=8):
    """
    QKeras version of Detector Classifier.
    window_size refers to the number of hits included in a data sample used for prediction.
    n_inputFeatures refers to the number of features per hit, e.g., 3 for x, y, z.
    n_detector is the maximum number of detector layer classes.
    """
    # Input
    inputs = Input(shape=(window_size, n_inputFeatures))
    
    # Reshape input
    flatten = Reshape((window_size * n_inputFeatures,))(inputs)
    
    # QDense layers
    x = QDense(32, 
               activation=None, 
               kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
               bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(flatten)
    x = QActivation(f"quantized_relu({activation_bits})")(x)
    
    x = QDense(32, 
               activation=None, 
               kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
               bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(x)
    x = QActivation(f"quantized_relu({activation_bits})")(x)
    
    # Output layer
    layerClass = QDense(n_detector, 
                        activation=None, 
                        kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
                        bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(x)
    layerClass = tf.keras.layers.Activation("softmax")(layerClass)
    layerClass = QActivation("quantized_bits(8, 0)")(layerClass)

    # Create and return model
    return tf.keras.Model(inputs=inputs, outputs=layerClass)


def qMLPClassifier(window_size=3, n_inputFeatures=3, n_outputFeatures=3, weight_bits=8, activation_bits=8):
    """
    QKeras version of MLP Classifier.
    window_size refers to the number of hits included in a data sample used for prediction.
    n_inputFeatures refers to the number of features per hit, e.g., 3 for x, y, z.
    n_outputFeatures is the number of output features (e.g., classes).
    """
    # Input
    input_hits = Input(shape=(window_size, n_inputFeatures))  # Track hits
    
    # Reshape input
    x = Reshape((window_size * n_inputFeatures,))(input_hits)
    
    # QDense layers
    x = QDense(64, 
               activation=None, 
               kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
               bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(x)
    x = QActivation(f"quantized_relu({activation_bits})")(x)
    
    x = QDense(32, 
               activation=None, 
               kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
               bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(x)
    x = QActivation(f"quantized_relu({activation_bits})")(x)
    
    # Output layer
    output = QDense(n_outputFeatures, 
                    activation=None, 
                    kernel_quantizer=f"quantized_bits({weight_bits}, 0, 1)", 
                    bias_quantizer=f"quantized_bits({weight_bits}, 0, 1)")(x)
    output = QActivation("quantized_sigmoid()")(output)

    # Create and return the model
    model = tf.keras.Model(inputs=[input_hits], outputs=[output])
    return model
