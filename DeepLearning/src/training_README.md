# Hit Search NN Training Scripts
A set of scripts are provided to format data and train a neural network to predict hit coordinates

## Data Preparation
A hit prediction NN can be built in two ways:
1. Using a sliding window of fixed size to select the M most recent hits along a track as input to the NN. The NN will predict the coordinate of the M+1 hit
2. Using the entire track as input to predict the next hit
    - This generally requires a RNN with a masking layer

### Sliding Window
Data should be formatted as vectors of **W** hits x **F** features where **W** is the window size and **F** is the number of features per hit. **F** usually includes hit coordinates and the volume/layer of the hit

A script `makePickleFromNTuple.py` is provided to read in track hits from an NTuple and save them into numpy arrays which can be used for training. The output pickle file has the format
- inputCoordinates
    - 3d coordinates of hits + detector labels
        - of shape (N x W x (3+D)) where **N** is the number of input samples and **D** is the dimension of additional information supplied for each hit
- targetCoordinates
    - The corresponding next hit coordinates following each sliding window
        - of shape (Nx1x3)

The script also provides a function which does not create an intermediary pickle file but instead creates a dynamic tensorflow dataset object. This function will automatically be called if a root file is used as input to the training script.

#### Training
`windowTrainingITK.py` is used to train neural networks on sliding window tracks. 

Example command to run:
`python3 windowTrainingITK.py --dataPath <path/to/input/> --windowSize 3 --epochs 100 --batchSize 2048 --modelName myModel --modelType MLP`

if the flag `--retrain` is present, an already trained model with `modelName` will be loaded and trained for additional epochs. If `modelName` exists in `trainedModels` and the `--retrain` flag is not present, the model will be overwritten by the new training.

(in progress) Scripts for condor batch submission will be provided shortly

### Modifying Network Architectures
Models are generally defined in the `models_tf` directory. You can either change the model within each function directly, or create a new function to define a custom model. By default, certain models are available to call easily via the `--modelType` flag in `windowTrainingITK.py`

### Dependencies
It is suggested to install python packages in a python or conda virtual environment.

- python>3.9
- tensorflow==2.X (higher the better)
    tensorflow_probability if using probalistic models. Requires newer version of TF
- tf2onnx
- numpy
- uproot
- matplotlib

