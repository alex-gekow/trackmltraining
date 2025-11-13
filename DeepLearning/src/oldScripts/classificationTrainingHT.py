# from commonFunctions import rmNumpyPath
# rmNumpyPath()
import sys
import pickle 
import tensorflow as tf
import numpy as np
import os, sys
# from sklearn.model_selection import train_test_split
import argparse 
# import lossFunctions
import learningRates
from os.path import splitext

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

class ModelImporter():
    def __init__(self, modelType:str = "mlp", windowSize:int=None, n_inputFeatures:int=None, n_outputFeatures:int=None):
        """
        import models as needed
        if using a new model, add the option to load it here
        """
        self.model = None
        if("mlp" in modelType.lower()): 
            from models_tf import MLP
            if modelType == "MLP": self.model = MLP.mlp(windowSize, n_outputFeatures)
            elif modelType == "detectorClassifier_mlp": self.model = MLP.detectorClassifier(windowSize, n_inputFeatures, n_outputFeatures)
        elif("rnn" in modelType.lower()):
            from models_tf import RNN
            if modelType == "biRNN": self.model = RNN.biRNN(windowSize, n_inputFeatures, n_outputFeatures)
            elif modelType == "rnn": self.model = RNN.rnn(windowSize, n_inputFeatures, n_outputFeatures)
        
tf.keras.backend.clear_session()

print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

modelChoices = ["MLP", "RNN","biRNN", "detectorClassifier_mlp","gaussianMLP"]

parser = argparse.ArgumentParser()
parser.add_argument("--dataPath", type=str, default='/usatlas/u/agekow/trackingPickles/formatted/', help="file path to pickle data")
parser.add_argument("--windowSize", type=int, default=3, help="window size of algorithm")
parser.add_argument("--epochs", type=int, default=100, help="number of epochs to train for")
parser.add_argument("--batch", type=int, default=2048, help="batch size")
parser.add_argument("--modelName", type=str, required=True, help="output name for trained model")
parser.add_argument("--retrain", action='store_true', help="retrain an already existing model")
parser.add_argument("--forceAllEpochs", action='store_true', help="force training for all epochs")
parser.add_argument("--nTracks", type=int, required=False, default=-1, help="To make the datasize smaller")

parser.add_argument("--modelType", type=str, default="MLP",
                    const="MLP",
                    nargs="?",
                    choices=modelChoices, help=f"choose from {modelChoices}")

#subparsers = parser.add_subparsers()
#bits = subparsers.add_parser('bits', help='number off bits for quantized network')
#bits.add_argument("--bits", type=int, default=8, help="Number of bits if using quantized network")

args = parser.parse_args()

file_type = splitext(args.dataPath)[-1]

if(file_type == ".pkl"):
    with open(args.dataPath,"rb") as f:
        inputs = pickle.load(f) # hit coordinates
        targets = pickle.load(f) # hit coordinates

    n_inputFeatures = inputs.shape[-1]
    n_outputFeatures = targets.shape[-1]

    def trainTestSplit(inputs, targets, test_size):
        n = int(round(len(inputs) * (1-test_size)))
        return inputs[0:n], inputs[n:], targets[0:n], targets[n:]

    x_train, x_test, y_train, y_test = trainTestSplit(inputs,targets, test_size=.15)
    print("number of training samples: ", len(x_train),"number of validation samples: ", len(x_test))
    n_samples = x_train.shape[0]

    c1Norm, c2Norm, c3Norm = [1,1,1] # change manually depending on pickle file

elif(file_type == ".root"):

    from makeDatasetFromNTuple import DataLoader
    dl = DataLoader()
    dl.setPadLength(args.windowSize)
    train_dataset, test_dataset = dl.RootToClassificationDataset(filepath = args.dataPath, cylindrical=False, nTracks=args.nTracks)
    c1Norm, c2Norm, c3Norm = dl.getNormalization()
    print("got datasets")
    # Get Shapes
    for j in test_dataset:
        print(j)
        n_inputFeatures =  j[0].shape[1]
        n_outputFeatures = j[1].shape[0]
        break

    test_dataset =  test_dataset.batch(args.batch) # batch. Requires Input layer in tf.model
    train_dataset = train_dataset.batch(args.batch)

    for t in train_dataset:
        print(t)
        break
    
else:
    sys.exit("filetype not understood. Exiting")

print("creating model:", args.modelName)

if args.retrain:
    model = tf.keras.models.load_model('trained_models/{}'.format(args.modelName))
    print("loaded pre-trained model")

else:
    modelImporter = ModelImporter(args.modelType, args.windowSize, n_inputFeatures, n_outputFeatures)
    model = modelImporter.model
    print("model: ", model)

checkpoint_filepath = 'checkpoints/' + args.modelName
os.system("mkdir -vp "+checkpoint_filepath)

if (args.retrain): model.load_weights(checkpoint_filepath)

if args.forceAllEpochs:
    patience = args.epochs
else:
    patience = 50
callbacks = [tf.keras.callbacks.ModelCheckpoint(checkpoint_filepath, monitor='loss', verbose=0, save_weights_only=True, save_best_only=True),
			tf.keras.callbacks.EarlyStopping(monitor='loss', patience=patience)]

training_history = {"loss":[], "val_loss":[]}


warmup_steps =  args.batch * args.epochs // 5 # 1/5 of the training batches will be warmup steps
learning_rate = learningRates.CustomSchedule(64.0, warmup_steps)
optimizer = tf.keras.optimizers.Adam(learning_rate, beta_1=0.9, beta_2=0.98, epsilon=1e-9)

loss='mse'
model.compile(optimizer=optimizer, loss=loss)

if file_type == ".pkl":
    history = model.fit(x_train, y_train, epochs=args.epochs, batch_size=args.batch, validation_data=(x_test, y_test), callbacks=callbacks)
else:
    history = model.fit(train_dataset, epochs=args.epochs, validation_data=test_dataset, callbacks=callbacks)

print(model.summary())
training_history['loss'] += history.history['loss']
training_history["val_loss"] += history.history['val_loss']

model.load_weights(checkpoint_filepath)

# save the best model only
from shutil import rmtree
modelPath = "trained_models/" +args.modelName
if os.path.exists(modelPath): rmtree(modelPath)

saveDir = "trained_models/"
tf.keras.models.save_model(model, modelPath, include_optimizer=False)

# print("python -m tf2onnx.convert --saved-model " +saveDir+ args.modelName+ " --output "+saveDir+"model.onnx")
# os.system("python -m tf2onnx.convert --saved-model "+saveDir + args.modelName + " --output "+saveDir+args.modelName+".onnx")

#save training info to plot later
os.system("mkdir -vp loss_info/")
with open("loss_info/"+args.modelName + ".pkl", "wb") as f:
    pickle.dump(training_history, f)

# Scatter plot of predicted points 
import matplotlib.pyplot as plt
predictions = model.predict(test_dataset)
test_dataset = test_dataset.unbatch()
test_dataset = np.asarray(list(test_dataset.map(lambda x, y: y)))

# X/Y and Z/Rho plots
fig = plt.figure()
fakeClassified = np.where(predictions < 0.5)[0]
trueClassified = np.where(predictions > 0.5)[0]
fakeTracks = np.where(test_dataset < 0.5)[0]
trueTracks = np.where(test_dataset > 0.5)[0]

bins=100
plt.hist(fakeClassified, bins=bins, color='red', alpha=0.3);
plt.hist(trueClassified, bins=bins, color='green', alpha=0.3);
plt.hist(fakeTracks, bins=bins, color='red', histtype='step');
plt.hist(trueTracks, bins=bins, color='green', histtype='step');

fig.savefig(f"classifications_{args.modelName}.eps")
