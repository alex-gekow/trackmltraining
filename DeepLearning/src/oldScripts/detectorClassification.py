# from commonFunctions import rmNumpyPath
# rmNumpyPath()
import sys
import pickle 
from plottingUtils import plotConfusionMatrix # import matplotlib before tensorflow

import tensorflow as tf
import numpy as np
import os, sys
# from sklearn.model_selection import train_test_split
import argparse 
# import lossFunctions
import learningRates
from os.path import splitext

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

"""
NOTE: Uses the same datasets as extrapolation, so they do not need to be remade. 
"""

from models_tf.MLP import MLPDetectorClassifier
        
tf.keras.backend.clear_session()
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

modelChoices = ["MLP", "RNN","biRNN", "detectorClassifier_mlp","gaussianMLP"]

# should we get window size directly from the training data?
parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input", type=str, default='/usatlas/u/agekow/trackingPickles/formatted/', help="file path to tdData data")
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

training_data = None
testing_data = None
with open(args.input) as f:
    for line in f:
        line = line.strip()
        
        file_name = line.split("/")[-1]
        dataset = tf.data.Dataset.load(line)

        if "train" in file_name:
            if training_data:
                training_data = training_data.concatenate(dataset)
            else:
                training_data = dataset
            print("train data len ", training_data.cardinality().numpy())


        elif "test" in file_name:
            if testing_data:
                testing_data = testing_data.concatenate(dataset)
            else:
                testing_data = dataset
            print("test data len ", testing_data.cardinality().numpy())


training_data = training_data.map(lambda x,y: (x[0], x[1])) #Create inputs and targets
testing_data = testing_data.map(lambda x,y: (x[0], x[1])) #Create inputs and targets


for j in training_data:
    n_inputFeatures =  j[0].shape[1]
    windowSize = j[0].shape[0]
    n_outputFeatures = j[1].shape[0]
    print(n_inputFeatures, n_outputFeatures)
    print(j)
    break
training_data = training_data.batch(args.batch)
testing_data = testing_data.batch(args.batch)
print("creating model:", args.modelName)

if args.retrain:
    model = tf.keras.models.load_model('trained_models/{}'.format(args.modelName))
    print("loaded pre-trained model")

else:
    model = MLPDetectorClassifier(windowSize, n_inputFeatures, n_outputFeatures)
    # modelImporter = ModelImporter(args.modelType, windowSize, n_inputFeatures, n_outputFeatures)
    # model = modelImporter.model
    # print("model: ", model)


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

loss=tf.keras.losses.CategoricalFocalCrossentropy()
model.compile(optimizer=optimizer, loss=loss)

# validation data not working with tf.dataset yet
model.summary()
history = model.fit(training_data, epochs=args.epochs, validation_data=testing_data, callbacks=callbacks)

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

print("python -m tf2onnx.convert --saved-model " +saveDir+ args.modelName+ " --output "+saveDir+"model.onnx")
os.system("python -m tf2onnx.convert --saved-model "+saveDir + args.modelName + " --output "+saveDir+args.modelName+".onnx")

#save training info to plot later
os.system("mkdir -vp loss_info/")
with open("loss_info/"+args.modelName + ".pkl", "wb") as f:
    pickle.dump(training_history, f)

#Scatter plot of predicted points 
predictions = model.predict(testing_data)

testing_dataset = testing_data.unbatch()
targets = np.asarray(list(testing_dataset.map(lambda x, y: y)))
targets = np.argmax(targets, axis=1)
predictions = np.argmax(predictions, axis=1)
# Confusion matrix
plotConfusionMatrix(targets, predictions, save=True, figure_name=args.modelName+"_ConfusionMatrix")

