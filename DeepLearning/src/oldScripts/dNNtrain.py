# to reduce some randomness

from numpy.random import seed
seed(1)
import tensorflow as tf
tf.compat.v1.set_random_seed(2)

#import calcFOM as CF

import numpy as np
import pandas as pd
import itertools
import pickle
import argparse
import time
import os
import math
from defineModel import *
from plotRegPickle import readScalingJsonFiles

from sklearn.utils import class_weight

from keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard, Callback



parser = argparse.ArgumentParser()

parser.add_argument("--name",             type = str, default = "RNN_3D",                       help = "identifier of the study")
parser.add_argument("--pickle",           type = str, default = "pickles/pFile_observables.pkl",help = "Pickled training vars")
parser.add_argument("--epochs",           type = int, default = 50,                             help = "Number of epochs")
parser.add_argument("--optimizer",        type = str, default = "adam_0.0001",                  help = "Optimizer")
parser.add_argument("--loss",             type = str, default = "categorical_crossentropy",     help = "Loss Function")
parser.add_argument("--weights",          type = str, default = "1:1:1",                        help = "Ratio of ggF:VBF:VH")
parser.add_argument("--weightType",       type = str, default = "EqualSumWeight_weightStatOffset",help = "Ratio of ggF:VBF:VH")
parser.add_argument("--removeVar",        type = str, default = "",                             help = "which variables to remove")
parser.add_argument("--removeNN",         type = str, default = "",                             help = "which NN to remove")
parser.add_argument("--forceAllEpoch",    default = False, action='store_true',                 help = "Force the training to run for all epochs")
parser.add_argument("--trainBatchSize",   type = int, default = 2560,                             help = "Batch size for training")
parser.add_argument("--modelArchitecture",type = str, default = "",                             help = "File to specify the network structure")
parser.add_argument("--verbosity",        type = int, default = 2,                              help = "verbosity for the fit function")
parser.add_argument("--target",           type = str, default = "",                             help = "target for regression")
parser.add_argument("--continueFrom",     type = str, default = "",                             help = "If to continue the training from a previous version")
parser.add_argument("--type",             type = str, default = "",                             help = "what type of networks are we creating")


args = parser.parse_args()


def main():
    ## call the model maker
    modelMaker = createModel(args)

    ## open the pickle 
    modelMaker.readPickle()

    ## make the dNN structure 
    dNNModel = modelMaker.makeModel()   

    modelMaker.createAuxVar(["m4lerr_constrained"]);
    pickleName = args.pickle.split("/")[-1].replace(".pkl", "")
    scalingVar = readScalingJsonFiles(pickleName)

    print(modelMaker.getInputLayer())

    combined_rnn = Model(inputs=modelMaker.getInputLayer(), outputs=dNNModel)
    combined_rnn.summary()

    
    ## compile the model
    if("quantileStdErr" in args.loss):
        print("Using quantileStdErr")
        q = float(args.loss.split("_")[1])
        std = float(args.loss.split("_")[2])
        combined_rnn.compile(modelMaker.getOptimizer(), loss=lambda y,f: modelBase.tilted_loss_stdErr(q, std, y, f))
    elif("quantileStd" in args.loss):
        print("Using quantileStd")
        q = float(args.loss.split("_")[1])
        std = float(args.loss.split("_")[2])
        combined_rnn.compile(modelMaker.getOptimizer(), loss=lambda y,f: modelBase.tilted_loss_std(q, std, y, f))
    elif("quantileMinMax" in args.loss):
        print("Using quantileMinMax")
        q = float(args.loss.split("_")[1])
        combined_rnn.compile(modelMaker.getOptimizer(), loss=lambda y,f: modelBase.tilted_loss_minmax(q, y, f))
    elif("quantileBounded" in args.loss):
        print("Using quantileBounded")
        q = float(args.loss.split("_")[1])
        combined_rnn.compile(modelMaker.getOptimizer(), loss=lambda y,f: modelBase.tilted_loss_bounded(q, y, f))
    elif("quantileauxSum" in args.loss):
        print("Using quantileauxSum")
        q = float(args.loss.split("_")[1])
        std = float(args.loss.split("_")[2])
        mean = float(args.loss.split("_")[3])
        print ("scaling", std)
        combined_rnn.compile(modelMaker.getOptimizer(), loss=lambda y,f: modelBase.tilted_loss_auxSum(q, y, f, modelMaker.getInputDataLayer("AuxDataNN"), scalingVar, std, mean))
    elif("quantileauxMean" in args.loss):
        print("Using quantileauxMean")
        q = float(args.loss.split("_")[1])
        std = float(args.loss.split("_")[2])
        mean = float(args.loss.split("_")[3])
        print ("scaling", std)
        combined_rnn.compile(modelMaker.getOptimizer(), loss=lambda y,f: modelBase.tilted_loss_auxMean(q, y, f, modelMaker.getInputDataLayer("AuxDataNN"), scalingVar, std, mean))
    elif("quantile" in args.loss):
        q = float(args.loss.split("_")[1])
        combined_rnn.compile(modelMaker.getOptimizer(), loss=lambda y,f: modelBase.tilted_loss(q, y, f))
    else:
        combined_rnn.compile(modelMaker.getOptimizer(), args.loss, metrics=['accuracy'])

    if(len(args.continueFrom) > 0):
        print ("------------------------ loading weight from previous file ------------------------")
        combined_rnn.load_weights(args.continueFrom)

    ## Training the model
    print ('Training:')
    os.system("mkdir -vp training/progress/" + args.name)
    os.system("mkdir -vp training/finished/" + args.name)

    checkPointName = './training/progress/'+args.name+'/progress.ckpt'

    w = modelMaker.getData("w", "train")
    otherVar = modelMaker.getData("extraVar", "train")


    for i in range(0, len(w)):
        if(math.isnan(w[i])): 
            print(w[i])


    try:
        ratioWeights = args.weights.split(":")

        print("JobType is", modelMaker.getJobType() )
        if("regression" in modelMaker.getPickleType()):
            print ("Doing Regression")

            patienceNum = 100
            if(args.forceAllEpoch): patienceNum = args.epochs

            hist = combined_rnn.fit(modelMaker.getDataVect("train"), modelMaker.getData("y", "train"), 
                batch_size=args.trainBatchSize, 
                sample_weight=modelMaker.getData("w", "train"),
                callbacks = [
                EarlyStopping(verbose=True, patience=patienceNum, monitor="val_loss"),
                ModelCheckpoint(checkPointName, monitor="val_loss", period=10, verbose=True, save_best_only=False, save_weights_only=True)],
                epochs=args.epochs, 
                validation_split = 0.2, 
                verbose=args.verbosity
                )  
        elif(("classification" in modelMaker.getPickleType()) or  ("TrackML" in modelMaker.getPickleType())):
            print ("Doing Classification")
            
            y_train_old = modelMaker.getData("y_old", "train")
            w_train = modelMaker.getData("w", "train")

            class_weights = class_weight.compute_class_weight('balanced',np.unique(y_train_old), y_train_old)

            rawStatsForClass = []
            weightStatsForClass = []
            for i in range(0,modelMaker.getNodes()):
                rawStatsForClass.append(len(w_train[y_train_old == i]))
                weightStatsForClass.append(len(w_train[y_train_old == i]) * class_weights[i])


            for i in range(0,modelMaker.getNodes()):
                if('EqualSumWeight' == args.weightType):  # every class is normalized to sum of 1
                    w_train[y_train_old == i] *= ( float(ratioWeights[i]) / w_train[y_train_old == i].sum() )
                elif('EqualSumWeight_weightStatOffset' == args.weightType): # every class is normalized to sum of 1 * whatever the effective stats comes from compute_class_weight
                    w_train[y_train_old == i] *= ( float(ratioWeights[i]) * weightStatsForClass[i]/(w_train[y_train_old == i].sum()) ) 
                elif('weightStatOffset' == args.weightType):  # every class is normalized number of expected events * whatever the effective stats comes from compute_class_weight
                    w_train[y_train_old == i] *= ( float(ratioWeights[i]) * weightStatsForClass[i] ) 
                elif('InverseSumWeight_weightStatOffset' == args.weightType or 'EqualStat_InverseXS' == args.weightType): # every class is normalized 1/(number of expected events) * whatever the effective stats comes from compute_class_weight
                    w_train[y_train_old == i] *= ( float(ratioWeights[i]) * weightStatsForClass[i]/(pow(w_train[y_train_old == i].sum(), 2) ))  
                elif('InverseSumWeight' == args.weightType): # every class is normalized 1/(number of expected events) 
                    w_train[y_train_old == i] *= ( float(ratioWeights[i]) /(pow(w_train[y_train_old == i].sum(), 2) ))                           
                elif('InverseXS_weightStatOffset' == args.weightType): # every class is normalized 1/(XS) * whatever the effective stats comes from compute_class_weight
                    w_train[y_train_old == i] *= ( float(ratioWeights[i]) * weightStatsForClass[i]/((w_train[y_train_old == i].sum())*modelMaker.XS[i] ))                           

                else:
                    print ('Cannot recognize weight Type',args.weightType)
                    exit(1)


            for i in range(0,modelMaker.getNodes()):
                print (i,w_train[y_train_old == i].sum())

            patienceNum = 10
            if(args.forceAllEpoch): patienceNum = args.epochs

            hist = combined_rnn.fit(modelMaker.getDataVect("train"), modelMaker.getData("y", "train"), 
                batch_size=args.trainBatchSize, 
                sample_weight=w_train,
                callbacks = [
                EarlyStopping(verbose=True, patience=patienceNum, monitor='val_loss'),
                ModelCheckpoint(checkPointName, monitor='val_loss', verbose=True, save_best_only=True, save_weights_only=True)],
                epochs=args.epochs, 
                validation_split = 0.2, 
                verbose=args.verbosity
                ) 

    except KeyboardInterrupt:
        print ('Training ended early.')
    

    ## Save the model

    ## -- load in best network
    print("Loading in best model")
    combined_rnn.load_weights(checkPointName)

    print ('Saving weights...')
    weightName = './training/finished/'+args.name+'.h5'
    combined_rnn.save_weights(weightName, overwrite=True)

    json_string = combined_rnn.to_json()
    jsonName = './training/finished/'+args.name+'.json'
    open(jsonName, 'w').write(json_string)


    ## Predict the classifier
    yhat_rnn_test   = combined_rnn.predict(modelMaker.getDataVect("test"),  verbose = True, batch_size = 512)
    yhat_rnn_train  = combined_rnn.predict(modelMaker.getDataVect("train"), verbose = True, batch_size = 512)


    ## save the pickle
    pickleName = './training/finished/'+args.name+'.pkl'
    pFile = open(pickleName,'wb')
    meta_jobType        = modelMaker.getJobType()
    meta_epochNum       = args.epochs
    meta_optimizer      = args.optimizer
    meta_loss           = args.loss
    meta_weights        = args.weights
    meta_inputpickle    = args.pickle
    meta_weights        = args.weights

    def _dumpObj(pFile, obj):
        pickle.dump(obj , pFile, protocol = 2)
    # save meta data
    _dumpObj(pFile, meta_jobType)
    _dumpObj(pFile, meta_epochNum)
    _dumpObj(pFile, meta_optimizer)
    _dumpObj(pFile, meta_loss)
    _dumpObj(pFile, meta_inputpickle)
    _dumpObj(pFile, meta_weights)
    _dumpObj(pFile, yhat_rnn_train)
    _dumpObj(pFile, yhat_rnn_test)
    _dumpObj(pFile, hist.history['loss'])
    _dumpObj(pFile, hist.history['val_loss'])
    _dumpObj(pFile, args.target)
    _dumpObj(pFile, args.removeVar)


    pFile.close()


if __name__ == "__main__":
    start_time = time.time()
    main()
    print("--- %s hours ---" % str((time.time() - start_time)/3600.))




