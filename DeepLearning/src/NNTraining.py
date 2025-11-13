import sys
import pickle 
from plottingUtils import * # import matplotlib before tensorflow

import tensorflow as tf
import numpy as np
import os, sys
import argparse 
import lossFunctions
import learningRates
from os.path import splitext
import json
from models_tf import MLP
from models_tf import qMLP
# from IPython import embed
from random import shuffle
from qkeras import QDense, QActivation
from tensorflow.keras.layers import Layer






modelChoices = ["extrap", "param", "detector", "classify", "extrapdirect", "extrapgaussian"]

# should we get window size directly from the training data?
parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input", type=str, default='/usatlas/u/agekow/trackingPickles/formatted/', help="file path to tdData data")
parser.add_argument("--epochs", type=int, default=100, help="number of epochs to train for")
parser.add_argument("--batch", type=int, default=2048, help="batch size")
parser.add_argument("--modelName", type=str, required=True, help="output name for trained model")
parser.add_argument("--retrain", action='store_true', help="retrain an already existing model")
parser.add_argument("--preTrainModelName", type=str, required=False, help="name for trained model to begin learning fron")
parser.add_argument("--forceAllEpochs", action='store_true', help="force training for all epochs")
parser.add_argument("--verboseLevel", type=int, required=False, default=1, help="Verbose Level")
parser.add_argument("--learningRate", type=float, required=False, default=0.01, help="Learning Rate")
parser.add_argument('--lr_schedule',
                    default='constant',
                    choices=['constant', 'decay', 'decayWithRestart'],
                    help='chose type of learning learning rate schedule default: %(default)s)')
parser.add_argument("--NNType", type=str, required=False, default="nom", help="some control to pick nn")
parser.add_argument("-t", "--modelType", type=str, required=True, help=f"choose from {modelChoices}")
parser.add_argument("--doQuantization", action='store_true', help="quantize the model")
parser.add_argument("--QuantizationBits", type=int, required=False, default=8, help="quantization bits, choose from 4, 8, 16")
parser.add_argument("--doPruning", action='store_true', help="prune the model")
parser.add_argument("--PruningThreshold", type=float, required=False, default=0.5, help="pruning threshold range from [0,1]")


args = parser.parse_args()

# Define a custom prunable QDense
class PrunableQDense(QDense, Layer):
    def get_prunable_weights(self):
        return [self.kernel]  # Return the weights eligible for pruning

def main():

    modelType = args.modelType
    modelType = modelType.lower()
    if modelType not in modelChoices:
        import sys
        print("input filetype type not understood. Exiting")
        sys.exit(1)


    ModelPrep = LoadAndTrainModel()
    ModelPrep.setType(modelType)
    print("set model type")
    training_data, testing_data, preModel_training_data, preModel_testing_data = ModelPrep.loadData(args.input)
    ModelPrep.getFeatureShape(training_data)
    print("got feature shape")

    # training_data = training_data.shuffle(args.batch*3, reshuffle_each_iteration=True)

    training_data = training_data.batch(args.batch).prefetch(tf.data.AUTOTUNE)
    testing_data = testing_data.batch(args.batch)

    if(preModel_training_data):
        preModel_training_data = preModel_training_data.batch(args.batch)
        preModel_testing_data = preModel_testing_data.batch(args.batch)
    

    checkpoint_filepath = 'training_output/checkpoints/' + args.modelName + ".weights.h5"
    if args.forceAllEpochs:
        patience = args.epochs
    else:
        patience = 50
    callbacks = [tf.keras.callbacks.ModelCheckpoint(checkpoint_filepath, monitor='loss', verbose=0, save_weights_only=True, save_best_only=True),
                tf.keras.callbacks.EarlyStopping(monitor='loss', patience=patience)]

    training_history = {"loss":[], "val_loss":[]}
    print("getting model")



    if not args.doPruning:
        strategy = tf.distribute.MirroredStrategy()
        print("Number of devices: {}".format(strategy.num_replicas_in_sync))
        with strategy.scope():
            model, preModel = ModelPrep.getModel(args.retrain,args.doPruning)

            ## if there is a preModel train it
            if(preModel):
                print("Premodel training")
                ModelPrep.setLoss(ModelPrep.getLoss("pre"))
                ModelPrep.compileModel(preModel, "pre", preModel_training_data.cardinality().numpy())
                preModel.summary()
                preModel.fit(preModel_training_data, epochs=args.epochs, validation_data=preModel_testing_data, callbacks=callbacks, verbose=args.verboseLevel)
                for layer in preModel.layers:
                    layer.trainable = False

            ## create the model 
            ModelPrep.setLoss(ModelPrep.getLoss())
            ModelPrep.compileModel(model, training_data.cardinality().numpy())
            model.summary()
        
        history = model.fit(training_data, epochs=args.epochs, validation_data=testing_data, callbacks=callbacks, verbose=args.verboseLevel)
        training_history['loss'] += history.history['loss']
        training_history["val_loss"] += history.history['val_loss']
        if args.doQuantization:
            text_quant = "_quantized_"+str(args.QuantizationBits)+"bits"
        else:
            text_quant = ""
        model_param= {
        'training_data': training_data,
        'testing_data': testing_data,
        'preModel_training_data': preModel_training_data,
        'preModel_testing_data': preModel_testing_data,
        'model': model,
        'preModel': preModel,
        'history': history,
        'additional_text': text_quant
        }
        ModelPrep.plotAndSaveModel(model_param)
        return
    
    
    def prune_quantized_model(quant_model, pruning_threshold):
        """
        Applies weight pruning to a quantized model using a polynomial decay schedule.
        """
        pruning_params = {
            "pruning_schedule": sparsity.PolynomialDecay(
                initial_sparsity=0.0, final_sparsity=pruning_threshold, begin_step=0, end_step=2000
            )
        }

        # Wrap the model with pruning
        pruned_model = sparsity.prune_low_magnitude(quant_model, **pruning_params)
        callbacks = [sparsity.UpdatePruningStep()]
        return pruned_model, callbacks
    
    
    if args.doPruning:
        
        model, preModel = ModelPrep.getModel(args.retrain,args.doPruning)
        ## if there is a preModel train it
        if(preModel):
            print("Premodel training")
            ModelPrep.setLoss(ModelPrep.getLoss("pre"))
            ModelPrep.compileModel(preModel, "pre", preModel_training_data.cardinality().numpy())
            preModel.summary()
            preModel.fit(preModel_training_data, epochs=args.epochs, validation_data=preModel_testing_data, callbacks=callbacks, verbose=args.verboseLevel)
            for layer in preModel.layers:
                layer.trainable = False

        ## create the model 
        ModelPrep.setLoss(ModelPrep.getLoss())
        ModelPrep.compileModel(model, training_data.cardinality().numpy())
        model.summary()

        for layer in model.layers:
            if isinstance(layer, QDense):
                layer.__class__ = QDense    
        from tensorflow_model_optimization.sparsity import keras as sparsity
        model, callbacks = prune_quantized_model(model, args.PruningThreshold)
        ModelPrep.compileModel(model, training_data.cardinality().numpy())
        model.summary()
        history = model.fit(training_data, epochs=args.epochs, validation_data=testing_data, callbacks=callbacks, verbose=args.verboseLevel)
        training_history['loss'] += history.history['loss']
        training_history["val_loss"] += history.history['val_loss']
        
        
        model = sparsity.strip_pruning(model)
        text_sparsity = "_pruned_"+str(args.PruningThreshold)
        model_param= {
        'training_data': training_data,
        'testing_data': testing_data,
        'preModel_training_data': preModel_training_data,
        'preModel_testing_data': preModel_testing_data,
        'model': model,
        'preModel': preModel,
        'history': history,
        'additional_text': text_sparsity
        }
        ModelPrep.plotAndSaveModel(model_param)

            
    
class LoadAndTrainModel:
    """
    class to organize the unique cases for each model type
    """
    def __init__(self):
        self.modelType = None
        self.featureShape = {}
        self.targetNorm = None #default

    def setType(self, modelType):
        self.modelType = modelType
    
    def setLoss(self, loss):
        self.loss = loss

    def loadData(self, inp):
        training_data = None
        testing_data = None
        fileList = []
        with open(inp, "r") as f:
            for i,line in enumerate(f):
                # first line should be metadata json
                if i == 0:
                    metadata = extractJson(line)
                    self.targetNorm = np.array( metadata["targetNorm"], dtype=np.float32)
                    continue

                # load the training and testing datasets
                line = line.strip()
                file_name = line.split("/")[-1]
                if("#" in line): 
                    continue
                fileList.append(line)
        # shuffle the file list
        shuffle(fileList)        

        for line in fileList:
            file_name = line.split("/")[-1]
            dataset = tf.data.Dataset.load(line)
            print(line)
            if "train" in file_name:
                if training_data:
                    training_data = training_data.concatenate(dataset)
                    del dataset
                else:
                    training_data = dataset
                print("train data len ", training_data.cardinality().numpy())


            elif "test" in file_name:
                if testing_data:
                    testing_data = testing_data.concatenate(dataset)
                    del dataset
                else:
                    testing_data = dataset
                print("test data len ", testing_data.cardinality().numpy())

        preModel_training_data = None
        preModel_testing_data = None
        
        def transform_dataset_extrap(x,y):
            a_flat = tf.reshape(x[0], [-1])
            # b_flat = tf.cast(tf.reshape(tf.argmax(x[1], axis=0), [-1]), dtype=tf.float64)
            b_flat = tf.cast(tf.reshape(x[1], [-1]), dtype=tf.float64)
            combined = tf.concat([a_flat, b_flat], axis=0)
            return combined, y
    

        if self.modelType == "extrap":
            training_data = training_data.map(lambda x,y: transform_dataset_extrap(x, y)) #Create inputs and targets
            testing_data = testing_data.map(lambda x,y: transform_dataset_extrap(x, y)) #Create inputs and targets
        
        if self.modelType == "detector":
            training_data = training_data.map(lambda x,y: (x[0], x[1])) #Create inputs and targets
            testing_data = testing_data.map(lambda x,y: (x[0], x[1])) #Create inputs and targets

        if self.modelType == "extrapdirect":
            preModel_training_data = training_data.map(lambda x,y: (x[0], x[1])) #Create inputs and targets
            preModel_testing_data = testing_data.map(lambda x,y: (x[0], x[1])) #Create inputs and targets

            training_data = training_data.map(lambda x,y: (x[0], (y, x[1]))) #Create inputs and targets
            testing_data  =  testing_data.map(lambda x,y: (x[0], (y, x[1]))) #Create inputs and targets

        return training_data, testing_data, preModel_training_data, preModel_testing_data
    
    def getFeatureShape(self, dataset):
        """
        dataset is a generator. Need to iterate over it to access the first element
        """

        for j in dataset:
            print("example input: \n", j)
            print("model type", self.modelType)
            if self.modelType == "extrap" or self.modelType == "extrapgaussian":
                self.featureShape["windowSize"      ] = int((j[0].shape[0] - 216)/3)   
                self.featureShape["n_inputFeatures" ] = 3  
                self.featureShape["n_outputFeatures"] = 3
                self.featureShape["n_detector"      ] = 216 # shape of detector OHE
            elif self.modelType == "extrapdirect":
                self.featureShape["windowSize"      ] = int((j[0].shape[0] - 216)/3)
                self.featureShape["n_inputFeatures" ] = 3
                self.featureShape["n_outputFeatures"] = 3
                self.featureShape["n_detector"      ] = 216 # shape of detector OHE
            else:
                self.featureShape["windowSize"]       = j[0].shape[0]
                self.featureShape["n_inputFeatures"]  = j[0].shape[1]
                self.featureShape["n_outputFeatures"] = j[1].shape[0]
            print("feature shapes", self.featureShape)


            break

    def getLoss(self, type = ""):
        if self.modelType == "extrap":
            loss = "mse"
        elif self.modelType == "extrapdirect":
            loss = ["mse", "categorical_crossentropy"]
            if type == "pre":
                loss = "categorical_crossentropy"
        elif self.modelType == "extrapgaussian":
            loss = lossFunctions.gaussian_nll_loss
        elif self.modelType == "extrapgaussiandiagonal":
            loss = lossFunctions.gaussian_nll_diagonal_loss
        elif self.modelType == "param":
            loss = "mse"
        elif self.modelType == "detector":
            loss = "categorical_crossentropy"
        elif self.modelType == "classify":
            loss = "binary_crossentropy"
        return loss
    

    def getOptimizer(self, dataSize):
        if(args.lr_schedule == "constant"):
            return tf.keras.optimizers.Adam(args.learningRate, beta_1=0.9, beta_2=0.98, epsilon=1e-9)
        if(args.lr_schedule == "decay"):
            totalSteps = args.epochs * float(dataSize)

            lr_warmup_decayed_fn = tf.keras.optimizers.schedules.CosineDecay(
                initial_learning_rate = args.learningRate,
                decay_steps = totalSteps * 0.2, # Decay the LR in 20% of the steps
                alpha = 0.10, # final LR at the end of decay will be initial * alpha
            )

            optimizer = tf.keras.optimizers.Adam(lr_warmup_decayed_fn)
            return optimizer

        if(args.lr_schedule == "decayWithRestart"):
            totalSteps = args.epochs * float(dataSize)

            lr_warmup_decayed_fn = tf.keras.optimizers.schedules.CosineDecayRestarts(
                initial_learning_rate = args.learningRate,
                first_decay_steps = totalSteps * 0.2, # Decay the LR in 20% of the steps
                t_mul = min(1, totalSteps * 0.02), # number of warm starts
                m_mul = 0.25, # warm restart will have a Lr of initial * this value
                alpha = 0.10, # final LR at the end of decay will be initial * alpha
            )

            optimizer = tf.keras.optimizers.Adam(lr_warmup_decayed_fn)
            return optimizer


        print("Didn't choose the right option for learning rate schedule")
        exit(1)

    def compileModel(self, model, dataSize):
        model.compile(optimizer = self.getOptimizer(dataSize), loss=self.loss)
        return model


    def getModel(self, retrain, doPruning):
        if args.retrain:
            model = tf.keras.models.load_model('training_output/trained_models/{}'.format(args.preTrainModelName))
            print("loaded pre-trained model")
            preModel = None
        else:
            preModel = None

            if args.doQuantization:
                if self.modelType == "extrap":
                    model = qMLP.qMLPExtrapolator(window_size=self.featureShape["windowSize"], n_features=self.featureShape["n_inputFeatures"], n_detector=self.featureShape["n_detector"], nnType=args.NNType, weight_bits=args.QuantizationBits, activation_bits=args.QuantizationBits)
                elif self.modelType == "param":
                    model = qMLP.qMLP(window_size=self.featureShape["windowSize"], n_inputFeatures=self.featureShape["n_inputFeatures"], n_outputFeatures=self.featureShape["n_outputFeatures"], weight_bits=args.QuantizationBits, activation_bits=args.QuantizationBits)                    
                elif self.modelType == "detector":
                    model = qMLP.qMLPDetectorClassifier(window_size=self.featureShape["windowSize"],n_features= self.featureShape["n_inputFeatures"], n_detector=self.featureShape["n_outputFeatures"],weight_bits=args.QuantizationBits, activation_bits=args.QuantizationBits)
                elif self.modelType == "classify":
                    model = qMLP.qMLPClassifier(window_size=self.featureShape["windowSize"], n_inputFeatures=self.featureShape["n_inputFeatures"], n_outputFeatures=self.featureShape["n_outputFeatures"],weight_bits=args.QuantizationBits, activation_bits=args.QuantizationBits)
            else:
                if self.modelType == "extrap":
                    model = MLP.MLPExtrapolator(self.featureShape["windowSize"], self.featureShape["n_inputFeatures"], self.featureShape["n_detector"], args.NNType)
                elif self.modelType == "extrapdirect":
                    model, preModel = MLP.MLPExtrapolatorDirect(self.featureShape["windowSize"], self.featureShape["n_inputFeatures"], self.featureShape["n_outputFeatures"], self.featureShape["n_detector"], args.NNType)
                elif self.modelType == "extrapgaussian":
                    model = MLP.GaussianNN([32,32],self.featureShape["windowSize"], self.featureShape["n_inputFeatures"], self.featureShape["n_outputFeatures"], self.featureShape["n_detector"])
                elif self.modelType == "extrapgaussiandiagonal":
                    model = MLP.GaussianNN([32,32],self.featureShape["windowSize"], self.featureShape["n_inputFeatures"], self.featureShape["n_outputFeatures"], self.featureShape["n_detector"])
                elif self.modelType == "param":
                    model = MLP.mlp(self.featureShape["windowSize"], self.featureShape["n_inputFeatures"], self.featureShape["n_outputFeatures"])
                    # model = MLP.mlpTan(self.featureShape["windowSize"], self.featureShape["n_inputFeatures"], self.featureShape["n_outputFeatures"])
                elif self.modelType == "detector":
                    model = MLP.MLPDetectorClassifier(self.featureShape["windowSize"], self.featureShape["n_inputFeatures"], self.featureShape["n_outputFeatures"])
                elif self.modelType == "classify":
                    model = MLP.mlpClassifier(self.featureShape["windowSize"], self.featureShape["n_inputFeatures"], self.featureShape["n_outputFeatures"])

        return model, preModel
    
    def plotAndSaveModel(self, model_param):
        model = model_param['model']
        history = model_param['history']
        additional_text = model_param['additional_text']
        
        os.system("mkdir -vp training_output/plots/")
        plotLoss(history, save=True, figure_name="training_output/plots/"+args.modelName+additional_text+"_loss.png")

        # save the best model only
        from shutil import rmtree
        os.system("mkdir -vp training_output/trained_models/")
        modelPathBase = "training_output/trained_models/" +args.modelName + additional_text
        modelPathBaseKeras = "training_output/trained_models/" +args.modelName + additional_text + ".keras"
        modelPathBaseOnnx = "training_output/trained_models/" +args.modelName  + additional_text + ".onnx"
        if os.path.exists(modelPathBaseKeras): os.remove(modelPathBaseKeras)
        if os.path.exists(modelPathBaseOnnx): os.remove(modelPathBaseOnnx)
        if os.path.exists(modelPathBase): rmtree(modelPathBase)
        
        tf.keras.models.save_model(model, modelPathBase, include_optimizer=False)
        model.save(modelPathBaseKeras)

        os.system("python -m tf2onnx.convert --saved-model " + modelPathBase + " --output " + modelPathBaseOnnx)

        predictions = model_param['model'].predict(model_param['testing_data'])
        testing_data_unbatched = model_param['testing_data'].unbatch()

        predictions_training = model_param['model'].predict(model_param['training_data'])
        training_data_unbatched = model_param['training_data'].unbatch()
        
        self.PredictAndPlot(predictions, testing_data_unbatched, predictions_training, training_data_unbatched, additional_text)
    
    def PredictAndPlot(self, predictions, targets, predictions_train, targets_train,additional_text,track=None):
        
        os.system("mkdir -vp training_output/plots/")
        if self.modelType == "extrap":
            targets_pred = np.asarray(list(targets.map(lambda x, y: y)))
            targets_pred = targets_pred.reshape(-1, self.featureShape["n_outputFeatures"])
            targets_pred *= self.targetNorm
            predictions *= self.targetNorm

            targets_detector = np.asarray(list(targets.map(lambda x, y: x)))
            targets_detector = np.argmax(targets_detector[:,self.featureShape["windowSize"]*3:], axis=1)

            plotHitsCartesian(predictions, targets_pred, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_hitsOverDetector.png", trackList = track)
            plotCoordinateResiduals_splitDetector(predictions, targets_pred, targets_detector, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_residuals_test.png")
            # plotCoordinateResiduals(predictions_train, targets_train, save=True, figure_name="training_output/plots/" + args.modelName+"_residuals_train.png")
        
        elif self.modelType == "extrapGaussian" or self.modelType == "extrapGaussianDiagonal":
            targets_pred = np.asarray(list(targets.map(lambda x, y: y)))
            targets_pred = targets_pred.reshape(-1, self.featureShape["n_outputFeatures"])
            targets_pred *= self.targetNorm
            predictions *= self.targetNorm
            errors = np.sqrt(predictions[:,3:6]) # First 3 predictions are coordinate predictions. Following are variance and covariance terms
            predictions = predictions[:,0:3]
            predictions *= self.targetNorm
            errors *= self.targetNorm

            targets_detector = np.asarray(list(targets.map(lambda x, y: x[1])))
            targets_detector = targets_detector.reshape(-1, self.featureShape["n_detector"])
            targets_detector = np.argmax(targets_detector, axis=1)

            plotHitsCartesian(predictions, targets_pred, save=True, figure_name="training_output/plots/" + args.modelName+"_hitsOverDetector.png", trackList = track)
            plotCoordinateResiduals_splitDetector(predictions, targets_pred, targets_detector, save=True, figure_name="training_output/plots/" + args.modelName+"_residuals_test.png")
            plot_correlation_with_error(targets, predictions, errors, save=True, figure_name="training_output/plots/" + args.modelName +"_cartesian_correlation.png")
            plot_correlation_with_error_cylindrical(targets, predictions, errors, save=True, figure_name="training_output/plots/" + args.modelName +"_cylindrical_correlation.png")
            plot_residuals_with_error(targets, predictions, errors, save=True, figure_name="training_output/plots/" + args.modelName +"_residuals_scatter.png")
            plot_residuals_with_error_cylindrical(targets, predictions, errors, save=True, figure_name="training_output/plots/" + args.modelName +"_residuals_cylindrical_scatter.png")


            bin_edges = [-1015, -800, -600, -400, -300, -200, -100, 0, 100, 200, 300, 400, 600, 800, 1015]
            plot_stddevs(targets[:,0], predictions[:,0], errors[:,0],bin_edges=bin_edges, save=True, figure_name="training_output/plots/" + args.modelName +"_stddev_compare_x.png")
            plot_stddevs(targets[:,1], predictions[:,1], errors[:,1],bin_edges=bin_edges, save=True, figure_name="training_output/plots/" + args.modelName +"_stddev_compare_y.png")
            plot_stddevs(targets[:,2], predictions[:,2], errors[:,2],bin_edges=bin_edges, save=True, figure_name="training_output/plots/" + args.modelName +"_stddev_compare_z.png")

            targets_rho = np.sqrt(targets[:,0]**2 + targets[:,1]**2)
            pred_rho = np.sqrt(predictions[:,0]**2 + predictions[:,1]**2)
            error = np.sqrt(errors[:,0]**2 + errors[:,1]**2)
            plot_stddevs(targets_rho, pred_rho, error, bin_edges=bin_edges, save=True, figure_name="training_output/plots/" + args.modelName +"_stddev_compare_rho.png")
            del targes_rho, pred_rho, error

            bin_edges = [-3.14, -2, -1, 0, 1, 2, 3.14]
            targets_phi = np.arctan2(targets[:,1], targets[:,0])
            pred_phi = np.arctan2(predictions[:,1], predictions[:,0])
            error = np.sqrt((predictions[:,0]*errors[:,1])**2 + (predictions[:,1]*errors[:,0])**2) / (predictions[:,0]**2+predictions[:,1]**2) #propogate error through arctan
            # Will the wrap around in phi be a problem?
            plot_stddevs(targets_phi, pred_phi, error, bin_edges=bin_edges, save=True, figure_name="training_output/plots/" + args.modelName +"_stddev_compare_phi.png")
            del targets_phi, pred_phi, error


        elif self.modelType == "classify":
            targets = np.asarray(list(targets.map(lambda x, y: y)))
            targets = targets.reshape(-1, self.featureShape["n_outputFeatures"])

            predictions = flatten_extend(predictions)
            targets = flatten_extend(targets)
            
            targets_train = np.asarray(list(targets_train.map(lambda x, y: y)))
            targets_train = targets_train.reshape(-1, self.featureShape["n_outputFeatures"])
            predictions_train = flatten_extend(predictions_train)
            targets_train = flatten_extend(targets_train)

            plotClassifierOutput(predictions, targets, predictions_train, targets_train, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_NNClassifierScore.png")
        elif self.modelType == "param":
            targets = np.asarray(list(targets.map(lambda x, y: y)))
            targets = targets.reshape(-1, self.featureShape["n_outputFeatures"])

            targets *= self.targetNorm
            predictions *= self.targetNorm
            plotParameterResiduals(predictions, targets, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_residuals.png")
            # plotParameterResidualsPercentage(predictions, targets, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_residualsPercentage.png")
            plotParameterScatter(predictions, targets, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_Scatter.png")
            # plotParameter(predictions, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_prediction.png")
            # plotParameter(targets, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_target.png")
        elif self.modelType == "detector":
            targets = np.asarray(list(targets.map(lambda x, y: y)))
            targets = targets.reshape(-1, self.featureShape["n_outputFeatures"])

            targets = np.argmax(targets, axis=1)
            predictions = np.argmax(predictions, axis=1)
            plotConfusionMatrix(targets, predictions, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_ConfusionMatrix.png")
            plotConfusionMatrix(targets, predictions, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_ConfusionMatrix.pdf")

        elif self.modelType == "extrapdirect":
            targets_detector = np.asarray(list(targets.map(lambda x, y: y[1])))
            targets_detector = targets_detector.reshape(-1, self.featureShape["n_detector"])
            targets_detector = np.argmax(targets_detector, axis=1)
            predictions_detector = np.argmax(predictions[1], axis=1)
            plotConfusionMatrix(targets_detector, predictions_detector, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_ConfusionMatrix.png")
            plotConfusionMatrix(targets_detector, predictions_detector, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_ConfusionMatrix.pdf")

            targets_extrap = np.asarray(list(targets.map(lambda x, y: y[0])))
            targets_extrap = targets_extrap.reshape(-1, self.featureShape["n_outputFeatures"])
            targets_extrap *= self.targetNorm
            predictions_extrap = predictions[0]
            predictions_extrap *= self.targetNorm

            plotHitsCartesian(predictions_extrap, targets_extrap, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_hitsOverDetector.png")
            plotCoordinateResiduals(predictions_extrap, targets_extrap, save=True, figure_name="training_output/plots/" + args.modelName+additional_text+"_residuals.png")

def flatten_extend(matrix):
    flat_list = []
    for row in matrix:
        flat_list.extend(row)
    return np.array(flat_list)

def extractJson(line):
    import re
    json_pattern = re.compile(r'\{.*?\}', re.DOTALL)
    # Search for the JSON part in the content
    match = json_pattern.search(line)
    if match:
        json_str = match.group(0)  # Extract the JSON string
        try:
            # Parse the JSON string into a dictionary
            data_options = json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON: {e}")

    return data_options
    


if __name__ == "__main__":
    main()
    # tf.profiler.experimental.stop()