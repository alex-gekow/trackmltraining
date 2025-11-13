import sys
import pickle 
from plottingUtils import * # import matplotlib before tensorflow
from NNTraining import LoadAndTrainModel
import tensorflow as tf
import numpy as np
import os, sys
import argparse 
# import lossFunctions
import learningRates
from os.path import splitext
import json
from models_tf import MLP
import tensorflow_datasets as tfds
import onnx
import onnxruntime as ort

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        
tf.keras.backend.clear_session()
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

modelChoices = ["extrap", "param", "detector", "classify"]

# should we get window size directly from the training data?
parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input", type=str, default='/usatlas/u/agekow/trackingPickles/formatted/', help="file path to tdData data")
parser.add_argument("--epochs", type=int, default=100, help="number of epochs to train for")
parser.add_argument("--batch", type=int, default=2048, help="batch size")
parser.add_argument("--modelName", type=str, required=True, help="output name for trained model")
parser.add_argument("--retrain", action='store_true', help="retrain an already existing model")
parser.add_argument("--forceAllEpochs", action='store_true', help="force training for all epochs")
parser.add_argument("--nTracks", type=int, required=False, default=-1, help="To make the datasize smaller")
parser.add_argument("--verboseLevel", type=int, required=False, default=1, help="Verbose Level")
parser.add_argument("--learningRate", type=float, required=False, default=0.01, help="Learning Rate")
parser.add_argument("--NNType", type=str, required=False, default="nom", help="some control to pick nn")

parser.add_argument("-t", "--modelType", type=str, required=True, help=f"choose from {modelChoices}")

args = parser.parse_args()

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
    training_data, testing_data, _, _ = ModelPrep.loadData(args.input)
    ModelPrep.getFeatureShape(training_data)
    print("got feature shape")
    training_data = training_data.batch(args.batch)
    testing_data = testing_data.batch(args.batch)



#     model =  tf.keras.models.load_model('/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/DeepLearning/training_output/trained_models/trained_models/Extrap_v45.keras')

#     predictions = model.predict(testing_data)
#     testing_data = testing_data.unbatch()

#     track = [np.asarray([ [ 15.429447 , 30.96154 , -36.983334 ],
# [ 43.08531 , 86.34827 , -200.35 ],
# [ 54.029305 , 108.27856 , -265.0 ],
# [ 70.38282 , 141.04745 , -361.625 ],
# [ 78.00971 , 156.26811 , -406.50546 ],
# [ 100.10727 , 200.44302 , -536.837 ],
# [ 110.57219 , 221.37196 , -598.62445 ],
# [ 133.45117 , 267.04626 , -733.3727 ],
# [ 264.11185 , 527.39935 , -1501.285 ],
# [ 296.41403 , 591.7345 , -1691.285 ],
# [ 181.94199 , 363.78244 , -1018.35657 ]] )]

#     track += [np.asarray([[ 15.429447 , 30.96154 , -36.983334 ],
# [ 43.08531 , 86.34827 , -200.35 ],
# [ 54.029305 , 108.27856 , -265.0 ],
# [ 70.38282 , 141.04745 , -361.625 ],
# [ 78.00971 , 156.26811 , -406.50546 ],
# [ 100.10727 , 200.44302 , -536.837 ],
# [ 110.57219 , 221.37196 , -598.62445 ],
# [ 133.45117 , 267.04626 , -733.3727 ],
# [ 181.98148 , 363.74277 , -1015.97266 ],
# [ 264.61325 , 528.4493 , -1501.285 ],
# [ 293.3693 , 585.3148 , -1691.285 ],
# [ 351.90875 , 700.79724 , -1947.715 ],
# [ 376.44937 , 749.54956 , -2226.285 ]])]


#     print(track)

#     predictions_training = model.predict(training_data)
#     training_data = training_data.unbatch()
#     ModelPrep.PredictAndPlot(predictions, testing_data, predictions_training, training_data, track)

    model =  tf.keras.models.load_model('/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/DeepLearning/training_output/trained_models/HTClassification_v6.keras')
    predictions_training = model.predict(training_data)
    training_data = training_data.unbatch()

    index = 0
    printed = 0
    for data in training_data:
        if((data[1] == 1) and (predictions_training[index]< 0.01)):
            print(data)
            print(predictions_training[index])
            # print(index)
                # exit(1)
            print(index)
            printed += 1
            # exit(1)

        if(printed > 3):
            exit(1)

        index += 1

    # model =  tf.keras.models.load_model('/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/DeepLearning/training_output/trained_models/HTParamEstimation_v6.keras')
    # predictions_training = model.predict(training_data)
    # training_data = training_data.unbatch()

    # index = 0
    # for data in training_data:
    #     trueList = data[1] * np.array([0.001, 5.0, 3.15, 2.0, 200.0])
    #     predList = predictions_training[index]* np.array([0.001, 5.0, 3.15, 2.0, 200.0])
    #     if(abs(trueList[1]-predList[1]) > 0.3 ):
    #         print(data[0])
    #         print(trueList[1], predList[1])
    #         print(index)
    #         # exit(1)
    #     index += 1
        # if(np.argmax(predictions_training[index]) != np.argmax(data[1])):
        # if(index < 30):
        #     print("---------------------")
        #     print("index", index)
        #     print("input", data[0])
        #     print("actal data", np.argmax(data[1]))
        #     print("pred data", np.argmax(predictions_training[index]))
        #     # exit(1)
        # if(index > 30):
        #     break
        # index += 1
            # exit(1)

    # model =  tf.keras.models.load_model('/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/DeepLearning/training_output/trained_models/HTExtrapDetector_v6.keras')
    # predictions_training = model.predict(training_data)
    # training_data = training_data.unbatch()

    # index = 0
    # for data in training_data:
    #     # if(np.argmax(predictions_training[index]) != np.argmax(data[1])):
    #     if(index < 30):
    #         print("---------------------")
    #         print("index", index)
    #         print("input", data[0])
    #         print("actal data", np.argmax(data[1]))
    #         print("pred data", np.argmax(predictions_training[index]))
    #         # exit(1)
    #     if(index > 30):
    #         break
    #     index += 1
    #         # exit(1)


    # scale = np.array([1015, 1015, 3000])
    # targets_pred = np.asarray(list(testing_data.map(lambda x, y: y)))
    # targets_pred = targets_pred.reshape(-1, 3)
    # targets_pred *= scale
    # predictions *= scale

    # for i in range(len(targets_pred)):
    #     diff = predictions[i] - targets_pred[i]
    #     # print(predictions[i])
    #     # print(targets_pred[i])
    #     # if(i > 2):
    #         # break
    #     # print(diff[2])
    #     if(abs(diff[2]) > 100):
    #         print(i)
    #         break
    # index = 0
    # indexOfChoice = 5240
    # for j in testing_data:
    #     # print(predictions[index])
    #     # print(j[1])
    #     # print()

    #     diff = (predictions[index]-j[1]*scale) 
    #     # print(predictions[index])
    #     # print(j[1]*scale)
    #     # if(abs(diff[2]) > 100):
    #     if(index >=5238 and index <= 5241):
    #         print("---------------------------------------------")
    #         print("Diff ", diff)
    #         print("input 1 ", np.asarray(j[0][0]*scale))
    #         print("input 2 ", np.argmax(j[0][1]))
    #         print("prediction ", predictions[index])
    #         print("target ", j[1]*scale)
    #         print("index ", index)
    #     if(index > (indexOfChoice+10)):
    #         break
    #     # if(index > 2):
    #         # break
    #     index += 1




    # onnx_model_extrap = onnx.load("/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/DeepLearning/training_output/trained_models/trained_models/Extrap_v45.onnx")
    # onnx.checker.check_model(onnx_model_extrap)
    # print('Model :\n\n{}'.format(onnx.helper.printable_graph(onnx_model_extrap.graph)))

    # ort_sess = ort.InferenceSession('/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/DeepLearning/training_output/trained_models/trained_models/Extrap_v45.onnx', providers=[ 'CPUExecutionProvider'])
    # import tensorflow_datasets as tfds
    # print("----------------------------")
    # data = tfds.as_numpy(training_data)
    # for ex in data:
    #     print("size" , len(ex[0]))
    #     print(ex)
    #     # print(ex[0][0][0])
    #     # print(np.argmax(ex[0][1][0]))
    #     # print(ex[1])
    #     # outputs = ort_sess.run(None, {'input_1': [ex[0][0][0].astype(np.float32)], 'input_2': [ex[0][1][0].astype(np.float32)]})
    #     # print(cData[1])
    #     # print(outputs)
    #     break



    # onnx_model = onnx.load("/usatlas/u/sabidi/usatlasdata/Tracking/TrackMLTraining/DeepLearning/training_output/trained_models/ExtrapDetectorHT_v5.onnx")
    # # onnx.checker.check_model(onnx_model)
    # # print('Model :\n\n{}'.format(onnx.helper.printable_graph(onnx_model.graph)))

    # ort_sess = ort.InferenceSession('/usatlas/u/sabidi/usatlasdata/Tracking/TrackMLTraining/DeepLearning/training_output/trained_models/ExtrapDetectorHT_v5.onnx', providers=[ 'CPUExecutionProvider'])
    # import tensorflow_datasets as tfds
    # # print("----------------------------")
    # data = tfds.as_numpy(training_data)
    # # print(data)
    # for ex in data:
    #     # `{'image': np.array(shape=(28, 28, 1)), 'labels': np.array(shape=())}`
    #     # print(ex[0][0][0])
    #     # cData = ex[0]

    #     # ex[0][0][0] = [-82.8498/1015, -31.73  /1015, -747/3000.]
    #     # ex[0][0][1] = [-155.427/1015, -59.5902/1015, -1362.5/3000.]
    #     # ex[0][0][2] = [-219.636/1015, -84.2812/1015, -1907.5/3000.]

    #     print("size" , len(ex[0]))
    #     for i in range(len(ex[0])):

    #         # print("Input --------- ")
    #         # print(ex[0][0])
    #         # print(ex[1][0])
    #         outputs = ort_sess.run(None, {'input_1': [ex[0][i].astype(np.float32)]})
    #         # print(cData[1])

    #         # print("Output detector --------- ")
    #         # print(outputs)
    #         if(np.argmax(outputs) != np.argmax(ex[1][i])):
    #             print("Input --------- ")
    #             print(ex[0][i-7], np.argmax(ex[1][i-7]))
    #             print(ex[0][i-6], np.argmax(ex[1][i-6]))
    #             print(ex[0][i-5], np.argmax(ex[1][i-5]))
    #             print(ex[0][i-4], np.argmax(ex[1][i-4]))
    #             print(ex[0][i-3], np.argmax(ex[1][i-3]))
    #             print(ex[0][i-2], np.argmax(ex[1][i-2]))
    #             print(ex[0][i-1], np.argmax(ex[1][i-1]))
    #             print(ex[0][i], np.argmax(ex[1][i]))
    #             print(ex[0][i+1], np.argmax(ex[1][i+1]))
    #             print(ex[0][i+2], np.argmax(ex[1][i+2]))
    #             print(ex[0][i+3], np.argmax(ex[1][i+3]))
    #             print()
    #             print("predicted", np.argmax(outputs), "real", np.argmax(ex[1][i]))
    #             print("outputs --------- ")
    #             print(outputs)
    #             break


        # outputs_pred = ort_sess_extrap.run(None, {'input_1': [ex[0][0].astype(np.float32)], 'input_2': outputs[0].astype(np.float32)})

        # print("Output hit --------- ")
        # print("x", outputs_pred[0][0][0]*1015)
        # print("y", outputs_pred[0][0][1]*1015)
        # print("z", outputs_pred[0][0][2]*3000)


        # outputs_argMax = outputs
        # print(outputs_argMax[0][0][0])

        # for i in range(len(outputs_argMax[0][0])):
        #     outputs_argMax[0][0][i] = 0

        # outputs_argMax[0][0][maxElement] = 1

        # outputs_pred = ort_sess_extrap.run(None, {'input_1': [ex[0][0].astype(np.float32)], 'input_2': outputs_argMax[0].astype(np.float32)})

        # print("Output hit with argMax --------- ")
        # print(outputs_argMax)
        # print("x", outputs_pred[0][0][0]*1015)
        # print("y", outputs_pred[0][0][1]*1015)
        # print("z", outputs_pred[0][0][2]*3000)

    # onnx_model_extrap = onnx.load("/usatlas/u/sabidi/usatlasdata/Tracking/TrackMLTraining/DeepLearning/training_output/trained_models/ClassificationHT_v5.onnx")
    # onnx.checker.check_model(onnx_model_extrap)
    # print('Model :\n\n{}'.format(onnx.helper.printable_graph(onnx_model_extrap.graph)))

    # ort_sess = ort.InferenceSession('/usatlas/u/sabidi/usatlasdata/Tracking/TrackMLTraining/DeepLearning/training_output/trained_models/ClassificationHT_v5.onnx', providers=[ 'CPUExecutionProvider'])
    # import tensorflow_datasets as tfds
    # print("----------------------------")
    # data = tfds.as_numpy(training_data)
    # # print(data)
    # index = 0
    # for ex in data:
    #     # `{'image': np.array(shape=(28, 28, 1)), 'labels': np.array(shape=())}`
    #     print(ex[0][0])
    #     # cData = ex[0]
    #     # print(ex[0][0][0])
    #     # print(ex[0][1][0])
    #     outputs = ort_sess.run(None, {'input_1': [ex[0][0].astype(np.float32)]})
    #     # print(cData[1])
    #     print(outputs)
    #     index += 1
    #     if(index > 5):
    #         break



 

if __name__ == "__main__":
    main()