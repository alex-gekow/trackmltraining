# import numpy as np
# import itertools
# import pickle
# import argparse
import time
import os
import abc
import commonDefs as CD

from defineModel_base import modelBase

######################
## Tensorflow
######################
class defineModelUser_tf(modelBase):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.layers import Dense, Dropout, Input,Flatten, LeakyReLU

    # call the base constructor
    def __init__(self, dataReader, modelFile):
        super(defineModelUser_tf, self).__init__(dataReader)

        # read the input 
        file = open(modelFile, "r") 

        currNet = ""
        NNArchitectureMap = {}
        for line in file:
            # Skip blank lines 
            if(len(line) < 2):
                continue

            # remove all white space
            cLine = "".join(line.split())

            # update the current network
            if("Network" in cLine):
                sArr = cLine.split("-")
                currNet = sArr[1]
                # clean up
                NNArchitectureMap[currNet] = []
                continue

            # get the layer info
            if('Layer' in cLine):
                layerInfoStr = (cLine.split("-")[1]).split(",")
                layerInfo = {}
                for info in layerInfoStr:
                    key = info.split(':')[0]
                    val = info.split(':')[1]

                    if(self.isfloat(val)):
                        val = float(val)

                    layerInfo[key] = val
                    pass
                # add the layer info into the array
                NNArchitectureMap[currNet].append(layerInfo)
                pass
            pass

        print (NNArchitectureMap)
        self.NNArchitectureMap = NNArchitectureMap

        self.NNTypes = CD.getNNEums()

        self.NNInputs = {}

        self.hasAux = False


    ######################
    ## dNN model - 
    ######################
    def getDenseLayer(self, inputLayer, layerInfo, nameBase):
        #default values
        nLayer = int(layerInfo['Dense'])
        dropoutFrac = 0.0
        activationName = 'tanh'

        gruName = nameBase + "_Dense"
        DropName = nameBase + "_dropout"

        if('Dropout' in layerInfo):
            dropoutFrac = layerInfo['Dropout']

        if('activation' in layerInfo):
            activationName = layerInfo['activation']
            if activationName == "None":
                activationName = None
            if activationName == "LeakyReLU":
                activationName = LeakyReLU(alpha = 0.05)

        channel = self.tf.keras.layers.Dense(nLayer, name = gruName, activation = activationName)(inputLayer)
        if(dropoutFrac > 0): channel = self.tf.keras.layers.Dropout(dropoutFrac, name = DropName)(channel)

        return channel

    def getBatchNormLayer(self, inputLayer, layerInfo, nameBase):
        channel = self.tf.keras.layers.BatchNormalization()(inputLayer)
        return channel

    def getActivationLayer(self, inputLayer, layerInfo, nameBase):
        #default values
        layerType = layerInfo['activation']
       
        if('relu' in layerType):
            channel = self.tf.keras.activations.relu(inputLayer)
        elif('tanh' in layerType):
            channel = self.tf.keras.activations.tanh(inputLayer)
        elif('sigmoid' in layerType):
            channel = self.tf.keras.activations.sigmoid(inputLayer)
        else:
            print ("Cannot recognize the activation type")
            print (layerInfo)
            exit(1)
        return channel

    def getNNLayers(self, channel, NNInfo, nameBase):
        counter = -1
        for layerInfo in NNInfo:
            counter += 1
            if("Dense" in layerInfo):
                channel = self.getDenseLayer(channel, layerInfo, nameBase + str(counter))
            elif("BatchNorm" in layerInfo):
                channel = self.getBatchNormLayer(channel, layerInfo, nameBase + str(counter))
            elif("Activation" in layerInfo):
                channel = self.getActivationLayer(channel, layerInfo, nameBase + str(counter))
            else:
                print ("Cannot recognize the NN type")
                print (nameBase)
                print (NNInfo)
                exit(1)
            pass
        return channel

    def makSubNN(self, NNtype):
        if (NNtype == self.NNTypes.DenseNN): return self.makeSubDenseNN()
        else:
            print("Can't recognize NN Layer")

    def makeSubDenseNN(self):
        keyName = str(self.NNTypes.DenseNN)

        other_inputs = self.tf.keras.layers.Input(shape=(len(self.dataReader.getData(keyName, "train")[0]), ), name="DenseNN") # placeholder
        self.NNInputs[keyName] = other_inputs

        if(keyName not in self.NNArchitectureMap):
            print (keyName + " is asked but architecture not defined")
            exit(1)

        return self.getNNLayers(other_inputs, self.NNArchitectureMap[keyName], keyName)

    def combineddNN(self, nnModelList):
        if(len(nnModelList) == 1):
            combined = nnModelList[0]
            return combined
        else:
            print("Multi NN models not supported right now")
            exit(1)

    def getInputDataLayer(self, NN):
        key = str(NN)
        return self.NNInputs[key]

    #########################
    ## optimizer settings
    #########################
    def getOptimizer(self, optSetting):
        optSetting = optSetting.split("_")
        if(optSetting[0] == "adam"):
            lRate = float(optSetting[1])
            return self.tf.keras.optimizers.Adam(lr=lRate)
        else:
            print("Please reconsider what you are doing..")
            exit(1)          

    def getLossFunction(self, name):
        return self.tf.keras.losses.BinaryCrossentropy(from_logits=False)

    ######################
    ## EDIT HERE TO ADD NEW NN
    ######################
    def checkIfUse(self, NNType):
        key = str(NNType)
        if(not self.dataReader.hasData(key, "train")): return False

        # removeNNList = self.inputArgs.removeNN.split(',')
        # if(key in removeNNList): return False

        return True

    # ######################
    # ## data helpers
    # ######################
    def makeModel(self):
        nnModelList = []

        for NN in self.NNTypes:
            if(not self.checkIfUse(NN)): continue;
            nnModelList.append(self.makSubNN(NN))

        finalLayer =  self.combineddNN(nnModelList)

        print(self.getInputLayer())

        combinedModel = self.tf.keras.Model(inputs=self.getInputLayer(), outputs=finalLayer)
        combinedModel.summary()

        return combinedModel

    def getInputLayer(self):
        layerList = []

        for NN in self.NNTypes:
            print("Checking", str(NN), self.checkIfUse(NN) )
            if(not self.checkIfUse(NN)): continue;
            layerList.append(self.getInputDataLayer(NN))

        return layerList

    def getDataVect(self, dataType):
        dataList = []

        for NN in self.NNTypes:
            if(not self.checkIfUse(NN)): continue;
            key = str(NN)
            dataList.append(self.dataReader.getData(key, dataType))

        return dataList                

    def getData(self, intype, dataType):
        return self.dataReader.getData(str(intype), dataType)    

    def getMetaData(self, intype):
        return self.dataReader.getMetaData(str(intype))    

######################
## qKeras
######################
class defineModelUser_qKeras(defineModelUser_tf):
    import qkeras
    # call the base constructor
    def __init__(self, dataReader, modelFile):
        super(defineModelUser_qKeras, self).__init__(dataReader, modelFile)

    def getqDenseLayer(self, inputLayer, layerInfo, nameBase):
        print ("setup for qDense",layerInfo)
        #default values
        nLayer = int(layerInfo['qDense'])
        nBits = int(layerInfo['bits'])

        channel = self.qkeras.QDense(nLayer,
               kernel_quantizer = 'quantized_bits({},0,alpha=1)'.format(nBits),
               bias_quantizer = 'quantized_bits({},0,alpha=1)'.format(nBits))(inputLayer)

        return channel

    def getActivationLayer(self, inputLayer, layerInfo, nameBase):
        #default values
        if('sigmoid' in layerInfo['activation']):
            return self.tf.keras.layers.Activation('sigmoid')(inputLayer)

        if('quantized_relu' in layerInfo['activation']):
            nBits = int(layerInfo['bits'])
            return self.qkeras.QActivation('quantized_relu({},0)'.format(nBits))(inputLayer)

        return None


    def getNNLayers(self, channel, NNInfo, nameBase):
        counter = -1
        for layerInfo in NNInfo:
            counter += 1
            if("qDense" in layerInfo):
                channel = self.getqDenseLayer(channel, layerInfo, nameBase + str(counter))
            elif("BatchNorm" in layerInfo):
                channel = self.getBatchNormLayer(channel, layerInfo, nameBase + str(counter))
            elif("activation" in layerInfo):
                channel = self.getActivationLayer(channel, layerInfo, nameBase + str(counter))
            else:
                print ("Cannot recognize the NN type")
                print (nameBase)
                print (NNInfo)
                exit(1)
            pass
        return channel






