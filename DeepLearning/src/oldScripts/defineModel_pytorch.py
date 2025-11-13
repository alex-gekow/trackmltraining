import time
import os
import abc
import commonDefs as CD
from defineModel_base import modelBase
import torch
import brevitas.nn as qnn
from brevitas.quant import Int8Bias as BiasQuant
from brevitas.quant import ShiftedUint8ActPerTensorFloat as ActQuant

######################
## pyTorch
######################
class defineModelUser_pyTorch(modelBase):
    # import brevitas.nn as qnn
    # from brevitas.quant import Int8Bias as BiasQuant
    # call the base constructor
    def __init__(self, dataReader, modelFile):
        super(defineModelUser_pyTorch, self).__init__(dataReader)

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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



    def makeModel(self):
        keyName = str(self.NNTypes.DenseNN)
        model = torchModel(self.NNArchitectureMap, len(self.dataReader.getData(keyName, "train")[0]))
        model.to(self.device)
        return model
    
    def getDataVect(self, dataType):
        dataMap = {}
        dataMap["X"] = torch.from_numpy(self.dataReader.getData(str(self.NNTypes.DenseNN), dataType, )).to(self.device)
        dataMap["Y"] = torch.from_numpy(self.dataReader.getData("y", dataType)).float().to(self.device)

        return dataMap 

    def getLossFunction(self, name):
        return torch.nn.BCELoss()
        
    def getOptimizer(self, modelParam, name):
        return torch.optim.SGD(modelParam, lr = 0.1)

class torchModel(torch.nn.Module):
    def __init__(self, NNMap, inputSize):
        super(torchModel, self).__init__()

        self.layerList = []

        index = 0
        inSize = inputSize
        for layer in NNMap["DenseNN"]:
            cLayer = "None"
            if "Dense" in layer:
                outSize = int(layer["Dense"])
                cLayer = torch.nn.Linear(inSize, outSize)
                setattr(self, 'layer' + str(index), cLayer)
                inSize = outSize
            elif "BatchNorm" in layer:
                cLayer = torch.nn.BatchNorm1d(inSize)
                setattr(self, 'BatchNorm' + str(index), cLayer)
            elif "activation" in layer:
                if(layer["activation"] == "relu"): 
                    cLayer = torch.nn.ReLU()
                    setattr(self, 'ReLU' + str(index), cLayer)
                elif(layer["activation"] == "sigmoid"): 
                    cLayer = torch.nn.Sigmoid()
                    setattr(self, 'sigmoid' + str(index), cLayer)
                else: 
                    print("Cannot recognize activation type")
                    print(layer)
                    exit(1)
            else:
                print("Cannot recognize layer type")
                print(layer)
                exit(1)

            self.layerList.append(cLayer)
            index += 1

    def forward(self, x):
        # apply all the layers
        out = x
        for layer in self.layerList:
            out = layer(out)            
        return out
        


######################
## brevitas
######################
class defineModelUser_brevitas(modelBase):
    # import brevitas.nn as qnn
    # from brevitas.quant import Int8Bias as BiasQuant
    # call the base constructor
    def __init__(self, dataReader, modelFile):
        super(defineModelUser_brevitas, self).__init__(dataReader)

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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



    def makeModel(self):
        keyName = str(self.NNTypes.DenseNN)
        model = brevitasModel(self.NNArchitectureMap, len(self.dataReader.getData(keyName, "train")[0]))
        model.to(self.device)
        return model
    
    def getDataVect(self, dataType):
        dataMap = {}
        dataMap["X"] = torch.from_numpy(self.dataReader.getData(str(self.NNTypes.DenseNN), dataType, )).to(self.device)
        dataMap["Y"] = torch.from_numpy(self.dataReader.getData("y", dataType)).float().to(self.device)

        return dataMap 

    def getLossFunction(self, name):
        return torch.nn.BCELoss()
        
    def getOptimizer(self, modelParam, name):
        return torch.optim.SGD(modelParam, lr = 0.1)


class brevitasModel(torch.nn.Module):
    def __init__(self, NNMap, inputSize):
        super(brevitasModel, self).__init__()

        self.layerList = []

        index = 0
        inSize = inputSize
        for layer in NNMap["DenseNN"]:
            cLayer = "None"
            if "qDense" in layer:
                outSize = int(layer["qDense"])
                bits = int(layer["bits"])
                cLayer = qnn.QuantLinear(inSize, outSize, bias=True, weight_bit_width=bits, bias_quant=BiasQuant, input_quant=ActQuant, output_quant=ActQuant, return_quant_tensor=True)
                setattr(self, 'layer' + str(index), cLayer)
                inSize = outSize
            elif "Identity" in layer:
                bits = int(layer["bits"])
                cLayer = qnn.QuantIdentity(bit_width=bits, return_quant_tensor=True)
                setattr(self, 'Identity' + str(index), cLayer)
            elif "activation" in layer:
                if(layer["activation"] == "qrelu"): 
                    bits = int(layer["bits"])
                    cLayer = qnn.QuantReLU(bit_width=bits, return_quant_tensor=True)
                    setattr(self, 'ReLU' + str(index), cLayer)
                elif(layer["activation"] == "qsigmoid"): 
                    bits = int(layer["bits"])
                    cLayer = qnn.QuantSigmoid(bit_width=bits)
                    setattr(self, 'sigmoid' + str(index), cLayer)
                elif(layer["activation"] == "relu"): 
                    cLayer = torch.nn.ReLU()
                    setattr(self, 'ReLU' + str(index), cLayer)
                elif(layer["activation"] == "sigmoid"): 
                    cLayer = torch.nn.Sigmoid()
                    setattr(self, 'sigmoid' + str(index), cLayer)
                else: 
                    print("Cannot recognize activation type")
                    print(layer)
                    exit(1)
            else:
                print("Cannot recognize layer type")
                print(layer)
                exit(1)

            self.layerList.append(cLayer)
            index += 1

    def forward(self, x):
        # apply all the layers
        out = x
        for layer in self.layerList:
            out = layer(out)            
        return out

