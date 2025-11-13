import pickle
import numpy as np

from array import array
import math
import os
from collections import OrderedDict
import json

from plottingHelpers import *
from defineDataModel import *
from picklingHelpers import *

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--inName",           type = str, default = "NN_3D",      help = "Final training file")
args = parser.parse_args()


def main():

    # read in the training pickle
    trainedDataReader = readTrainedData(pickleName = args.inName)

    # read the main pickle
    dataReader = readData(pickleName = trainedDataReader.getMetaData("inputpickle"), target = trainedDataReader.getMetaData("target"), removeVar =trainedDataReader.getMetaData("removeVar") )

    # lets unscale variables
    pickleName = trainedDataReader.getMetaData("inputpickle").split("/")[-1].replace(".pkl", "")
    trainingName = args.inName.split("/")[-1].replace(".pkl", "")
    scalingVar, scaleFileInfo = readScalingJsonFiles(pickleName)
    # print scalingVar



    # # lets build the inputDict
    lwtnnMap = OrderedDict()

    lwtnnMap["input_sequences"] = []
    lwtnnMap["inputs"]          = []
    lwtnnMap["outputs"]         = []

    print("logScaleVar")
    print(dataReader.getMetaData("logScaleVar"))


    for NNType in dataReader.NNTypes:
        # Lets build the jet rNN info
        if(dataReader.getMetaData(str(NNType))):

            rNNMap = OrderedDict()
            rNNMap["name"] = str(NNType)
            rNNMap["variables"] = []

            for var in dataReader.getMetaData(str(NNType)):
                varInfo = OrderedDict()
                varInfo["name"] = var

                # default values 
                varInfo["offset"] = 0
                varInfo["scale"] = 1

                if(var in scalingVar):
                    varInfo["offset"] = scalingVar[var]["offset"]
                    varInfo["scale"] = scalingVar[var]["scale"]

                rNNMap["variables"].append(varInfo)

            inputKey = "input_sequences"
            if(str(NNType) == "DenseNN" or str(NNType) == "AuxDataNN"):
                inputKey = "inputs"


            lwtnnMap[inputKey].append(rNNMap)





    # Output nodes
    classList = _getNodes(dataReader.getJobType(), dataReader.getPickleType())
    outputDict = OrderedDict()

    outputDict["name"] = "dense_1_0"
    outputDict["labels"] = classList

    lwtnnMap["outputs"].append(outputDict)


    # app_json = json.dumps(lwtnnMap)
    # print(app_json)
    print(json.dumps(lwtnnMap, indent=2))

def _getNodes(jobType, pickleType):
    stringEl = jobType.split("_")
    classList = []
    nodes = 0
    for i in range(stringEl.index("S")+1,len(stringEl)):
        if(stringEl[i] != "E"):
            nodes +=1
            if("ggHMassPoint" == stringEl[i]):
                stringEl[i] = "ggF"
            if("ggHVBFVHMassPoint" == stringEl[i]):
                stringEl[i] = "ggF"

            if("ggH" == stringEl[i]):
                stringEl[i] = "ggF"

            if("regression" in pickleType): stringEl[i] = "qrNN"

            classList.append(stringEl[i])

    return classList


if __name__ == "__main__":
    main()
