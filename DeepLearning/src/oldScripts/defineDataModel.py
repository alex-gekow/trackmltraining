import numpy as np
import itertools
import pickle
import argparse
import time
import os
import abc
import glob

import commonDefs as CD
##################################
## base read class
##################################
class dataReadBase:
    """docstring for defineModel"""
    __metaclass__ = abc.ABCMeta

    def __init__(self):
        super(dataReadBase, self).__init__()

        self.metaDataVec = {}
        self.dataVec = {}
        self.dataVec["train"] = {}
        self.dataVec["test"] = {}

        self.NNTypes = CD.getNNEums()

    ## helper to find an index for a value in the list
    ## if not found, return a default
    def findIndex(self, inlist, value):
        index = -1
        try:
            index = inlist.index(value)
        except:
            index = -1

        return index

    def getData(self, intype, dataType):
        intype = str(intype)
        if (dataType not in self.dataVec):          return None
        if (intype not in self.dataVec[dataType]):  return None

        return self.dataVec[dataType][intype]

    def setData(self, intype, dataType, inData):
        self.dataVec[dataType][intype] = inData

    def setMetaData(self, key, val):
        self.metaDataVec[key] = val

    def getDataLen(self, intype, dataType):
        if (dataType not in self.dataVec):          return 0
        if (intype not in self.dataVec[dataType]):  return 0

        return len(self.dataVec[dataType][intype])

    def hasData(self, intype, dataType = "train"):
        dataSet = self.getData(intype, dataType)
        if(dataSet is None): return False

        if(len(dataSet) == 0): return False

        return True

    def getMetaData(self, intype):
        if (intype not in self.metaDataVec): return None
        return self.metaDataVec[intype]

    def hasMetaData(self, intype):
        metadata = self.getMetaData(intype)

        if(metadata is None): return False
        if(len(metadata) == 0): return False

        return True
##################################
## training picking read object
##################################
class readData(dataReadBase):
    def __init__(self, pickleName):
        super(readData, self).__init__()

        self.pickleList = glob.glob(pickleName)
        print(self.pickleList)

        self.readPickle()

    ######################
    ## preprocessing
    ######################
    def readPickle(self):
        print ('reading pickle')
        file = open(self.pickleList[0], 'rb')

        args = (file)
        # Need to check if we are on Andrea's PC and add this arguement set
        # maybe check some enviorment variable
        # args = (file,encoding="latin1")
        self.pickleType           = pickle.load(args)
        self.pickleVersion        = pickle.load(args)

        print("pickleType: ", self.pickleType)
        print("pickleVersion: ", self.pickleVersion)

        # depending on what type of pickle it is
        if("TrackML" in self.pickleType): self.readTrackPickle()

    def readTrackPickle(self):

        def _loadArg(file):
            import sys
            if sys.version_info.major <= 2:
               return pickle.load(file)
            else:
               return pickle.load(file, encoding='latin1')

        print ("Reading Track pickle")
        # Need to check if we are on Andrea's PC and add this arguement set
        # maybe check some enviorment variable
        # args = (file,encoding="latin1")


        index = 0
        for filePath in self.pickleList:
            with open(filePath, 'rb') as fp:
                if(index == 0):
                    pickleType      = _loadArg(fp) # pickleType
                    pickleVersion   = _loadArg(fp) # pickleVersion
                    _               = _loadArg(fp) # rNN
                    _               = _loadArg(fp) # rNN
                    x_train         = _loadArg(fp) # x_train_flat
                    x_test          = _loadArg(fp) # x_test_flat
                    y_train         = _loadArg(fp) #y_train
                    y_test          = _loadArg(fp) #y_test
                    _               = _loadArg(fp) #weight_train
                    _               = _loadArg(fp) #weight_test
                    y_train_old     = _loadArg(fp) #y_train_old
                    y_test_old      = _loadArg(fp) #y_test_old
                else:
                    _               = _loadArg(fp)
                    _               = _loadArg(fp)
                    _               = _loadArg(fp)
                    _               = _loadArg(fp)
                    x_train         = np.concatenate((_loadArg(fp), x_train))
                    x_test          = np.concatenate((_loadArg(fp), x_test))
                    y_train         = np.concatenate((_loadArg(fp), y_train)) 
                    y_test          = np.concatenate((_loadArg(fp), y_test)) 
                    _               = _loadArg(fp)
                    _               = _loadArg(fp)
                    y_train_old     = _loadArg(fp) #y_train_old
                    y_test_old      = _loadArg(fp) #y_test_old
                index += 1

        xyScale = 0.00094 
        zScale  = 0.00033
        roughScale = 0.00344

        def rotateRoughAndScale(X):
            varLength = len(X[0])//3
            xs = X[:,0*varLength:1*varLength]
            ys = X[:,1*varLength:2*varLength]
            zs = X[:,2*varLength:3*varLength]

            for i in range(0, len(xs)):
                flipZ = False
                cos_angle = xs[i][0] * roughScale
                sin_angle = -1 * ys[i][0] * roughScale

                if(zs[i][0] < 0):
                    flipZ = True

                for j in range(0, len(xs[i])):
                    if(flipZ):
                        zs[i][j] = -1 * zs[i][j] * zScale
                    else:
                        zs[i][j] = zs[i][j] * zScale

                    x = (xs[i][j] * cos_angle - ys[i][j] * sin_angle) * xyScale
                    y = (xs[i][j] * sin_angle + ys[i][j] * cos_angle) * xyScale

                    xs[i][j] = x
                    ys[i][j] = y

            X = np.concatenate([xs, ys, zs], axis=1)
            return X

        varLength = len(x_test[0])//3
        combinedScale = xyScale * roughScale
        x_test[:,0*varLength:1*varLength] = x_test[:,0*varLength:1*varLength] * combinedScale
        x_test[:,1*varLength:2*varLength] = x_test[:,1*varLength:2*varLength] * combinedScale
        x_test[:,2*varLength:3*varLength] = x_test[:,2*varLength:3*varLength] * zScale

        x_train[:,0*varLength:1*varLength] = x_train[:,0*varLength:1*varLength] * combinedScale
        x_train[:,1*varLength:2*varLength] = x_train[:,1*varLength:2*varLength] * combinedScale
        x_train[:,2*varLength:3*varLength] = x_train[:,2*varLength:3*varLength] * zScale

        print(x_test[0])
        print(x_train[0])
        self.dataVec = {}
        self.dataVec["train"] = {}
        self.dataVec["train"][str(self.NNTypes.DenseNN)]    = x_train
        self.dataVec["train"]["y"]                          = y_train_old


        self.dataVec["test"] = {}
        self.dataVec["test"][str(self.NNTypes.DenseNN)]    = x_test
        self.dataVec["test"]["y"]                          = y_test_old


        self.metaDataVec = {}

        # self.printInfo()





    def getJobType(self): return self.jobType

    def getPickleType(self): return self.pickleType

    def unscaleInputVar(self, varScaleDict):

        # get all the list of variables to 
        varList = ["extraVar"]
        for NN in self.NNTypes: varList.append(str(NN))

        def _scaleHelper(inData, varName, dictKey, varScaleDict):
            slc = inData[inData != -999]

            # print("----------- before -----------", varType)
            # print(inData)

            m   =  varScaleDict[dictKey]['mean']
            s   =  varScaleDict[dictKey]['sd']
            # print "Uscale: ", varName, m, s
            slc *= s
            slc += m

            # print "DictKey: ", dictKey
            # print self.getMetaData("logScaleVar")
            if(dictKey in self.getMetaData("logScaleVar")):
                slc = np.exp(slc)
                # print "exponentiate ", varName

            inData[inData != -999] = slc.astype('float32')


            # print("----------- after -----------", varType)
            # print(inData)
            return inData



        # loop over all types of datasets
        for varType in varList:
            # check if we have variable info
            if(not self.hasMetaData(varType)): continue

            cList = self.getMetaData(varType)

            dataTest  = self.getData(varType, "test")
            dataTrain = self.getData(varType, "train")
            dim = np.shape(np.shape(dataTest))[0]

            # print("----------- before -----------", varType)
            # print(dataTrain)


            # loop over all the variables in the sent
            i = -1
            for var in cList:
                i += 1 

                # check if unfolded
                lastV = var.split("_")
                dictKey = var
                if(lastV[-1].isdigit()):
                    # print(lastV[:-1])
                    dictKey = "_".join(lastV[:-1])

                # print "Checking var", var, dictKey, i
                # if(i == 0): print varScaleDict
                # print self.getMetaData("logScaleVar")

                if(not (dictKey in varScaleDict)): continue
                # print "Scaling var: ", dictKey
                # extra the test and train
                trainList = []
                testList = []
                if(dim == 3):
                    dataTrain[:, :, i] = _scaleHelper(dataTrain[:, :, i], var, dictKey, varScaleDict)
                    dataTest [:, :, i] = _scaleHelper(dataTest [:, :, i], var, dictKey, varScaleDict)
                else:
                    dataTrain[:, i] = _scaleHelper(dataTrain[:, i], var, dictKey, varScaleDict)
                    dataTest [:, i] = _scaleHelper(dataTest [:, i], var, dictKey, varScaleDict)


            # print("----------- after -----------", varType)
            # print(dataTrain)

            self.setData(varType, "test" , dataTest)
            self.setData(varType, "train", dataTrain)



        if(self.target in varScaleDict):
            # print("Unscaling target", self.target)

            dataTest  = self.getData("y", "test")
            dataTrain = self.getData("y", "train")

            dataTrain = _scaleHelper(dataTrain, self.target, self.target, varScaleDict)
            dataTest  = _scaleHelper(dataTest , self.target, self.target, varScaleDict)

            self.setData("y", "test" , dataTest)
            self.setData("y", "train", dataTrain)


    def getAuxData(self, varList, dataType):
        if(self.hasData("AuxDataNN", dataType)): 
            print("Found aux data for ", dataType)
            return self.getData("AuxDataNN", dataType)


        ## check if var exits and keep the index
        varIndex = []
        for varName in varList:
            index = self.findIndex(self.getMetaData("DenseNN"), varName)
            if(index != -1):
                varIndex.append(index)
                print("Found index for ", varName, " ", index)
            else:
                print("Can't find index for ", varName)

        # extra only the ones that we want
        dataset = self.getData("DenseNN", dataType)[:, varIndex]

        ## set the data
        self.setData("AuxDataNN", dataType, dataset)

        # return our data
        return self.getData("AuxDataNN", dataType)



##################################
## output from training output
##################################
class readTrainedData(dataReadBase):
    def __init__(self, pickleName):
        super(readTrainedData, self).__init__()
        self.pickleName         = pickleName
        self.readPickle()

    ######################
    ## preprocessing
    ######################
    def readPickle(self):
        print ('reading trained pickle')
        file = open(self.pickleName, 'rb')

        def _loadArg(file):
            import sys
            if sys.version_info.major <= 2:
                return pickle.load(file)
            else:
                return pickle.load(file, encoding = "latin1")


        self.metaDataVec["jobType"]             = _loadArg(file)


        if(self.metaDataVec["jobType"] == "Adversarial"):
            print ("Reading Adversarial")
            self.metaDataVec["epochs_preTrainD"]    = _loadArg(file)
            self.metaDataVec["epochs_preTrainR"]    = _loadArg(file)
            self.metaDataVec["epochNum"]            = _loadArg(file)
            self.metaDataVec["optimizer_D"]         = _loadArg(file)
            self.metaDataVec["optimizer_R"]         = _loadArg(file)
            self.metaDataVec["optimizer_DfR"]       = _loadArg(file)
            self.metaDataVec["loss"]                = _loadArg(file)
            self.metaDataVec["weights"]             = _loadArg(file)
            self.metaDataVec["weightType"]          = _loadArg(file)
            self.metaDataVec["inputpickle"]         = _loadArg(file)
            self.metaDataVec["cVal"]                = _loadArg(file)
            self.metaDataVec["lamVal"]              = _loadArg(file)

            self.dataVec["train"]["yhatClass_Pre"]  = _loadArg(file)
            self.dataVec["test"] ["yhatClass_Pre"]  = _loadArg(file)
            self.dataVec["train"]["yhatReg_Pre"]    = _loadArg(file)
            self.dataVec["test"] ["yhatReg_Pre"]    = _loadArg(file)

            self.dataVec["train"]["yhatClass_Post"] = _loadArg(file)
            self.dataVec["test"] ["yhatClass_Post"] = _loadArg(file)
            self.dataVec["train"]["yhatReg_Post"]   = _loadArg(file)
            self.dataVec["test"] ["yhatReg_Post"]   = _loadArg(file)
            self.metaDataVec["losses"]              = _loadArg(file)


        else:
            self.metaDataVec["epochNum"]            = _loadArg(file)
            self.metaDataVec["optimizer"]           = _loadArg(file)
            self.metaDataVec["loss"]                = _loadArg(file)
            self.metaDataVec["inputpickle"]         = _loadArg(file)
            self.metaDataVec["weights"]             = _loadArg(file)
            self.dataVec["train"]["yhat"]           = _loadArg(file)
            self.dataVec["test"] ["yhat"]           = _loadArg(file)
            self.metaDataVec["histLoss"]            = _loadArg(file)
            self.metaDataVec["histValLoss"]         = _loadArg(file)
            self.metaDataVec["target"]              = _loadArg(file)
            self.metaDataVec["removeVar"]           = _loadArg(file)
            self.metaDataVec["logScaleVar"]         = []


    def unscaleTargetVar(self, varScaleDict):

        def _scaleHelper(inData, varName, varScaleDict):
            slc = inData[inData != -999]


            m   =  varScaleDict[varName]['mean']
            s   =  varScaleDict[varName]['sd']

            slc *= s
            slc += m
            if(varName in self.getMetaData("logScaleVar")):
                slc = np.exp(slc)

            inData[inData != -999] = slc.astype('float32')

            return inData


        if(self.getMetaData("target") in varScaleDict):
            # print("Unscaling target", self.target)

            dataTest  = self.getData("yhat", "test")
            dataTrain = self.getData("yhat", "train")

            dataTrain = _scaleHelper(dataTrain, self.getMetaData("target"), varScaleDict)
            dataTest  = _scaleHelper(dataTest , self.getMetaData("target"), varScaleDict)

            self.setData("yhat", "test" , dataTest)
            self.setData("yhat", "train", dataTrain)



