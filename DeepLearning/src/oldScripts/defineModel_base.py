import time
import os
import abc
import commonDefs as CD

###################################
# Abstract class that defines the 
# interface and the some helper function
###################################
class modelBase:
    """docstring for defineModel"""
    __metaclass__ = abc.ABCMeta

    def __init__(self, dataReader):
        super(modelBase, self).__init__()
        self.dataReader = dataReader

    ######################
    ## preprocessing
    ######################

    ## helper to find an index for a value in the list
    ## if not found, return a default
    def findIndex(self, inlist, value):
        index = -1
        try:
            index = inlist.index(value)
        except:
            index = -1

        return index


    ######################
    ## data helpers
    ######################
    @abc.abstractmethod
    def makeModel(self):
        pass
    
    @abc.abstractmethod
    def getDataVect(self, dataType):
        pass 

    def getJobType(self):
        return self.dataReader.getJobType()

    def getPickleType(self):
        return self.dataReader.getPickleType()

    @abc.abstractmethod
    def getLossFunction(self, name):
        pass

    def str_to_bool(self, s):
        if s == 'True':
             return True
        elif s == 'False':
             return False

    # helper
    def isfloat(self, value):
      try:
        float(value)
        return True
      except ValueError:
        return False
