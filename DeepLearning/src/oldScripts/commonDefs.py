##################################
## NN Enums
##################################
def Enum(*names):
   ##assert names, "Empty enums are not supported" # <- Don't like empty enums? Uncomment!

    def cmp(a,b):
        if a < b: return -1
        if b < a: return 1
        return 0

    class EnumClass(object):
        __slots__ = names
        def __iter__(self):        return iter(constants)
        def __len__(self):         return len(constants)
        def __getitem__(self, i):  return constants[i]
        def __repr__(self):        return 'Enum' + str(names)
        def __str__(self):         return 'enum ' + str(constants)

    class EnumValue(object):
        __slots__ = ('__value')
        def __init__(self, value): self.__value = value
        Value = property(lambda self: self.__value)
        EnumType = property(lambda self: EnumType)
        def __hash__(self):        return hash(self.__value)
        def __cmp__(self, other):
            # C fans might want to remove the following assertion
            # to make all enums comparable by ordinal value {;))
            assert self.EnumType is other.EnumType, "Only values from the same enum are comparable"
            return cmp(self.__value, other.__value)
        def __lt__(self, other):   return self.__cmp__(other) < 0
        def __eq__(self, other):   return self.__cmp__(other) == 0
        def __invert__(self):      return constants[maximum - self.__value]
        def __nonzero__(self):     return bool(self.__value)
        def __repr__(self):        return str(names[self.__value])

    maximum = len(names) - 1
    constants = [None] * len(names)
    for i, each in enumerate(names):
        val = EnumValue(i)
        setattr(EnumClass, each, val)
        constants[i] = val
    constants = tuple(constants)
    EnumType = EnumClass()
    return EnumType


def getNNEums():
    return Enum("DenseNN")


def commonPlot(y_train, y_test, predictions_train, predictions, history, saveDir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, roc_auc_score
    import NetworkEvaluationPlots as NEP
    import os
    import numpy as np


    fpr, tpr, _ = roc_curve(y_test, predictions)
    # roc_auc = roc_auc_score(y_test, predictions)


    if(history):
        NEP.plotAccLoss(history)
        plt.savefig(os.path.join(saveDir,'qDNN_AccLoss.png'))


    plt.figure()
    plt.rcParams['figure.figsize'] = [5, 3]
    plt.rcParams['figure.dpi'] = 100 # 200 e.g. is really fine, but slower

    nBins = 50.
    edges = np.linspace(0, 1, 50)

    # plot the test
    n, bins, patches = plt.hist(predictions[y_test==0], edges, density=True, facecolor='g', alpha=0.75, label='Fake')
    n, bins, patches = plt.hist(predictions[y_test==1], edges, density=True, facecolor='r', alpha=0.75, label='True')

    # plot the train
    lenTrain = len(predictions_train[y_train==0])
    y, _ = np.histogram(predictions_train[y_train==0], edges)
    x = [(edges[i] + edges[i+1])/2 for i in range(0, len(edges)-1)]
    y = [y[i]/(1/nBins * lenTrain) for i in range(0, len(y))]
    plt.scatter(x, y, color="xkcd:jade")


    lenTrain = len(predictions_train[y_train==1])
    y, _ = np.histogram(predictions_train[y_train==1], edges)
    x = [(edges[i] + edges[i+1])/2 for i in range(0, len(edges)-1)]
    y = [y[i]/(1/nBins * lenTrain) for i in range(0, len(y))]
    plt.scatter(x, y, color="xkcd:scarlet")

    n, bins, patches = plt.hist(predictions_train[y_train==0], edges, density=True, facecolor='g', alpha=0.75, label='Fake')
    n, bins, patches = plt.hist(predictions_train[y_train==1], edges, density=True, facecolor='r', alpha=0.75, label='True')

    plt.ylabel('Events')
    plt.xlabel('NN score')
    plt.title('Keras model')
    plt.yscale('log')
    plt.grid(True)
    # show the legend
    plt.legend()
    plt.savefig(os.path.join(saveDir,'qDNN.png'))
