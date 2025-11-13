import os
import argparse
import time
import defineDataModel 
import commonDefs as CD

import torch 
import numpy as np
import brevitas.nn as qnn
from brevitas.quant import Int8Bias as BiasQuant

parser = argparse.ArgumentParser()
parser.add_argument("--inputFile",          type=str,                  required=True)
parser.add_argument("--outputName",         type=str,                  required=True)
# parser.add_argument("--modelFile",          type=str,                  required=True)
# parser.add_argument("--epochs",             type=int, default=250,                          help="number of epochs to train for")
# parser.add_argument("--batch",              type=int, default=128,                          help="batch size to trian with")
# parser.add_argument("--forceAllEpoch",                default = False, action='store_true', help = "Force the training to run for all epochs")
# parser.add_argument("--optimizer",         type = str, default = "adam_0.0002",                  help = "Optimizer")


args = parser.parse_args()

saveDir = 'TrainedNN/dNN/DNN_{}'.format(args.outputName)
if not os.path.exists(saveDir):
    os.makedirs(saveDir)

class MLPLayer(torch.nn.Module):
    def __init__(self,):
        super(MLPLayer, self).__init__()
        self.input_size     = 24
        
        # self.fc1            = torch.nn.Linear(self.input_size, 64)
        # self.relu1          = torch.nn.ReLU()
        
        # self.fc2            = torch.nn.Linear(64, 32)
        # self.relu2          = torch.nn.ReLU()

        # self.fc3            = torch.nn.Linear(32, 1)

        # self.sigmoid        = torch.nn.Sigmoid()
        self.quant_inp = qnn.QuantIdentity(bit_width=8, return_quant_tensor=True)
        self.fc1   = qnn.QuantLinear(self.input_size, 64, bias=True, weight_bit_width=4, bias_quant=BiasQuant, return_quant_tensor=True)
        self.relu1 = qnn.QuantReLU(bit_width=4, return_quant_tensor=True)

        self.fc2   = qnn.QuantLinear(64, 32, bias=True, weight_bit_width=4, bias_quant=BiasQuant, return_quant_tensor=True)
        self.relu2 = qnn.QuantReLU(bit_width=4, return_quant_tensor=True)

        self.fc3   = qnn.QuantLinear(32, 1, bias=True, weight_bit_width=4, bias_quant=BiasQuant, return_quant_tensor=True)
        self.sigmoid = qnn.QuantSigmoid(bit_width=4)



    def forward(self, x):
        out = self.quant_inp(x)
        out = self.fc1(out)
        out = self.relu1(out)

        out = self.fc2(out)
        out = self.relu2(out)
        
        out = self.fc3(out)
        out = self.sigmoid(out)
        
        return out


def main():

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)

    model = MLPLayer()
    model.to(device)
    print(model)

    dataModel = defineDataModel.readData(args.inputFile)
    X_train = torch.from_numpy(dataModel.getData(str(CD.getNNEums().DenseNN), "train", )).to(device)
    Y_train = torch.from_numpy(dataModel.getData("y", "train")).float().to(device)

    X_test = torch.from_numpy(dataModel.getData(str(CD.getNNEums().DenseNN), "test", )).to(device)
    Y_test = torch.from_numpy(dataModel.getData("y", "test")).float().to(device)


    print(X_train.is_cuda)
    # Y_pred = model(X_train)


    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)


    model.eval()
    y_pred = model(X_test)
    before_train = criterion(y_pred.squeeze(), Y_test)
    print('Test loss before training', before_train.item())


    model.train()
    epoch = 100
    for epoch in range(epoch):
        optimizer.zero_grad()
        # Forward pass
        Y_pred = model(X_train)
        # Compute Loss
        loss = criterion(Y_pred.squeeze(), Y_train)
       
        print('Epoch {}: train loss: {}'.format(epoch, loss.item()))
        # Backward pass
        loss.backward()
        optimizer.step()

    model.eval()
    y_pred = model(X_test)
    before_train = criterion(y_pred.squeeze(), Y_test)
    print('Test loss after training', before_train.item())


    # modelMaker = defineModel.createModel(dataModel = dataModel, modelFile = args.modelFile)
    # model = modelMaker.makeModel()



    # patience = 30
    # if(args.forceAllEpoch):
    #     patience = args.epochs
    # callbackPath = os.path.join(saveDir, 'qDNN.h5')
    # model_checkpoint_callback = [tf.keras.callbacks.ModelCheckpoint(callbackPath, monitor='val_loss', save_best_only=True), tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience)]

    # model.compile(loss = modelMaker.getLossFunction(), optimizer = modelMaker.getOptimizer(args.optimizer), metrics=['accuracy'])

    # ### Fitting
    # history = model.fit(modelMaker.getDataVect("train"), modelMaker.getData("y", "train"), validation_data=(modelMaker.getDataVect("test"), modelMaker.getData("y", "test")),
    #                   epochs=args.epochs,
    #                   batch_size = args.batch, 
    #                   callbacks = model_checkpoint_callback)
    # model.load_weights(callbackPath)

    # predictions         = model.predict(modelMaker.getDataVect("test"))
    # predictions_train   = model.predict(modelMaker.getDataVect("train"))

    # CD.commonPlot(modelMaker.getData("y", "train"), modelMaker.getData("y", "test"), predictions_train, predictions, history, saveDir)


if __name__ == "__main__":
    start_time = time.time()
    main()
    print("--- %s hours ---" % str((time.time() - start_time)/3600.))

