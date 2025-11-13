import os
import argparse
import time
import defineDataModel 
import commonDefs as CD

parser = argparse.ArgumentParser()
parser.add_argument("--inputFile",         type = str,                  required=True)
parser.add_argument("--outputName",        type = str,                  required=True)
parser.add_argument("--modelFile",         type = str,                  required=True)
parser.add_argument("--type",              type = str,                  required=True,          help = "what type of networks are we creating")
parser.add_argument("--epochs",            type = int,   default = 250,                         help = "number of epochs to train for")
parser.add_argument("--batch",             type = int,   default = 8192,                        help = "batch size to trian with")
parser.add_argument("--forceAllEpoch",                   default = False, action='store_true',  help = "Force the training to run for all epochs")
parser.add_argument("--optimizer",         type = str,   default = "adam_0.0002",               help = "Optimizer")
parser.add_argument("--pruneFraction",     type = float, default = 0.,                          help = "fraction to prune")
parser.add_argument("--quantizeModel",     default = False, action='store_true',                help = "Quantize model ")
parser.add_argument("--verbose",           type = int,   default = 1,                           help = "1 to get progress bar, 2 to get one line per epoch")

args = parser.parse_args()

if(args.type == "keras" or args.type == "qkeras"):
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot
    print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))


saveDir = 'TrainedNN/dNN/DNN_{}'.format(args.outputName)
if not os.path.exists(saveDir):
    os.makedirs(saveDir)

def main():
    
    dataModel = defineDataModel.readData(args.inputFile)
    modelMaker = createModel(dataModel = dataModel, modelFile = args.modelFile, type=args.type)
    model = modelMaker.makeModel()


    if(args.type == "keras" or args.type == "qkeras"):
        patience = 30
        if(args.forceAllEpoch):
            patience = args.epochs
        callbackPath = os.path.join(saveDir, 'NN_training.h5')
        model_checkpoint_callback = [tf.keras.callbacks.ModelCheckpoint(callbackPath, monitor='val_loss', save_best_only=True), tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience)]

        if(args.pruneFraction > 0):
            # Define model for pruning.
            pruning_params = {
                'pruning_schedule': tfmot.sparsity.keras.ConstantSparsity(args.pruneFraction, begin_step=100, frequency=50)
            }

            # First try to apply purning to the whole network, if it doesn't work, apply to just dense
            try:
                model = tfmot.sparsity.keras.prune_low_magnitude(model, **pruning_params)
            except:
                # Helper function uses `prune_low_magnitude` to make only the 
                # Dense layers train with pruning.
                def apply_pruning_to_dense(layer):
                    if isinstance(layer, tf.keras.layers.Dense) or  isinstance(layer, tf.keras.layers.BatchNormalization):
                        return tfmot.sparsity.keras.prune_low_magnitude(layer, **pruning_params)
                    return layer

                # Use `tf.keras.models.clone_model` to apply `apply_pruning_to_dense` 
                # to the layers of the model.
                model = tf.keras.models.clone_model(
                    model,
                    clone_function=apply_pruning_to_dense,
                )

            callbacks = [
                tfmot.sparsity.keras.UpdatePruningStep(),
                tfmot.sparsity.keras.PruningSummaries(log_dir=saveDir +"/prune.log"),
                ]
            model_checkpoint_callback += callbacks


        model.compile(loss = modelMaker.getLossFunction(""), optimizer = modelMaker.getOptimizer(args.optimizer), metrics=['accuracy'])
        print("Model before fit")
        model.summary()
        ### Fitting
        history = model.fit(modelMaker.getDataVect("train"), modelMaker.getData("y", "train"), validation_data=(modelMaker.getDataVect("test"), modelMaker.getData("y", "test")),
                        epochs=args.epochs,
                        batch_size = args.batch, 
                        callbacks = model_checkpoint_callback,
                        verbose = args.verbose)
        model.load_weights(callbackPath)

        if(args.pruneFraction > 0):
            model = tfmot.sparsity.keras.strip_pruning(model)

        # Quantize aware training - require a fit afterwards
        if(args.quantizeModel):
            # Helper function uses `quantize_annotate_layer` to annotate that only the 
            # Dense layers should be quantized.
            def apply_quantization_to_dense(layer):
                if isinstance(layer, tf.keras.layers.Dense):
                    return tfmot.quantization.keras.quantize_annotate_layer(layer)
                return layer

            # Use `tf.keras.models.clone_model` to apply `apply_quantization_to_dense` 
            # to the layers of the model.
            annotated_model = tf.keras.models.clone_model(
                model,
                clone_function=apply_quantization_to_dense,
            )

            if(args.pruneFraction == 0):
                # Now that the Dense layers are annotated,
                # `quantize_apply` actually makes the model quantization aware.
                model = tfmot.quantization.keras.quantize_apply(annotated_model)
                model.summary()

            
            # Quataize aware sparsity training
            if(args.pruneFraction > 0):
                model = tfmot.quantization.keras.quantize_apply(annotated_model,
                            tfmot.experimental.combine.Default8BitPrunePreserveQuantizeScheme())
                model.summary()

            model_checkpoint_callback = [tf.keras.callbacks.ModelCheckpoint(callbackPath, monitor='val_loss', save_best_only=True), tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience)]
            model.compile(loss = modelMaker.getLossFunction(""), optimizer = modelMaker.getOptimizer(args.optimizer), metrics=['accuracy'])
            print("Model after quant")
            model.summary()
            ### Fitting
            # clear the mem on fpga
            tf.keras.backend.clear_session()
            history = model.fit(modelMaker.getDataVect("train"), modelMaker.getData("y", "train"), validation_data=(modelMaker.getDataVect("test"), modelMaker.getData("y", "test")),
                            epochs = args.epoch,
                            batch_size = args.batch, 
                            callbacks = model_checkpoint_callback,
                            verbose = args.verbose)


        predictions         = model.predict(modelMaker.getDataVect("test"))
        predictions_train   = model.predict(modelMaker.getDataVect("train"))

        CD.commonPlot(modelMaker.getData("y", "train"), modelMaker.getData("y", "test"), predictions_train, predictions, history, saveDir)

        model.save(saveDir + "/model")
        model.save(saveDir + "/NN.h5", save_format="h5")
        model.save(saveDir + "/NN.tf", save_format="tf")
        # model.save(saveDir + "/model.keras")
        print("python -m tf2onnx.convert --saved-model "+saveDir+"/model/ --output "+saveDir+"/model.onnx")
        os.system("python -m tf2onnx.convert --saved-model "+saveDir+"/model --output "+saveDir+"/model.onnx")


    elif(args.type == "pytorch" or args.type == "brevitas"):
        criterion = modelMaker.getLossFunction("")
        optimizer = modelMaker.getOptimizer(model.parameters(), args.optimizer)

        testData = modelMaker.getDataVect("test")
        trainData = modelMaker.getDataVect("train")

        X_train = trainData["X"]
        Y_train = trainData["Y"]

        X_test = testData["X"]
        Y_test = testData["Y"]

        model.eval()
        y_pred = model(X_test)
        before_train = criterion(y_pred.squeeze(), Y_test)
        print('Test loss before training', before_train.item())


        model.train()
        epoch = args.epochs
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


        if(args.type == "pytorch"):
            import torch
            torch.save(model, saveDir + "/NN.pt" )

            # Export the model   
            torch.onnx.export(model,         # model being run 
                X_train,       # model input (or a tuple for multiple inputs) 
                saveDir +  "/NN_pytorch.onnx",       # where to save the model  
                export_params=True,  # store the trained parameter weights inside the model file 
                opset_version=10,    # the ONNX version to export the model to 
                do_constant_folding=True,  # whether to execute constant folding for optimization 
                input_names = ['modelInput'],   # the model's input names 
                output_names = ['modelOutput'], # the model's output names 
                dynamic_axes={'modelInput' : {0 : 'batch_size'},    # variable length axes 
                            'modelOutput' : {0 : 'batch_size'}}) 
            print(" ") 
            print('Model has been converted to ONNX') 
        elif(args.type == "brevitas"):
            import torch
            model.to(torch.device("cpu"))
            print("model", next(model.parameters()).is_cuda)
            print("X_train", X_train.is_cuda)
            from brevitas.export import StdQOpONNXManager
            StdQOpONNXManager.export(model, input_shape=X_train.size(),  export_path=saveDir + "/NN.onnx")
            torch.save(model.state_dict(), saveDir + "/NN_state_dict.pt" )
            # from brevitas.export import FINNManager
            # FINNManager.export(model, input_shape=X_train.size(),  export_path=saveDir + "/Finn_NN.onnx")

            



        # CD.commonPlot(Y_train, Y_test, model(X_train), y_pred, None, saveDir)


######################
## Factory Model
######################
def createModel(dataModel, modelFile, type):
    if(type == "keras"):  
        from defineModel_tf import defineModelUser_tf
        return defineModelUser_tf(dataModel, modelFile)
    if(type == "qkeras"): 
        from defineModel_tf import defineModelUser_qKeras
        return defineModelUser_qKeras(dataModel, modelFile)
    if(type == "pytorch"): 
        from defineModel_pytorch import defineModelUser_pyTorch
        return defineModelUser_pyTorch(dataModel, modelFile)
    if(type == "brevitas"): 
        from defineModel_pytorch import defineModelUser_brevitas
        return defineModelUser_brevitas(dataModel, modelFile)

    print ('Cannot figure out what model to train with')
    exit()

if __name__ == "__main__":
    start_time = time.time()
    main()
    print("--- %s hours ---" % str((time.time() - start_time)/3600.))

