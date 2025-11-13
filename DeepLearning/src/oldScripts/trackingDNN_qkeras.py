import os
import argparse
import time
import defineDataModel 
import commonDefs as CD

import qkeras
import tensorflow as tf


parser = argparse.ArgumentParser()
parser.add_argument("--inputFile",          type=str,                  required=True)
parser.add_argument("--outputName",         type=str,                  required=True)
# parser.add_argument("--modelFile",          type=str,                  required=True)
parser.add_argument("--epochs",             type=int, default=250,                          help="number of epochs to train for")
parser.add_argument("--batch",              type=int, default=258,                          help="batch size to trian with")
# parser.add_argument("--forceAllEpoch",                default = False, action='store_true', help = "Force the training to run for all epochs")
# parser.add_argument("--optimizer",         type = str, default = "adam_0.0002",                  help = "Optimizer")


args = parser.parse_args()

saveDir = 'TrainedNN/dNN/DNN_{}'.format(args.outputName)
if not os.path.exists(saveDir):
    os.makedirs(saveDir)

def createQModel(maxhits, bits):

    input_layer = tf.keras.Input(shape=(maxhits,))
    
    x = qkeras.QDense(64,
               kernel_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits),
               bias_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits))(input_layer)
    x = tf.keras.layers.BatchNormalization()(x)
    x = qkeras.QActivation('quantized_relu({},0)'.format(bits))(x)
    x = qkeras.QDense(32,
               kernel_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits),
               bias_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = qkeras.QActivation('quantized_relu({},0)'.format(bits))(x)
    x = qkeras.QDense(1,
               kernel_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits),
               bias_quantizer = 'quantized_bits({},0,alpha=1)'.format(bits))(x)
    
    output = tf.keras.layers.Activation('sigmoid')(x)
    
    model = tf.keras.Model(inputs=[input_layer], outputs=[output])
    
    return model

def main():
    dataModel = defineDataModel.readData(args.inputFile)
    X_train = dataModel.getData(str(CD.getNNEums().DenseNN), "train", )
    Y_train = dataModel.getData("y", "train")

    X_test = dataModel.getData(str(CD.getNNEums().DenseNN), "test", )
    Y_test = dataModel.getData("y", "test")

    maxhits = len(X_train[0])
    bits = 8
    model = createQModel(maxhits, bits)

    model.compile(loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
                        optimizer=tf.keras.optimizers.Adam(0.0001),
                        metrics=['accuracy'])


    history=model.fit(X_train, Y_train, validation_data=(X_test, Y_test), 
                  epochs=args.epochs,batch_size = args.batch)

if __name__ == "__main__":
    start_time = time.time()
    main()
    print("--- %s hours ---" % str((time.time() - start_time)/3600.))

