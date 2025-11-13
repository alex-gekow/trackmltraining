import pickle
import numpy as np
from matplotlib import pyplot as plt
import keras
import random
np.set_printoptions(suppress=True)

save_extension = ".eps"
epochs = 4
bs = 8192
use_pruning = False

# print("y_train      :",y_test.shape)
# print("y_train > 0.5:",np.where(y_test>0.5)[0].shape)
# print("y_train < 0.5:",np.where(y_test<0.5)[0].shape)

# file = open("test_extrap.pkl",'rb')
# file = open("new_extrap.pkl",'rb')
# file = open("test_extrap_nom.pkl",'rb')
file = open("/hpcgpfs01/scratch/sabidi/extrapolatedTracksRotatedToZero_ttbarMu0_ttbarMu40_ttbarmu200_MLP.pkl",'rb')
# file = open("ACTS_ttbar.pkl",'rb')

typePkl = pickle.load(file)
version = pickle.load(file)
_ = pickle.load(file)
_  = pickle.load(file)
x_train = pickle.load(file)
x_test  = pickle.load(file)
# _ = pickle.load(file)
# _  = pickle.load(file)
y_train = pickle.load(file)
y_test  = pickle.load(file)
print(x_train.shape)
print(y_train.shape)
xyScale = 1068
zScale = 3025.5
# xyScale = 1
# zScale = 1

print(x_train[0])
print(x_train[1])
print(x_train[2])
print(x_train[3])

xs = x_train[:, 0:10]   /xyScale
ys = x_train[:,15:15+10]/xyScale
zs = x_train[:,30:30+10]/zScale
x_train = np.concatenate([xs,ys,zs],axis=1)

xs = x_test[:, 0:10]   /xyScale
ys = x_test[:,15:15+10]/xyScale
zs = x_test[:,30:30+10]/zScale
x_test = np.concatenate([xs,ys,zs],axis=1)
print(y_train)


print(x_train.shape)
print(y_train.shape)

fakes = np.where(y_train<0.5)[0]
trues = np.where(y_train>0.5)[0][:len(fakes)]
print(trues.shape)
print(fakes.shape)
toKeep = np.concatenate((trues,fakes))
random.shuffle(toKeep)
x_train = x_train[toKeep]
y_train = y_train[toKeep]
print("nTrue:",np.where(y_train>0.5)[0].shape)
print("nFake:",np.where(y_train<0.5)[0].shape)

fakes = np.where(y_test<0.5)[0]
trues = np.where(y_test>0.5)[0][:len(fakes)]
print(trues.shape)
print(fakes.shape)
toKeep = np.concatenate((trues,fakes))
random.shuffle(toKeep)
x_test = x_test[toKeep]
y_test = y_test[toKeep]
print("nTrue:",np.where(y_test>0.5)[0].shape)
print("nFake:",np.where(y_test<0.5)[0].shape)


np.save("x_train",x_train)
np.save("y_train",y_train)
np.save("x_test",x_test)
np.save("y_test",y_test)

x_train = np.load("x_train.npy")
y_train = np.load("y_train.npy")
x_test  = np.load("x_test.npy")
y_test  = np.load("y_test.npy")

print(x_train.shape)
print(y_train.shape)
print(x_test.shape)
print(y_test.shape)

def make_model():
  # inputs = keras.Input((45,),name="input")
  inputs = keras.Input((30,),name="input")
  # inputs = keras.Input((21,),name="input")
  x = inputs
  x = keras.layers.Dense(64,activation='relu',name='Dense1')(x)
  x = keras.layers.BatchNormalization(name="BatchNorm1")(x)
  x = keras.layers.Dense(32,activation='relu',name='Dense2')(x)
  x = keras.layers.BatchNormalization(name="BatchNorm2")(x)
  x = keras.layers.Dense(1,activation='sigmoid',name='output')(x)
  outputs = x
  model = keras.Model(inputs=inputs,outputs=outputs,name="DenseNN")
  return model

model = make_model()
callbacks = []



if use_pruning:
  from tensorflow_model_optimization.python.core.sparsity.keras import prune, pruning_callbacks, pruning_schedule
  from tensorflow_model_optimization.sparsity.keras import strip_pruning
  pruning_params = {"pruning_schedule" : pruning_schedule.ConstantSparsity(0.5, begin_step=2000, frequency=100)}
  model = prune.prune_low_magnitude(model, **pruning_params)

  callbacks = [pruning_callbacks.UpdatePruningStep()]


model.compile(loss="mse",optimizer="adam",metrics=["accuracy"])
model.summary()


H = model.fit(x=x_train,y=y_train,validation_data=(x_test,y_test),epochs=epochs,batch_size=bs,callbacks=callbacks).history

if use_pruning:
  model = strip_pruning(model)


## DONE TRAINING
import os
# os.mkdir("models/")
model.save("models/Extrap_Alex")
model.save("models/Extrap_Alex.h5")
os.system("python -m tf2onnx.convert --saved-model models/Extrap_Alex --output models/Extrap_model.onnx")

fig, ax = plt.subplots(ncols=2,nrows=2,figsize=(10,10))
ax[0,0].set_title("full loss")
ax[0,0].plot(H["loss"])

ax[1,0].set_title("val loss")
ax[1,0].plot(H["val_loss"])

cutVal = int(0.3*len(H["loss"]))
ax[0,1].set_title("skip first {}".format(cutVal))
ax[0,1].plot(H["loss"][cutVal:])

ax[1,1].set_title("val loss skip {}".format(cutVal))
ax[1,1].plot(H["val_loss"][cutVal:])
plt.savefig("plots/loss_training{}".format(save_extension))


x_data = x_test
y_data = y_test


pred = model.predict(x_data)[:,0]
diff = pred - y_data
print("num  (|diff| > 0.5) {}".format(len(diff[np.abs(diff) > 0.5])))
print("prop (|diff| > 0.5) {:.2f}%".format(100*len(diff[np.abs(diff) > 0.5])/len(diff)))


fig, ax = plt.subplots(ncols=2,nrows=1,figsize=(10,5))
ax[0].hist(np.abs(diff[np.abs(diff)>0.5]),bins=100)
ax[0].set_title("log: |diff| for (|diff| > 0.5)")
ax[0].set_xlabel("|diff|")
ax[0].set_yscale("log")

ax[1].hist(np.abs(diff[np.abs(diff)>0.5]),bins=100)
ax[1].set_title("|diff| for (|diff| > 0.5)")
ax[1].set_xlabel("|diff|")

plt.savefig("plots/diff{}".format(save_extension))
plt.show()


mMin = 0.5
mMax = 0.95
nBins = 200
bins = np.zeros((nBins,))
def toBin(val):
  return int((val - mMin)/(mMax-mMin) * nBins)
def fromBin(bin):
  return bin / nBins * (mMax-mMin) + mMin
for v in np.abs(diff[(np.abs(diff) < mMax) * (np.abs(diff) > mMin)]):
  bins[toBin(v)]+=1
plt.hist(np.abs(diff[(np.abs(diff) < mMax) * (np.abs(diff) > mMin)]),bins=nBins)
plt.grid(True)
# print(bins)
thresh = 400
binVals = bins[bins>thresh]
binIds = np.where(bins>thresh)[0] / nBins * (mMax-mMin) + mMin
print(binVals)
print(binIds)
plt.scatter(binIds,binVals,color='C1')
plt.show()


plt.hist(diff,bins=200)
plt.yscale("log")
plt.title("log diff")
plt.show()

plt.hist(pred,bins=200)
plt.yscale("log")
plt.title("log pred")
plt.show()


fig, ax = plt.subplots(ncols=2,nrows=3,figsize=(10,15))

ax[0,0].hist(pred,bins=100)
ax[0,0].set_title("Predicted Values (log)")
ax[0,0].set_xlabel("pred (all)")
ax[0,0].set_yscale("log")

ax[0,1].hist(pred,bins=100)
ax[0,1].set_title("Predicted Values")
ax[0,1].set_xlabel("pred (all)")

ax[1,0].hist(pred[y_data>0.5],bins=50,color="C0")
ax[1,0].set_title("True")
ax[1,0].set_xlabel("pred (true)")

ax[1,1].hist(pred[y_data<0.5],bins=50,color="C1")
ax[1,1].set_title("Fake")
ax[1,1].set_xlabel("pred (fake)")

ax[2,0].hist(pred[y_data>0.5],bins=50,color="C0")
ax[2,0].set_yscale("log")
ax[2,0].set_title("True")
ax[2,0].set_xlabel("pred (true)")

ax[2,1].hist(pred[y_data<0.5],bins=50,color="C1")
ax[2,1].set_yscale("log")
ax[2,1].set_title("Fake")
ax[2,1].set_xlabel("pred (fake)")


plt.savefig("plots/pred_True_Fake{}".format(save_extension))
plt.show()


av_t = []
av_f = []
for track in x_data[y_data>0.5]:
  track = track[track != 0]
  av_t.append(len(track)/3)
for track in x_data[y_data<0.5]:
  track = track[track != 0]
  av_f.append(len(track)/3)
print("average nhits true:",np.mean(av_t))
print("average nhits fake:",np.mean(av_f))
plt.hist(av_t)
plt.title("y_train true nhits")
plt.xlabel("nHits")
plt.savefig("plots/nHits_ytest_True{}".format(save_extension))
plt.show()
plt.hist(av_f)
plt.title("y_train fake nhits")
plt.xlabel("nHits")
plt.savefig("plots/nHits_ytest_Fake{}".format(save_extension))
plt.show()
  

av_t = []
av_f = []
for track in x_data[pred>0.5]:
  track = track[track != 0]
  av_t.append(len(track)/3)
for track in x_data[pred<0.5]:
  track = track[track != 0]
  av_f.append(len(track)/3)
print("average nhits true:",np.mean(av_t))
print("average nhits fake:",np.mean(av_f))
plt.hist(av_t)
plt.title("pred true nhits")
plt.xlabel("nHits")
plt.savefig("plots/nHits_pred_True{}".format(save_extension))
plt.show()
plt.hist(av_f)
plt.title("pred fake nhits")
plt.xlabel("nHits")
plt.savefig("plots/nHits_pred_Fake{}".format(save_extension))
plt.show()


if use_pruning:
  w = model.layers[1].weights[0].numpy()
  h, b = np.histogram(w, bins=100)
  plt.figure(figsize=(7,7))
  plt.bar(b[:-1], h, width=b[1]-b[0])

  plt.xlabel('weights')
  plt.ylabel('dN/dw')
  plt.savefig('plots/zeroes_pruned{}'.format(save_extension), bbox_inches='tight')

  plt.semilogy()
  print('% of zeros = {}'.format(np.sum(w==0)/np.size(w)))
  


nncuts = []
for i in np.arange(0,1,0.005):
  nncuts.append(i)

nTrue = len(y_data[y_data>0.5])
nFake = len(y_data[y_data<0.5])

ptsTrue = []
ptsFake = []
for nncut in nncuts:
  NNTrue = y_data[pred>nncut]
  trues = len(NNTrue[NNTrue>0.5])
  fakes = len(NNTrue[NNTrue<0.5])
  # if trues/nTrue > 0.98 and fakes/nFake < 0.1:
  if trues/nTrue > 0.98:
    latest = nncut
  ptsTrue.append(trues/nTrue)
  ptsFake.append(fakes/nFake)

plt.plot(ptsFake,ptsTrue)
plt.scatter(0,1,color="C1")

# todo get better optimal finder...
NNTrue = y_data[pred>latest]
trues = len(NNTrue[NNTrue>0.5])
fakes = len(NNTrue[NNTrue<0.5])
print(latest)
plt.scatter(fakes/nFake,trues/nTrue,color="C1",label="optimal nnCut:{:.2f} true:{:.2f} fake:{:.2f}".format(latest,fakes/nFake,trues/nTrue))
plt.title("Classification ROC-curve")
plt.xlabel("False Positive")
plt.ylabel("True Positive")
plt.grid(True)
plt.legend()
plt.savefig("plots/ROC{}".format(save_extension))
plt.show()
  