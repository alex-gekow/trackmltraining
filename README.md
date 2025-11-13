This is a ML package that is wrapper that makes large scale testing of various NN a bit easier. 
The main core idea is that there is pre-process step that will prepare input datasets into tfdatasets that are in a standarized output format. This allows the package to injest a fair amount of different inputs and do the common training. 

## First time setup for GPU 
```
ssh acas0001
git clone https://gitlab.cern.ch/sabidi/trackmltraining.git TrackMLTraining

```


## Data
### Data from ATLAS RDO
/usatlas/u/sabidi/atlasDisk/RDORootFiles/v3p1
```
r14697 - No pileup
r14700 - StandardSignalOnlyTruth - Pileup 200
r14701 - StandardInTimeOnlyTruth - Pileup 200
r14894 - pileup 60 
r14895 - pileup 140
r14896 - pileup 200
r15238 - Clone of r14701 with special bunch limitation for GNN4ITK training - StandardInTimeOnlyTruth, pileip 200
```


## Generating tfdataset
```
source TrackMLTraining/setup.sh
## This script is for ATLAS RDO
python src/makeDatasetFromNTupleATH.py -i input.txt -o <path/to/outputfolder> -t extrap -n <Number of tracks per file. -1 process all> -w 3
```
input.txt contains the full path to all the input files that are described in the "Data" section


## Training
```
source TrackMLTraining/setup.sh
cd DeepLearning/
python src/NNTraining.py -i inputDatasets.txt --epochs 100 --batch 256 --modelName testModel
```
inputDatasets.txt contains the full path to all the tfdatasets that you want to run on

## Submitting on cluster
This part is under development, since it always changes.

But ATleast 

The run configuration are defined in  ```submission/jobList*.py```

To submit on condor
```
source TrackMLTraining/setup.sh

cd TrackMLTraining/submission/

python submit.py --doTraining --submitCondor --useBNLGPU
python submit.py --doTFDataset --submitCondor --useBNLGPU
```

right now only doTraining/doTFDataset have been tested on BNL and Chicago. Others are in the works
`--useBNLGPU` works for both BNL and Chicago cluster