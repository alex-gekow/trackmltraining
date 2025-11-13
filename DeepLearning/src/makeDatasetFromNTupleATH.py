import numpy as np
import pickle
import argparse
from os.path import splitext 
import os
import tensorflow as tf
import json
# import tensorflow_datasets as tfds
from DetectorMap import *
import uproot
import random
# from IPython import embed

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--inputFile", type=str, help="path to input root file")
    parser.add_argument("-o", "--outputDir", type=str, help="output file name")
    parser.add_argument("-c", "--cylindrical", action="store_true", help="use cylindrical coordinates")
    parser.add_argument("-t", "--type", type=str, help="Type of data you would like to create. Classification, Extrap, Param Estimation...")
    parser.add_argument("-n", "--nTracks", type=int, default=-1, help="number of tracks to run over")
    parser.add_argument("-w", "--windowSize", type=int, default=3, help="Number of hits along track to use as input")
    parser.add_argument("--detectorRegion", type=int, default=3, help="barrelOnly=1, endcapOnly=2, fullDetector=3")
    parser.add_argument("--extrapRegion", type=int, default=1, help="fullDetector=0, endcapOnly=2, fullDetector=3")
    # could get this dynamically as the max(detector ID) in an event, but this assumes each event will have at least one hit
    # in the last detector layer. Instead set it by hand to avoid edge cases where this does not happen
    parser.add_argument("--nLayers", type=int, default=216, help="Number of unique detector layer IDs" )
    parser.add_argument("--useStripHits", action="store_true", help="Option to use cluster/hit info in strips instead of spacepoints" )
    parser.add_argument("--outsideIn", action="store_true", help="Option to reverse the ordering to do outside in" )
    
    
    args = parser.parse_args()
    
    files = []
    if splitext(args.inputFile)[-1] == ".txt":
        with open(args.inputFile) as f:
            for line in f:
                files.append(line)
    elif splitext(args.inputFile)[-1] == ".root":
        files.append(args.inputFile)
    else:
        import sys
        print("input filetype type not understood. Exiting")
        sys.exit(1)
    
    dl = DataLoader()
    
    if args.cylindrical:
        dl.coordinate_branches = ["hit_r", "hit_phi", "hit_z"]
        dl.setNormalization(1015, 3.15, 3000)
    else:
        dl.coordinate_branches = ["SP_x", "SP_y", "SP_z"]
        if args.useStripHits:
            dl.coordinate_branches = ["hit_x", "hit_y", "hit_z"]
        dl.setNormalization(1015, 1015, 3000)

    # pad length = max track length in classification and param estimation. For extrap it corresponds to window size
    dl.setPadLength(args.windowSize)
    dl.setNLayers(args.nLayers)
    dl.setDetectorRegion(DetectorRegion(args.detectorRegion))
    dl.setExtrapRegion(ExtrapRegion(args.extrapRegion))
    dl.setNTracks(args.nTracks)
    dl.setOutsideIn(args.outsideIn)

    # make the output directory
    try: 
        os.makedirs(args.outputDir, exist_ok = True) 
        print("Directory '%s' created successfully" % args.outputDir) 
    except OSError as error: 
        print("Directory '%s' probably already exist" % args.outputDir) 

    # Write metadata which cannot easily be inferred from dataset to textfile 
    # writtenNorm = False
    for f in files:
        if ("#" in f): continue
        print("doing", f)

        # for now, outfile name = tfdataset + inputfilename rather than user input
        outname = f.split("/")[-1]
        baseName = f"{args.outputDir}/tfds_{splitext(outname)[0]}"

        if args.type == "param":
            dl.RootToParameterPredictionDataset(f, args.cylindrical, 0.15, baseName)
        elif args.type == "extrap":
            dl.RootToWindowDataset(f, args.cylindrical, 0.15, baseName)
        elif args.type == "class":
            dl.RootToClassificationDataset(f, args.cylindrical, 0.15, baseName)
        else:
            import sys
            print("desired dataset type not understood. Exiting")
            sys.exit(1)
        
    textFileList = open(f"{args.outputDir}/datasetList.txt", "w")
    norm = dl.getTargetNormalization()
    metadata = {"targetNorm":list(norm)}
    json.dump(metadata, textFileList, default=int)
    textFileList.write("\n")

    # get all the folders in the file
    subfolders = [ f.path for f in os.scandir(args.outputDir) if f.is_dir() ]
    for name in subfolders:
        textFileList.write(name + "\n")    

class DataLoader:
    def __init__(self):
        self.c1Norm = 1
        self.c2Norm = 1
        self.c3Norm = 1
        self.pad_length = 1
        self.targetNorm = None
        self.nLayers = 210 # number of detector layers
        self.detectorRegion = None
        self.extrapRegion = None
        self.useStripHits = False

        self.doOutsideIn = False

        self.c1 = None
        self.c2 = None
        self.c3 = None
        self.targets = None
        self.detectorID = None

    def setOutsideIn(self, val):
        self.doOutsideIn = val
    
    def setNormalization(self, c1Norm:float, c2Norm:float, c3Norm:float):
        self.c1Norm = c1Norm
        self.c2Norm = c2Norm
        self.c3Norm = c3Norm

    def setDetectorRegion(self, detector_region:DetectorRegion=DetectorRegion.FULL):
        self.detectorRegion = detector_region
    
    def setExtrapRegion(self, extrap_region:ExtrapRegion=ExtrapRegion.FULL):
        self.extrapRegion = extrap_region

    def getNormalization(self):
        return [self.c1Norm, self.c2Norm, self.c3Norm]
    
    def setTargetNormalization(self, targetNorm):
        self.targetNorm = targetNorm

    def getTargetNormalization(self):
        return self.targetNorm
    
    def setPadLength(self, pad_length):
        self.pad_length = pad_length

    def setNLayers(self, nLayers):
        self.nLayers = nLayers

    def setNTracks(self, nTracks):
        self.nTracks = nTracks

    def processTracksForWindow(self):
        """
        Organize Input Tracks
        where c1,c2,c3 correspond to x,y,z or r,phi,z
        norm is the scale factor to normalize the data 
        Pad to max length for easy reshaping later
        """

        # Get the number of tracks with at least *pad_length* number of hits
        totalTracks = 0
        for event in range(len(self.cluster_idx)):
            trk_idx = [i for i,j in enumerate(self.cluster_idx[event]) if len(j) > self.pad_length]
            totalTracks += len(trk_idx)

        print(f"total Tracks: {totalTracks}")
        
        if ((self.nTracks < totalTracks) and (self.nTracks > 0)):
            totalTracks = self.nTracks
        else:
            print(f"Only {totalTracks} tracks available. Using all {totalTracks} tracks")

        track_arr_all = []
        n = 0
        completed = False
        for i, event in enumerate(range(len(self.cluster_idx))):
            for trackIdx in range(len(self.cluster_idx[event])):
                if n > totalTracks:
                    completed = True
                    break

                # Cut at 1 GeV
                if self.track_pt[event][trackIdx] < 1000: #MeV
                    continue
                
                if self.track_nSCTHoles[event][trackIdx] > 0: continue
                if self.track_nPixHoles[event][trackIdx] > 0: continue

                indices = np.array(self.cluster_idx[event][trackIdx], dtype=np.int32) - 1 #indices start at 1

                # Use only the first hit in a given layer. Remove other hits in the same layer from the track
                # ID_arr = self.detectorID["hit_fineID"][event][indices]
                if self.useStripHits:
                    ID_arr = self.detectorID["hit_fineID"][event][indices]
                else:
                    ID_arr = self.detectorID["SP_fineID"][event][indices]

                unique_indexes = np.unique(ID_arr, return_index=True)[1]
                indices = [indices[index] for index in sorted(unique_indexes)]

                # volumeIdx = np.array(self.detectorID["hit_volumeID"][event][indices])
                # ID_arr = self.detectorID["hit_fineID"][event][indices]
                # unique_indexes = np.unique(ID_arr, return_index=True)[1]
                # indices = [indices[index] for index in sorted(unique_indexes) if (ID_arr[index] >= 16 and ID_arr[index] <= 20)]

                if len(indices) <= self.pad_length: continue # use only tracks with N+1 or more hits
                
                rejectedTrack = False
                volumeIdx = None
                if self.detectorRegion:
                    if self.useStripHits:
                        volumeIdx = np.array(self.detectorID["hit_volumeID"][event][indices])
                    else:
                        volumeIdx = np.array(self.detectorID["SP_volumeID"][event][indices])
                    if not IsInDetector(volumeIdx, self.detectorRegion):
                        rejectedTrack = True
                        continue

                c1_arr = self.c1[event][indices]
                c2_arr = self.c2[event][indices]
                c3_arr = self.c3[event][indices]


                if self.useStripHits:
                    ID_arr = self.detectorID["hit_fineID"][event][indices]
                else:
                    ID_arr = self.detectorID["SP_fineID"][event][indices]

                r = np.sqrt(c1_arr**2 + c2_arr**2 + c3_arr**2)
                sorted_indices = np.argsort(r)

                # get the sort volumeIndex to find which subset of sorted hits we to use for extrapolation
                if self.useStripHits:
                    sortedVol = self.detectorID["hit_volumeID"][event][indices]
                else:
                    sortedVol = self.detectorID["SP_volumeID"][event][indices]   
                sortedVol = sortedVol[sorted_indices]

                # print("-----------------------")  
                # print("sorted Vol: ", sortedVol)  
                # print("sorted index: ", sorted_indices)  
                sorted_indices = GetIndexList(sorted_indices, sortedVol, self.pad_length, self.extrapRegion)
                # print("after subset : ", sorted_indices)  

                if(len(sorted_indices) == 0):
                    continue

                
                l = len(c1_arr) # for Haiders format

                c1_arr = c1_arr.reshape(l,1) / self.c1Norm
                c2_arr = c2_arr.reshape(l,1) / self.c2Norm
                c3_arr = c3_arr.reshape(l,1) / self.c3Norm

                # clear out if a track doesn't have all the hits
                if not self.useStripHits:
                    indicesSP = np.array(self.cluster_idx[event][trackIdx], dtype=np.int32) - 1 #indices start at 1
                    indicesHit = np.array(self.extracluster_idx[event][trackIdx], dtype=np.int32) - 1 #indices start at 1

                    spID = self.detectorID["SP_fineID"][event][indicesSP]
                    hitID = self.extradetectorID["hit_fineID"][event][indicesHit]

                    spID = np.unique(spID)
                    hitID = np.unique(hitID)

                    if len(spID) != len(hitID):
                        # this means that there is a hole, we throw this event out
                        continue
                        # c1_arr = self.c1[event][indices]
                        # c2_arr = self.c2[event][indices]
                        # c3_arr = self.c3[event][indices]

                        # track = np.vstack((c1_arr, c2_arr, c3_arr))

                        # print("event", event)
                        # spID = self.detectorID["SP_fineID"][event][indicesSP]
                        # hitID = self.extradetectorID["hit_fineID"][event][indicesHit]

                        # # input_formatted = lambda inp: np.array(inp, dtype=np.float32).reshape(1, len(c1_arr), 3)
                        # # print(input_formatted(track))
                        # for i in range(len(c1_arr)):
                        #     print("[", c1_arr[i],",", c2_arr[i],",", c3_arr[i],"],")

                        # print(spID)
                        # print(hitID)
                        # exit(1)


                dID = tf.one_hot(ID_arr, self.nLayers) # 216 = max number of layers
                track = np.hstack((c1_arr, c2_arr, c3_arr, dID))

                ## reverse the list if we want outside in extrapolation
                if(self.doOutsideIn):
                    sorted_indices = list(reversed(sorted_indices))
                track = track[sorted_indices]
                
                trackDebug = np.hstack((c1_arr, c2_arr, c3_arr))
                # trackDebug = trackDebug[sorted_indices]
                # print(trackDebug)
                # print(ID_arr[sorted_indices])

                zeros = np.zeros((1,track.shape[1]))+999
                track = np.vstack((track,zeros)) # pad tracks with row of 999 to use as delimeter for tf dataset

                # Used a track
                n+=1

                track_arr_all.append(track)
            if completed:
                break

        track_arr_all = np.concatenate( track_arr_all, axis=0 )
        

        return track_arr_all
    
    def processTracksForParam(self, rotateTracks = False, detectorRegion:DetectorRegion=None,test_size = 0.15):
        """
        Organize Input Tracks
        where c2,c2,c3 correspond to x,y,z or r,phi,z
        norm is the scale factor to normalize the data 
        Pad to max length for easy reshaping later
        """
        # get number of tracks
        # Get the number of tracks with at leats *pad_length* number of hits
        totalTracks = 0
        for event in range(len(self.cluster_idx)):
            trk_idx = [i for i,j in enumerate(self.cluster_idx[event])]
            totalTracks += len(trk_idx)

        print(f"total Tracks: {totalTracks}")
        # print(f"size targets: {len(targets)}")
        
        if ((self.nTracks < totalTracks) and (self.nTracks > 0)):
            totalTracks = self.nTracks
        else:
            print(f"Only {totalTracks} tracks available. Using all {totalTracks} tracks in the batch")
        
        track_arr_train = []
        target_arr_train = []
        track_arr_test = []
        target_arr_test = []

        n = 0
        completed = False
        # coordinate input and target input should have the same length
        for i, event in enumerate(range(len(self.cluster_idx))):
            for trackIdx in range(len(self.cluster_idx[event])):
                indices = np.array(self.cluster_idx[event][trackIdx]) - 1 #indices start at 1

                # Use only the first hit in a given layer. Remove other hits in the same layer from the track
                # ID_arr = self.detectorID["hit_fineID"][event][indices]
                if self.useStripHits:
                    ID_arr = self.detectorID["hit_fineID"][event][indices]
                else:
                    ID_arr = self.detectorID["SP_fineID"][event][indices]
                unique_indexes = np.unique(ID_arr, return_index=True)[1]
                indices = [indices[index] for index in sorted(unique_indexes)]

                # if len(indices) <= self.pad_length: continue # use only tracks with 4 or more hits

                if self.detectorRegion:
                    if self.useStripHits:
                        volumeIdx = np.array(self.detectorID["hit_volumeID"][event][indices])
                    else:
                        volumeIdx = np.array(self.detectorID["SP_volumeID"][event][indices])
                    if not IsInDetector(volumeIdx, self.detectorRegion):
                        n += 1
                        continue

                if n > totalTracks:
                    completed = True
                    break

                # Cut at 1 GeV
                if self.track_pt[event][trackIdx] < 1000: #MeV
                    n += 1
                    continue
                
                # if self.track_nSCTHoles[event][trackIdx] > 0:
                #     n += 1
                #     continue
                # if self.track_nPixHoles[event][trackIdx] > 0:
                #     n += 1
                #     continue
 
                c1_arr = self.c1[event][indices]
                c2_arr = self.c2[event][indices]
                c3_arr = self.c3[event][indices]
                
                r = np.sqrt(c1_arr**2 + c2_arr**2 + c3_arr**2)
                sorted_indices = np.argsort(r)
                c1_arr = c1_arr[sorted_indices]
                c2_arr = c2_arr[sorted_indices]
                c3_arr = c3_arr[sorted_indices]

                l = len(c1_arr)
                c1_arr = c1_arr.reshape(l,1) / self.c1Norm
                c2_arr = c2_arr.reshape(l,1) / self.c2Norm
                c3_arr = c3_arr.reshape(l,1) / self.c3Norm
                track = np.hstack((c1_arr, c2_arr, c3_arr)) 

                # clear out if a track doesn't have all the hits
                if not self.useStripHits:
                    indicesSP = np.array(self.cluster_idx[event][trackIdx], dtype=np.int32) - 1 #indices start at 1
                    indicesHit = np.array(self.extracluster_idx[event][trackIdx], dtype=np.int32) - 1 #indices start at 1

                    spID = self.detectorID["SP_fineID"][event][indicesSP]
                    hitID = self.extradetectorID["hit_fineID"][event][indicesHit]

                    spID = np.unique(spID)
                    hitID = np.unique(hitID)

                    if len(spID) != len(hitID):
                        # this means that there is a hole, we throw this event out
                        n += 1 
                        continue

                if len(track) > self.pad_length:
                    track = track[:self.pad_length]
                else:
                    track = np.vstack((track,np.zeros((self.pad_length - track.shape[0], track.shape[1])))) #zero pad tracks

                randNum = random.random()
                if (randNum < test_size):
                    track_arr_test.append(track)
                    target_arr_test.append(self.targets[n])
                else:
                    track_arr_train.append(track)
                    target_arr_train.append(self.targets[n])

                # print(track, self.targets[n])
                # if(n>3):
                    # exit(1)
                n+=1
            if completed:
                break

        track_arr_train = np.concatenate( track_arr_train, axis=0 )
        track_arr_test = np.concatenate( track_arr_test, axis=0 )
        target_arr_train = np.array(target_arr_train)
        target_arr_test = np.array(target_arr_test)

        track_arr_shape = int(track_arr_train.shape[0] / self.pad_length)
        track_arr_train = track_arr_train.reshape(track_arr_shape, self.pad_length, 3)

        track_arr_shape = int(track_arr_test.shape[0] / self.pad_length)
        track_arr_test = track_arr_test.reshape(track_arr_shape, self.pad_length, 3)

        print(track_arr_train.shape)
        print(track_arr_test.shape)
        return track_arr_train, track_arr_test, target_arr_train, target_arr_test

    def processTracksForClass(self, rotateTracks = False, detectorRegion:DetectorRegion=None,test_size = 0.15):
        """
        Organize Input Tracks
        where c2,c2,c3 correspond to x,y,z or r,phi,z
        norm is the scale factor to normalize the data 
        Pad to max length for easy reshaping later
        """
        totalTracks = len(self.c1)

        if(len(self.c1) != len(self.detectorID)):
            print("DetectorID lenght is not the same as track length")
            print("Track len", len(self.c1))
            print("Param len", len(self.detectorID))
        
        print(f"total Tracks: {len(self.c1)}")
        inputTrack_arr_train = []
        target_arr_train = []
        inputTrack_arr_test = []
        target_arr_test = []

        completed = False
        # coordinate input and target input should have the same length
        for i in range(len(self.c1)):
            if(self.targets[i] < 0):
                continue

            # Use only the first hit in a given layer. Remove other hits in the same layer from the track
            ID_arr = self.detectorID[i]
            unique_indexes = np.unique(ID_arr, return_index=True)[1]

            # remove negative detector index
            unique_indexes = [a for a in unique_indexes if ID_arr[a] >= 0]


            c1_arr = [a for a in self.c1[i][unique_indexes]]
            c2_arr = [a for a in self.c2[i][unique_indexes]]
            c3_arr = [a for a in self.c3[i][unique_indexes]]
            
            check_list= []
            for j in range(len(c1_arr)):
                if c1_arr[j] == 0 and c2_arr[j] == 0 and c3_arr[j] == 0:
                    check_list.append(j)
            
            for j in check_list:
                c1_arr.pop(j)
                c2_arr.pop(j)
                c3_arr.pop(j)
                ID_arr.pop(j)                    
            

            l = len(c3_arr)
            c1_arr = np.asarray(c1_arr).reshape(l,1) / self.c1Norm
            c2_arr = np.asarray(c2_arr).reshape(l,1) / self.c2Norm
            c3_arr = np.asarray(c3_arr).reshape(l,1) / self.c3Norm

            # sort the hits in R
            distance_arr = np.sqrt(np.square(c1_arr) + np.square(c2_arr) + np.square(c3_arr)).reshape(l)
            sortedIndex = np.argsort(distance_arr)

            # Create the track
            track = np.hstack((c1_arr[sortedIndex], c2_arr[sortedIndex], c3_arr[sortedIndex])) 

            if len(track) > self.pad_length:
                track = track[:self.pad_length]
            else:
                track = np.vstack((track,np.zeros((self.pad_length - track.shape[0], track.shape[1])))) #zero pad tracks

            # if rotateTracks: self.rotateTracks(track)

            # for now remove all the track with holes
            if(not np.all(track)):
                continue

            if (random.random() < test_size):
                inputTrack_arr_test.append(track)
                target_arr_test.append(self.targets[i])
            else:
                inputTrack_arr_train.append(track)
                target_arr_train.append(self.targets[i])     

            
        def createOutput(inputTrack, target):
            if(len(inputTrack) == 0):
                return np.array([]), np.array([])

            inputTrack_arr = np.concatenate( inputTrack, axis=0 )
            inputTrack_arr_shape = int(inputTrack_arr.shape[0] / self.pad_length)
            inputTrack_arr = inputTrack_arr.reshape(inputTrack_arr_shape, self.pad_length, 3)

            target_arr = np.array(target)

            return inputTrack_arr, target_arr



        inputTrack_arr_train, target_arr_train = createOutput(inputTrack_arr_train, target_arr_train)
        inputTrack_arr_test, target_arr_test = createOutput(inputTrack_arr_test, target_arr_test)

        if(len(target_arr_train) > 0):
            print(inputTrack_arr_train.shape)
        if(len(inputTrack_arr_test) > 0):
            print(inputTrack_arr_test.shape)
        return inputTrack_arr_train, inputTrack_arr_test, target_arr_train, target_arr_test  



    def rotateTracks(trackArr):
        flipZ = False
        if trackArr[0,1] < 0: flipZ = True # is z of the first hit positive or negative
        angle = np.arctan(trackArr[0,0] / trackArr[0,1])

        for hit in trackArr:
            _x = hit[0] * np.cos(angle) - hit[1] * np.sin(angle)
            _y = hit[0] * np.sin(angle) + hit[1] * np.cos(angle)
            if flipZ: hit[2]*=-1
        hit[0] = _x
        hit[1] = _y
        return

    def RootToClassificationDataset(self, filepath:str, cylindrical:bool=False, test_size = 0.15, baseOutName = "test"):

        self.coordinate_branches = ["prototrack_hit_x","prototrack_hit_y","prototrack_hit_z"]
        self.setNormalization(1015, 1015, 3000)        

        detector_branches = ["prototrack_hit_fineID"]

        fileCounter = 0
        with uproot.open(filepath) as f:
            truthTree = f["ProtoTracks"]
            for batch in truthTree.iterate(step_size=20000, library='np'):
                # get all the branches
                self.c1 = np.array(batch[self.coordinate_branches[0]])
                self.c2 = np.array(batch[self.coordinate_branches[1]])
                self.c3 = np.array(batch[self.coordinate_branches[2]])
                self.detectorID = np.array(batch[detector_branches[0]])

                targets_arr = np.array(batch["prototrack_truth_fraction"])
                targets = []
                for arr in targets_arr:
                    # print(arr)
                    if arr > 0.95:
                        targets.append(1) # Change to 1 == true, 0 ==false
                    elif arr < 0.5:
                        targets.append(0)
                    else:
                        targets.append(-1) # Can filter these out later

                self.targets = np.array(targets).reshape(-1,1)
                self.setTargetNormalization(np.array([1]))

                inputTrack_arr_train, inputTrack_arr_test, target_arr_train, target_arr_test = self.processTracksForClass(rotateTracks=True, detectorRegion=None, test_size=test_size)
        
                dataset_train_target = tf.data.Dataset.from_tensor_slices(target_arr_train)
                dataset_train = tf.data.Dataset.from_tensor_slices(inputTrack_arr_train)
                # add targets
                dataset_train = tf.data.Dataset.zip(dataset_train, dataset_train_target)
                dataset_train = dataset_train.shuffle(dataset_train.cardinality())

                dataset_test_target = tf.data.Dataset.from_tensor_slices(target_arr_test)
                dataset_test = tf.data.Dataset.from_tensor_slices(inputTrack_arr_test)
                dataset_test = dataset_test.shuffle(dataset_test.cardinality())
                # add targets
                dataset_test = tf.data.Dataset.zip(dataset_test, dataset_test_target)


                self.saveDataSet(dataset_train, baseOutName + "_train_" + str(fileCounter))
                self.saveDataSet(dataset_test, baseOutName + "_test_" + str(fileCounter))
    
    def RootToParameterPredictionDataset(self, filepath:str, cylindrical:bool=False, test_size=0.15, baseOutName = "test"):

        truthTreeName = "RecoTracks"
        extraHitTreeName = "HitInfo"
        if self.useStripHits:
            hitTreeName = "HitInfo"
            trackIdx_branches = "track_clusterIndex"
            detector_branches = ["hit_fineID", "hit_volumeID", "hit_layerID"]
        else:
            hitTreeName = "SPInfo"
            trackIdx_branches = "track_SPIndex"
            detector_branches = ["SP_fineID", "SP_volumeID", "SP_layerID"]
        
            extraHitTreeName = "HitInfo"
            extratrackIdx_branches = "track_clusterIndex"
            extradetector_branches = ["hit_fineID", "hit_volumeID", "hit_layerID"]

        fileCounter = 0
        with uproot.open(filepath) as f:
            truthTree = f[truthTreeName]
            hitTree = f[hitTreeName]
            extrahitTree = f[extraHitTreeName]

            # peak inside to understand the batch size we want
            numEntires = truthTree.num_entries_for("200 kB")

            for truthBatch, hitBatch, extraHitBatch in zip(
                truthTree.iterate(step_size=numEntires, library='np'),
                hitTree.iterate(step_size=numEntires, library='np'),
                extrahitTree.iterate(step_size=numEntires, library='np')
            ):
                  
                self.cluster_idx = truthBatch[trackIdx_branches]
                self.track_pt = truthBatch["track_Pt"]
                self.track_nPixHoles = truthBatch["track_nPixHoles"]
                self.track_nSCTHoles = truthBatch["track_nSCTHoles"]

                if not self.useStripHits:
                    self.extracluster_idx = truthBatch[extratrackIdx_branches]
                    self.extradetectorID = extraHitBatch

                self.detectorID = dict((k, hitBatch[k]) for k in (detector_branches))


                self.c1 = np.array(hitBatch[self.coordinate_branches[0]])
                self.c2 = np.array(hitBatch[self.coordinate_branches[1]])
                self.c3 = np.array(hitBatch[self.coordinate_branches[2]])

                truth_phi   = np.concatenate(truthBatch["track_perigee_phi"], axis=0)
                truth_d0    = np.concatenate(truthBatch["track_perigee_d0"], axis=0)
                truth_z0    = np.concatenate(truthBatch["track_perigee_z0"], axis=0)
                truth_qpt   = np.concatenate(truthBatch["track_perigee_qp"], axis=0)
                truth_theta = np.concatenate(truthBatch["track_perigee_theta"], axis=0)
                truth_eta   = -np.log(np.tan(truth_theta/2))

                # further filter by truth barcode?
                targets = np.vstack((truth_qpt, truth_eta, truth_phi, truth_d0, truth_z0))
                # targets = np.vstack((truth_eta, truth_phi))
                targets = np.swapaxes(targets, 0, 1)

                # Format q/pt, eta, phi, d0, z0
                # assume lowest pt value is 1 GeV
                self.setTargetNormalization(np.array((1, 5, 3.15, 2, 200)))
                # self.setTargetNormalization(np.array((5, 3.15)))
                # self.setTargetNormalization(np.array((1, 1, 1, 1, 1)))
                targets /= self.targetNorm
                self.targets = targets
                track_arr_train, track_arr_test, target_arr_train, target_arr_test = self.processTracksForParam(rotateTracks=False, test_size=test_size)

                dataset_train_target = tf.data.Dataset.from_tensor_slices(target_arr_train)
                dataset_train = tf.data.Dataset.from_tensor_slices(track_arr_train)
                # add targets
                dataset_train = tf.data.Dataset.zip((dataset_train, dataset_train_target))
                dataset_size = dataset_train.reduce(0, lambda x, _: x + 1).numpy()
                print(dataset_size)
                dataset_train = dataset_train.shuffle(buffer_size = dataset_size)

                dataset_test_target = tf.data.Dataset.from_tensor_slices(target_arr_test)
                dataset_test = tf.data.Dataset.from_tensor_slices(track_arr_test)
                # add targets
                dataset_test = tf.data.Dataset.zip((dataset_test, dataset_test_target))
                dataset_size = dataset_test.reduce(0, lambda x, _: x + 1).numpy()
                print(dataset_size)
                dataset_test = dataset_test.shuffle(buffer_size = dataset_size)


                self.saveDataSet(dataset_train, baseOutName + "_train_" + str(fileCounter))
                self.saveDataSet(dataset_test, baseOutName + "_test_" + str(fileCounter))
                fileCounter += 1

    def RootToWindowDataset(self, filepath:str, cylindrical:bool=False, test_size=0.15, baseOutName = "test"):
        """
        Function to create tensorflow dataset from root file
        """        

        self.setTargetNormalization(np.array([self.c1Norm, self.c2Norm, self.c3Norm]))

        truthTreeName = "RecoTracks"    
        extraHitTreeName = "HitInfo"
        if self.useStripHits:
            hitTreeName = "HitInfo"
            trackIdx_branches = "track_clusterIndex"
            detector_branches = ["hit_fineID", "hit_volumeID", "hit_layerID"]
        else:
            hitTreeName = "SPInfo"
            trackIdx_branches = "track_SPIndex"
            detector_branches = ["SP_fineID", "SP_volumeID", "SP_layerID"]
            extratrackIdx_branches = "track_clusterIndex"
            extradetector_branches = ["hit_fineID", "hit_volumeID", "hit_layerID"]
        
        fileCounter = 0
        with uproot.open(filepath) as f:
            truthTree = f[truthTreeName]
            hitTree = f[hitTreeName]
            extrahitTree = f[extraHitTreeName]

            # peak inside to understand the batch size we want
            numEntires = truthTree.num_entries_for("100 kB")

            for truthBatch, hitBatch, extraHitBatch in zip(
                truthTree.iterate(step_size=numEntires, library='np'),
                hitTree.iterate(step_size=numEntires, library='np'),
                extrahitTree.iterate(step_size=numEntires, library='np')
            ):
                   
                self.cluster_idx = truthBatch[trackIdx_branches]
                self.track_pt = truthBatch["track_Pt"]
                self.track_nPixHoles = truthBatch["track_nPixHoles"]
                self.track_nSCTHoles = truthBatch["track_nSCTHoles"]
            
                if not self.useStripHits:
                    self.extracluster_idx = truthBatch[extratrackIdx_branches]
                    self.extradetectorID = extraHitBatch
                self.detectorID = dict((k, hitBatch[k]) for k in (detector_branches))

                self.c1 = np.array(hitBatch[self.coordinate_branches[0]])
                self.c2 = np.array(hitBatch[self.coordinate_branches[1]])
                self.c3 = np.array(hitBatch[self.coordinate_branches[2]])
                

                track_arr_all = self.processTracksForWindow()

                if(len(track_arr_all) == 0):
                    continue

                def filter_func(x):
                    #filter out zero padding
                    return tf.reduce_all(x!=999)
                
                # Inputs are 3 features per hit + expected detector ID of next hit
                # targets are coordinates of the next hit
                
                #The following subsection is for using all tracks, creating windows from it, shuffling it and creating test train and validation set.
                dataset_window_all = tf.data.Dataset.from_tensor_slices(track_arr_all) #Create dataset
                dataset_window_all = dataset_window_all.window(self.pad_length+1,shift=1,stride=1) #Perform sliding window keeping the target in the window
                dataset_window_all = dataset_window_all.flat_map(lambda x: x.batch(self.pad_length+1)) # window shaping
                dataset_window_all = dataset_window_all.filter(filter_func) # Remove zero padded rows
                dataset_window_all = dataset_window_all.map(lambda window: ((window[:-1, 0:3], window[-1,3:]), window[-1][0:3])) #Create inputs and targets
                            
                
                dataset_size = dataset_window_all.reduce(0, lambda x, _: x + 1).numpy()
                print(dataset_size)
                dataset_window_all = dataset_window_all.shuffle(buffer_size = dataset_size)

                # Split the dataset
                dataset_train = dataset_window_all.take(int((1 - test_size) * dataset_size))
                dataset_test = dataset_window_all.skip(int((1 - test_size) * dataset_size)) 

                self.saveDataSet(dataset_train, baseOutName + "_train_" + str(fileCounter))
                self.saveDataSet(dataset_test, baseOutName + "_test_" + str(fileCounter))
                fileCounter += 1

        

    def saveDataSet(self, ds, dsName):
        ds.save(dsName)

if __name__ == "__main__":
    main()


