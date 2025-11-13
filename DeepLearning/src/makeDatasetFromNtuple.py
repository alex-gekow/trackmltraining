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
    # could get this dynamically as the max(detector ID) in an event, but this assumes each event will have at least one hit
    # in the last detector layer. Instead set it by hand to avoid edge cases where this does not happen
    parser.add_argument("--nLayers", type=int, default=216, help="Number of unique detector layer IDs" )
    
    args = parser.parse_args()

    
    files = []
    if splitext(args.inputFile)[-1] == ".txt":
        with open(args.inputFile) as f:
            for line in f:
                if("#" in line):
                    continue
                files.append(line)
    elif splitext(args.inputFile)[-1] == ".root":
        files.append(args.inputFile)
    else:
        import sys
        print("input filetype type not understood. Exiting")
        sys.exit(1)
    
    dl = DataLoader()
    if args.cylindrical:
        dl.cylindrical = True
        
    # pad length = max track length in classification and param estimation. For extrap it corresponds to window size
    dl.setPadLength(args.windowSize)
    dl.setNLayers(args.nLayers)
    dl.setDetectorRegion(DetectorRegion(args.detectorRegion))
    dl.setNTracks(args.nTracks)
    dl.type = args.type
    

    # make the output directory
    try: 
        os.makedirs(args.outputDir, exist_ok = True) 
        print("Directory '%s' created successfully" % args.outputDir) 
    except OSError as error: 
        print("Directory '%s' probably already exist" % args.outputDir) 

    # Write metadata which cannot easily be inferred from dataset to textfile 
    textFileList = open(f"{args.outputDir}/datasetList.txt", "w")
    writtenNorm = False

    fcounter = 0
    for f in files:
        if ("#" in f): continue
        
        print("doing", f)

        # for now, outfile name = tfdataset + inputfilename rather than user input
        outname = f.split("/")[-1]
        baseName = f"{args.outputDir}/tfds_{splitext(outname)[0]}"
        
        if args.type == "param":
            dl.RootToParameterPredictionDataset(f,  0.15,baseName+str(fcounter))
            fcounter += 1
        elif args.type == "extrap":
            dl.RootToWindowDataset(f, 0.15, baseName)
        elif args.type == "class":
            dl.RootToClassificationDataset(f, 0.15,baseName+str(fcounter))
            fcounter += 1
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

        self.c1 = None
        self.c2 = None
        self.c3 = None
        self.targets = None
        self.detectorID = None
        self.event_index_arr = None

        self.cylindrical = False
        self.type = None

        self.totalSize = 0

    
    def setNormalization(self, c1Norm:float, c2Norm:float, c3Norm:float):
        self.c1Norm = c1Norm
        self.c2Norm = c2Norm
        self.c3Norm = c3Norm

    def setDetectorRegion(self, detector_region:DetectorRegion=DetectorRegion.FULL):
        self.detectorRegion = detector_region
    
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

    def reshapeTracksForWindow(self, rotateTracks = False, test_size=0.15):
        """
        Organize Input Tracks
        where c1,c2,c3 correspond to x,y,z or r,phi,z
        norm is the scale factor to normalize the data 
        Pad to max length for easy reshaping later
        """

        # get number of tracks
        # Get the number of tracks with at leats *pad_length* number of hits
        totalTracks = len(self.c1)
        if ((self.nTracks > 0) and (self.totalSize < self.nTracks)):
            totalTracks = (self.nTracks - self.totalSize)
            if(totalTracks > len(self.c1)):
                totalTracks = len(self.c1)
            print("curent trackSize:", self.totalSize, "using ", totalTracks, "tracks")
        else:
            print(f"Only {totalTracks} tracks available. Using all {totalTracks} tracks")
        
        track_arr_all = []
        n = 0
        for i in range(len(self.c1)):
            if n > totalTracks:
                break

            # Use only the first hit in a given layer. Remove other hits in the same layer from the track
            ID_arr = self.detectorID[i][0]
            unique_indexes = np.unique(ID_arr, return_index=True)[1]
            

            # clean the track
            if(len(unique_indexes) < 9):
                continue
            
            
            # remove negative detector index
            # unique_indexes = [a for a in unique_indexes if ID_arr[a] >= 0]

            c1_arr = [a for a in self.c1[i][0][unique_indexes]]
            c2_arr = [a for a in self.c2[i][0][unique_indexes]]
            c3_arr = [a for a in self.c3[i][0][unique_indexes]]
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
            seen = set()
            ID_arr = [int(x) for x in ID_arr if not (x in seen or seen.add(x))]
            ID_arr = np.array(ID_arr)
            
            
            
            if random.random() < 0.2:
                # print("Before", ID_arr)
                # print("Before", sortedIndex)
                random_number = np.random.choice([1, 2, 3, 4, 5])
                sortedIndex = np.delete(sortedIndex, random_number - 1)
                ID_arr = np.delete(ID_arr, random_number - 1)
                # print("After", ID_arr)
                # print("After", sortedIndex)
        
            
            # pre sort the array here
            c1_arr = c1_arr[sortedIndex]
            c2_arr = c2_arr[sortedIndex]
            c3_arr = c3_arr[sortedIndex]
            # append the exit condition that a copy of the last hit, but the ID for this is 215
            c1_arr = np.append(c1_arr, [c1_arr[-1]], axis = 0)
            c2_arr = np.append(c2_arr, [c2_arr[-1]], axis = 0)
            c3_arr = np.append(c3_arr, [c3_arr[-1]], axis = 0)
            ID_arr = np.append(ID_arr, 215)
            
            ##################
            dID = tf.one_hot(ID_arr, self.nLayers) # 216 = max number of layers
            track = np.hstack((c1_arr, c2_arr, c3_arr, dID))
            ###################

            if rotateTracks: self.rotateTracks(track)
            zeros = np.zeros((self.pad_length,track.shape[1]))+999
            track = np.vstack((track,zeros)) #zero pad tracks                  
            # exit(1)
            # if(not n
            # embed()
            # for i in range(len(track)):
            #     print(track[i][:3], np.argmax(track[i][3:]))
            # Used a track
            n+=1
            track_arr_all.append(track)

        track_arr_all = np.concatenate( track_arr_all, axis=0 )
        

        return track_arr_all
    
    def reshapeFullPaddedTracksForClass(self, rotateTracks = False, detectorRegion:DetectorRegion=None,test_size = 0.15):
        """
        Organize Input Tracks
        where c2,c2,c3 correspond to x,y,z or r,phi,z
        norm is the scale factor to normalize the data 
        Pad to max length for easy reshaping later
        """
        # get number of tracks
        # Get the number of tracks with at leats *pad_length* number of hits
        totalTracks = len(self.c1)

        if(len(self.c1) != len(self.detectorID)):
            print("DetectorID lenght is not the same as track length")
            print("Track len", len(self.c1))
            print("Param len", len(self.detectorID))

        if ((self.nTracks > 0) and (self.totalSize < self.nTracks)):
            totalTracks = (self.nTracks - self.totalSize)
            if(totalTracks > len(self.c1)):
                totalTracks = len(self.c1)
            print("curent trackSize:", self.totalSize, "using ", totalTracks, "tracks")
        else:
            print(f"Only {totalTracks} tracks available. Using all {totalTracks} tracks")
        
        inputTrack_arr_train = []
        target_arr_train = []
        inputTrack_arr_test = []
        target_arr_test = []

        completed = False
        # coordinate input and target input should have the same length
        totalSizeUsed = 0
        for i in range(len(self.c1)):
            if(self.targets[i] < 0):
                continue
            
            # Simple flag for skipping tracks with event_index -1
            if(self.event_index_arr[i] < 0):
                # print("Skipping track with event_index -1", self.event_index_arr[i])
                continue

            # l = len(self.c1[i])
            # c1_arr = np.asarray(self.c1[i]).reshape(l,1) / self.c1Norm
            # c2_arr = np.asarray(self.c2[i]).reshape(l,1) / self.c2Norm
            # c3_arr = np.asarray(self.c3[i]).reshape(l,1) / self.c3Norm
            # track_all = np.hstack((c1_arr, c2_arr, c3_arr)) 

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

            if rotateTracks: self.rotateTracks(track)

            # for now remove all the track with holes
            # if(not np.all(track)):
            #     print("Track has holes")
            #     continue

            if (random.random() < test_size):
                inputTrack_arr_test.append(track)
                target_arr_test.append(self.targets[i])
                self.totalSize += 1 
                totalSizeUsed +=1
            else:
                inputTrack_arr_train.append(track)
                target_arr_train.append(self.targets[i])
                self.totalSize += 1  
                totalSizeUsed +=1

            if(totalSizeUsed >= totalTracks):
                break      

            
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

        print("Total size: ", self.totalSize)
        if(len(target_arr_train) > 0):
            print(inputTrack_arr_train.shape)
        if(len(inputTrack_arr_test) > 0):
            print(inputTrack_arr_test.shape)
        print(f"Number of 0s in target_arr_train: {np.count_nonzero(target_arr_train == 0)}")
        print(f"Number of 1s in target_arr_train: {np.count_nonzero(target_arr_train == 1)}")
        print(f"Number of 0s in target_arr_test: {np.count_nonzero(target_arr_test == 0)}")
        print(f"Number of 1s in target_arr_test: {np.count_nonzero(target_arr_test == 1)}")
        return inputTrack_arr_train, inputTrack_arr_test, target_arr_train, target_arr_test


    def reshapeFullPaddedTracksForParam(self, rotateTracks = False, detectorRegion:DetectorRegion=None,test_size = 0.15):
        """
        Organize Input Tracks
        where c2,c2,c3 correspond to x,y,z or r,phi,z
        norm is the scale factor to normalize the data 
        Pad to max length for easy reshaping later
        """
        # get number of tracks
        # Get the number of tracks with at leats *pad_length* number of hits
        totalTracks = len(self.c1)
        if ((self.nTracks > 0) and (self.totalSize < self.nTracks)):
            totalTracks = (self.nTracks - self.totalSize)
            if(totalTracks > len(self.c1)):
                totalTracks = len(self.c1)
            print("curent trackSize:", self.totalSize, "using", totalTracks, "tracks with", len(self.c1), "avalible")
        else:
            print(f"Only {totalTracks} tracks available. Using all {totalTracks} tracks")
        
        inputTrack_arr_train = []
        target_arr_train = []
        inputTrack_arr_test = []
        target_arr_test = []

        completed = False
        # coordinate input and target input should have the same length
        for i in range(totalTracks):            
            # Use only the first hit in a given layer. Remove other hits in the same layer from the track
            ID_arr = self.detectorID["truth_track_hit_fineID"][i][0]
            unique_indexes = np.unique(ID_arr, return_index=True)[1]
            
            # print("ID_arr", len(ID_arr))
            # print("unique_indexes", len(unique_indexes))
            ### clean hits in the inner 4 most layer, which are labelled as [16-19], 20 fineID is the outermost pixel layer
            # tempIndexList = []
            # for index in unique_indexes:
            #     if(ID_arr[index] >= 16 and ID_arr[index] <= 19):
            #         print(ID_arr[index])
            #         continue
            #     tempIndexList.append(index)
            
            # print("unique_indexes", len(tempIndexList))
            # unique_indexes = tempIndexList

            l = len(unique_indexes)
            c1_arr = (np.asarray(self.c1[i][0][unique_indexes]).reshape(l,1)) / self.c1Norm
            c2_arr = (np.asarray(self.c2[i][0][unique_indexes]).reshape(l,1)) / self.c2Norm
            c3_arr = (np.asarray(self.c3[i][0][unique_indexes]).reshape(l,1)) / self.c3Norm

            # sort the hits in R
            distance_arr = np.sqrt(np.square(c1_arr) + np.square(c2_arr) + np.square(c3_arr)).reshape(l)
            sortedIndex = np.argsort(distance_arr)

            if len(sortedIndex) > self.pad_length:
                sortedIndex = sortedIndex[:self.pad_length]


            # Create the track
            track = np.hstack((c1_arr[sortedIndex], c2_arr[sortedIndex], c3_arr[sortedIndex])) 
            
            if(len(sortedIndex) <= 3): 
                continue

            # Pad it
            if len(track) > self.pad_length:
                track = track[:self.pad_length]
            else:
                track = np.vstack((track,np.zeros((self.pad_length - track.shape[0], track.shape[1])))) #zero pad tracks

            if (random.random() < test_size):
            # if (i < 110):
                inputTrack_arr_test.append(track)
                target_arr_test.append(self.targets[i])
                self.totalSize += 1 
            else:
                inputTrack_arr_train.append(track)
                target_arr_train.append(self.targets[i])
                self.totalSize += 1 

            # if(not np.all(track)):
                # continue
            #     l = len(self.c1[i][0])
            #     c1_arr = np.asarray(self.c1[i][0]).reshape(l,1) / self.c1Norm
            #     c2_arr = np.asarray(self.c2[i][0]).reshape(l,1) / self.c2Norm
            #     c3_arr = np.asarray(self.c3[i][0]).reshape(l,1) / self.c3Norm
            #     track = np.hstack((c1_arr, c2_arr, c3_arr)) 

            #     print("Track", track)
            #     print("Target", self.targets[i])
            #     print("ID", self.detectorID["truth_track_hit_fineID"][i][0])

            # if (np.isnan(track).any()):
            #     print("nan found")
            #     continue
       

        inputTrack_arr_train = np.concatenate( inputTrack_arr_train, axis=0 )
        inputTrack_arr_test = np.concatenate( inputTrack_arr_test, axis=0 )
        target_arr_train = np.array(target_arr_train)
        target_arr_test = np.array(target_arr_test)

        inputTrack_arr_shape = int(inputTrack_arr_train.shape[0] / self.pad_length)
        inputTrack_arr_train = inputTrack_arr_train.reshape(inputTrack_arr_shape, self.pad_length, 3)

        inputTrack_arr_shape = int(inputTrack_arr_test.shape[0] / self.pad_length)
        inputTrack_arr_test = inputTrack_arr_test.reshape(inputTrack_arr_shape, self.pad_length, 3)

        print("Total size: ", self.totalSize)
        print(inputTrack_arr_train.shape)
        print(inputTrack_arr_test.shape)
        return inputTrack_arr_train, inputTrack_arr_test, target_arr_train, target_arr_test



    def rotateTracks(self, trackArr):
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

    def RootToClassificationDataset(self, filepath:str, test_size = 0.15,baseOutName = "test"):
        if self.cylindrical:
            self.coordinate_branches = ["r","phi", "z"]
            self.setNormalization(1015, 3.15, 3000)
        else:
            self.coordinate_branches = ["x","y","z"]
            self.setNormalization(1015, 1015, 3000)        

        detector_branches = ["custom_layerID"]

        combined_inputTrack_arr_train = np.array([])
        combined_inputTrack_arr_test = np.array([])
        combined_target_arr_train = np.array([])
        combined_target_arr_test = np.array([])

        with uproot.open(filepath) as f:
            truthTree = f["FPGATrackSimHoughRootOutput"]
            for batch in truthTree.iterate(step_size=10000, library='np'):
                # get all the branches
                self.c1 = np.array(batch[self.coordinate_branches[0]])
                self.c2 = np.array(batch[self.coordinate_branches[1]])
                self.c3 = np.array(batch[self.coordinate_branches[2]])
                self.detectorID = np.array(batch[detector_branches[0]])

                targets_arr = np.array(batch["candidate_barcodefrac"])
                self.event_index_arr = np.array(batch["candidate_eventindex"])
                targets = []
                for arr in targets_arr:
                    # print(arr)
                    if arr > 0.95:
                        targets.append(1) # Change to 0 == true, 1 ==false
                    elif arr < 0.8:
                        targets.append(0)
                    else:
                        targets.append(-1) # Can filter these out later

                self.targets = np.array(targets).reshape(-1,1)
                self.setTargetNormalization(np.array([1]))

                inputTrack_arr_train, inputTrack_arr_test, target_arr_train, target_arr_test = self.reshapeFullPaddedTracksForClass(rotateTracks=True, detectorRegion=None, test_size=test_size)
                if (np.count_nonzero(target_arr_test == 1) == 0) and (np.count_nonzero(target_arr_test == 0) == 0):
                    continue       
                if(len(combined_inputTrack_arr_train) == 0):
                    combined_inputTrack_arr_train = inputTrack_arr_train
                    combined_inputTrack_arr_test = inputTrack_arr_test
                    combined_target_arr_train = target_arr_train
                    combined_target_arr_test = target_arr_test
                else:
                    if(len(target_arr_train)):
                        combined_inputTrack_arr_train = np.concatenate((combined_inputTrack_arr_train, inputTrack_arr_train))
                        combined_target_arr_train = np.concatenate((combined_target_arr_train, target_arr_train))
                    if(len(target_arr_test)):
                        combined_inputTrack_arr_test = np.concatenate((combined_inputTrack_arr_test, inputTrack_arr_test))
                        combined_target_arr_test = np.concatenate((combined_target_arr_test, target_arr_test))

                print("combined_inputTrack_arr_train: ", combined_inputTrack_arr_train.shape)
                print("combined_inputTrack_arr_test: ", combined_inputTrack_arr_test.shape)
                print("combined_target_arr_train: ", combined_target_arr_train.shape)
                print("combined_target_arr_test: ", combined_target_arr_test.shape)

                if((self.totalSize >= self.nTracks) and (self.nTracks > 0)):
                    break
        
        dataset_train_target = tf.data.Dataset.from_tensor_slices(combined_target_arr_train)
        dataset_train = tf.data.Dataset.from_tensor_slices(combined_inputTrack_arr_train)
        # add targets
        dataset_train = tf.data.Dataset.zip(dataset_train, dataset_train_target)
        dataset_train = dataset_train.shuffle(dataset_train.cardinality())

        dataset_test_target = tf.data.Dataset.from_tensor_slices(combined_target_arr_test)
        dataset_test = tf.data.Dataset.from_tensor_slices(combined_inputTrack_arr_test)
        dataset_test = dataset_test.shuffle(dataset_test.cardinality())
        # add targets
        dataset_test = tf.data.Dataset.zip(dataset_test, dataset_test_target)
        self.saveDataSet(dataset_train, baseOutName + "_train")
        self.saveDataSet(dataset_test, baseOutName + "_test")

        # return dataset_train, dataset_test
    
    def RootToParameterPredictionDataset(self, filepath:str, test_size=0.15,baseOutName = "test"):

        if self.cylindrical:
            self.coordinate_branches = ["truth_track_hit_R","truth_track_hit_phi", "truth_track_hit_z"]
            self.setNormalization(1015, 3.15, 3000)
        else:
            self.coordinate_branches = ["truth_track_hit_x","truth_track_hit_y","truth_track_hit_z"]
            self.setNormalization(1015., 1015., 3000.)
            # self.setNormalization(1., 1., 1.)

        target_branches_forCalculation=["truth_d0", "truth_z0", "truth_q", "truth_phi", "truth_pt", "truth_eta"]
        final_target_branches = ['truth_qpt', 'truth_eta', 'truth_phi', 'truth_d0', 'truth_z0']
        self.setTargetNormalization(np.array((1/1000., 5, 3.15, 2, 200)))
        # self.setTargetNormalization(np.array((1, 1, 1, 1, 1)))


        detector_branches = ["truth_track_hit_fineID"]

        with uproot.open(filepath) as f:
            truthTree = f["FPGATrackSimTruthTree"]
            coordinate_dict = truthTree.arrays(self.coordinate_branches, library='np')
            targets_dict = truthTree.arrays(target_branches_forCalculation, library='np')
            self.detectorID = truthTree.arrays(detector_branches, library='np')

        # further filter by truth barcode?
        truth_qpt   = np.concatenate(targets_dict["truth_q"] / targets_dict["truth_pt"], axis=0)
        truth_eta   = (np.concatenate(targets_dict["truth_eta"], axis=0))
        truth_phi   = (np.concatenate(targets_dict["truth_phi"], axis=0))
        truth_d0    = np.concatenate(targets_dict["truth_d0"], axis=0) 
        truth_z0    = np.concatenate(targets_dict["truth_z0"], axis=0)
        
        self.c1 = coordinate_dict[self.coordinate_branches[0]]
        self.c2 = coordinate_dict[self.coordinate_branches[1]]
        self.c3 = coordinate_dict[self.coordinate_branches[2]]

        if(len(truth_qpt) != len(self.c1)):
            print("Track and param length are not the same")
            print("Track len", len(self.c1))
            print("Param len", len(truth_qpt))

            for i in range(len(targets_dict["truth_q"])):
                if(len(targets_dict["truth_q"][i]) != 1):
                    print("mismatch at index ", i)
                    print(targets_dict["truth_pt"][i])
                    print(coordinate_dict[self.coordinate_branches[0]][i])
                    print(coordinate_dict[self.coordinate_branches[0]][i])
                    print(coordinate_dict[self.coordinate_branches[0]][i])

            exit(1)


        targets = np.vstack((truth_qpt, truth_eta, truth_phi, truth_d0, truth_z0))
        targets = np.swapaxes(targets, 0, 1)

        # Format q/pt, eta, phi, d0, z0
        # assume lowest pt value is 1 GeV
        targets /= self.targetNorm
        self.targets = targets
        inputTrack_arr_train, inputTrack_arr_test, target_arr_train, target_arr_test = self.reshapeFullPaddedTracksForParam( rotateTracks=False, test_size=test_size)

        dataset_train_target = tf.data.Dataset.from_tensor_slices(target_arr_train)
        dataset_train = tf.data.Dataset.from_tensor_slices(inputTrack_arr_train)
        # add targets
        dataset_train = tf.data.Dataset.zip((dataset_train, dataset_train_target))

        dataset_test_target = tf.data.Dataset.from_tensor_slices(target_arr_test)
        dataset_test = tf.data.Dataset.from_tensor_slices(inputTrack_arr_test)
        # add targets
        dataset_test = tf.data.Dataset.zip((dataset_test, dataset_test_target))
        
        self.saveDataSet(dataset_train, baseOutName + "_train")
        self.saveDataSet(dataset_test, baseOutName + "_test")




    def RootToWindowDataset(self, filepath:str, test_size=0.15,baseOutName = "test"):
        """
        Function to create tensorflow dataset from root file
        """       
        # combined_inputTrack_arr_train = np.array([])
        # combined_inputTrack_arr_test = np.array([])
        

        
        self.coordinate_branches = ["truth_track_hit_x","truth_track_hit_y","truth_track_hit_z"]
        self.setNormalization(1015., 1015., 3000.)
        # self.setNormalization(1., 1., 1.)

        detector_branches = ["truth_track_hit_fineID"]
        fileCounter = 0
        with uproot.open(filepath) as f:
            truthTree = f["FPGATrackSimTruthTree"]
            # print(f"PS:",truthTree.keys())
            # # return
            # coordinate_dict = truthTree.arrays(self.coordinate_branches, library='np')
            # self.detectorID = truthTree.arrays(detector_branches, library='np')
            for batch in truthTree.iterate(step_size=10000, library='np'):
                # get all the branches
                self.c1 = np.array(batch[self.coordinate_branches[0]])
                self.c2 = np.array(batch[self.coordinate_branches[1]])
                self.c3 = np.array(batch[self.coordinate_branches[2]])
                self.detectorID = np.array(batch[detector_branches[0]])

                track_arr_all = self.reshapeTracksForWindow(test_size=test_size)
                
                if((self.totalSize >= self.nTracks) and (self.nTracks > 0)):
                    break
        
                def filter_func(x):
                    #filter out zero padding
                    return tf.reduce_all(x!=999)
                
                self.setTargetNormalization(np.array([self.c1Norm, self.c2Norm, self.c3Norm]))
                # Inputs are 3 features per hit + expected detector ID of next hit
                # targets are coordinates of the next hit
                
                #The following subsection is for using all tracks, creating windows from it, shuffling it and creating test train and validation set.
                dataset_window_all = tf.data.Dataset.from_tensor_slices(track_arr_all) #Create dataset
                dataset_window_all = dataset_window_all.window(self.pad_length+1,shift=1,stride=1) #Perform sliding window keeping the target in the window
                dataset_window_all = dataset_window_all.flat_map(lambda x: x.batch(self.pad_length+1)) # window shaping
                dataset_window_all = dataset_window_all.filter(filter_func) # Remove zero padded rows
                dataset_window_all = dataset_window_all.map(lambda window: ((window[:-1, 0:3], window[-1,3:]), window[-1][0:3])) #Create inputs and targets
                            
                
                dataset_size = dataset_window_all.reduce(0, lambda x, _: x + 1).numpy()
                dataset_window_all = dataset_window_all.shuffle(buffer_size = dataset_size)

                # Split the dataset
                dataset_train = dataset_window_all.take(int((1 - test_size) * dataset_size))
                dataset_test = dataset_window_all.skip(int((1 - test_size) * dataset_size)) 
                # print("dataset_train: ", dataset_train.shape)
                # print("dataset_test: ", dataset_test.shape)
                # for i,j in dataset_train.take(10):
                #     print(i[0],np.argmax(i[1]),j)
                
                # if fileCounter==2:

                self.saveDataSet(dataset_train, baseOutName + "_train_" + str(fileCounter))
                self.saveDataSet(dataset_test, baseOutName + "_test_" + str(fileCounter))
                fileCounter += 1


    def saveDataSet(self, ds, dsName):
        print("Saving dataset to ", dsName)
        ds.save(dsName)



if __name__ == "__main__":
    main()