import argparse 
import tensorflow as tf
from random import shuffle
import json
import numpy as np
import os

parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input",    type=str, default='/usatlas/u/agekow/trackingPickles/formatted/', help="file path to tdData data")
parser.add_argument("-o", "--outputDir",   type=str, default='/usatlas/u/agekow/trackingPickles/formatted/', help="file path to output data folder")
parser.add_argument("-n", "--nFiles",   type=int, default=1,    help="number of output files to merge into")

args = parser.parse_args()


def makeDataset(fileList):
    training_data = None
    for line in fileList:
        print("loading", line)
        dataset = tf.data.Dataset.load(line)
        if training_data is not None:
            training_data = training_data.concatenate(dataset)
        else:
            training_data = dataset

    return training_data

def main():


    fileListTrain = []
    fileListTest = []
    metadata = None
    with open(args.input, "r") as f:
        for i,line in enumerate(f):
            # first line should be metadata json
            if i == 0:
                metadata = extractJson(line)
                continue

            # load the training and testing datasets
            line = line.strip()
            file_name = line.split("/")[-1]
            if("#" in line): 
                continue

            if "train" in file_name:
                fileListTrain.append(line)

            if "test" in file_name:
                fileListTest.append(line)

    # shuffle the file list
    shuffle(fileListTrain)
    shuffle(fileListTest)

    outFileList = []
    index = 0

    os.system("mkdir -vp " + args.outputDir)


    # train list
    for fileList in split(fileListTrain, args.nFiles):
        ds = makeDataset(fileList)

        fileName = args.outputDir + "/combined_train_" + str(index)
        index += 1
        ds.save(fileName)
        outFileList.append(fileName)
        print("train data len ", ds.cardinality().numpy())
        break

    # test list
    index = 0
    for fileList in split(fileListTest, args.nFiles):
        ds = makeDataset(fileList)

        fileName = args.outputDir + "/combined_test_" + str(index)
        index += 1
        ds.save(fileName)
        outFileList.append(fileName)
        print("test data len ", ds.cardinality().numpy())
        break

   
    #output
    textFileList = open(f"{args.outputDir}/datasetList.txt", "w")

    json.dump(metadata, textFileList, default=int)
    textFileList.write("\n")

    for fileName in outFileList:
        textFileList.write(fileName + "\n")
    textFileList.close()


def extractJson(line):
    import re
    json_pattern = re.compile(r'\{.*?\}', re.DOTALL)
    # Search for the JSON part in the content
    match = json_pattern.search(line)
    if match:
        json_str = match.group(0)  # Extract the JSON string
        try:
            # Parse the JSON string into a dictionary
            data_options = json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON: {e}")

    return data_options
    
   
def divide_chunks(l, n):
    # looping till length l
    for i in range(0, len(l), n): 
        yield l[i:i + n]

def split(a, n):
    k, m = divmod(len(a), n)
    return (a[i*k+min(i, m):(i+1)*k+min(i+1, m)] for i in range(n))

if __name__ == "__main__":
    main()
    # tf.profiler.experimental.stop()
