#!/usr/bin/env python

import os, sys
import argparse
from jobSubmission import *

parser = argparse.ArgumentParser()
parser.add_argument("--queue",                      default = "workday", type = str,        help = "Queue to submit to.")
parser.add_argument("--dryRun",                     default = False, action='store_true',   help = "Does not submit to anything") 
parser.add_argument("--runLocal",                   default = False, action='store_true',   help = "Run in parallel") 
parser.add_argument("--runInteractive",             default = False, action='store_true',   help = "Run in interactive move") 
parser.add_argument("--submitCondor",               default = False, action='store_true',   help = "Submit jobs to the batch") 
parser.add_argument("--submitSlurm",                default = False, action='store_true',   help = "Submit jobs to the batch") 
parser.add_argument("--submitCedarContainer",       default = False, action='store_true',   help = "submission for cedarContainer")
parser.add_argument("--jobTime",                    default = "24:00:00", type = str,       help = "Time for a job to run on slurm. Needs to be in format hh:mm:ss")
parser.add_argument("--maxProcs",                   default = 4,     type=int,              help = "Number of parallel processes")
parser.add_argument("--useBNLGPU",                  default = False, action='store_true',   help = "Use BNL GPUs") 
parser.add_argument("--GPUToRequest",               default = 1,     type=int,              help = "Number of GPUs to request") 
parser.add_argument("--GPUMemory",                  default = "19GB", type = str,           help = "Memory for GPU to request")


parser.add_argument("--remergeResplit",             default = False, action='store_true',   help = "expert option to merge and split jobs")
parser.add_argument("--remergeResplitSize",         default = 1,     type = int,            help = "expert option to find how many to merge jobs with")


parser.add_argument("--doTraining",         default = False, action='store_true',   help = "Run jobs for Training") 
parser.add_argument("--doTFDataset",        default = False, action='store_true',   help = "Run jobs for Extrapolation") 
parser.add_argument("--doTFCombine",        default = False, action='store_true',   help = "Run jobs for Extrapolation") 


args = parser.parse_args()
submissionJobList = []

jobCount = 0
if args.doTraining:
    import jobListTraining
    submissionJobList += [jobListTraining.jobList]
    jobCount += 1
if args.doTFDataset:
    import jobListDataset
    submissionJobList += [jobListDataset.jobList]
    jobCount += 1
if args.doTFCombine:
    import jobListCombine
    submissionJobList += [jobListCombine.jobList]
    jobCount += 1


if jobCount == 0:
    print("No Job type was selected")
    exit(1)
if jobCount > 1:
    print("Multiple Job types were selected. Only one at a time is supported")
    exit(1)




def splitJobsinN(job):
    jobList=[]
    for i in range(0,job['nTrainingSplit']):
        temp_job=job.copy()
        if i==job['nTrainingSplit']-1:
            temp_job['name']=f"{job['name']}"
        else:
           temp_job['name']=f"{job['name']}_{i}"
        temp_job['epochs']=job['epochs']/job['nTrainingSplit']
        del temp_job['nTrainingSplit']
        if i!=0:
            temp_job['retrain']='True'
            temp_job['preTrainModelName'] = f"{job['name']}_{i-1}"
        else:
            if 'retrain' in job.keys():
                temp_job['retrain']='True'
                temp_job['preTrainModelName'] = f"{job['preTrainModelName']}"
        jobList.append(temp_job)
    return jobList


def main():
    submissionManager = submissionFactory(args)

    ##############################################################
    ##                     Configure the jobs                   ##
    ##############################################################
    for submissionJob in submissionJobList:
        for job in submissionJob:
            # print("Submitting job: ", job)
            if 'nTrainingSplit' in job.keys():
                print("nTrainingSplit in job", job['nTrainingSplit'])
                splitJobs=splitJobsinN(job)
                for splitJob in splitJobs:
                    bsubBaseDir = "bsub/"
                    if(args.submitCondor): bsubBaseDir = "condor/" 

                    os.system("mkdir -vp " + bsubBaseDir)

                    cmd = ""
                    if args.doTraining: 
                        cmd = _getTrainingCommand(splitJob) 
                    if args.doTFDataset: 
                        cmd = _getTFCmd(splitJob) 
                    if args.doTFCombine: 
                        cmd = _getCombineCmd(splitJob) 

                    cInfo = {}
                    cInfo["jobOutPath"] = bsubBaseDir
                    cInfo["jobOutName"] = splitJob['name']

                    os.system("mkdir -p jobList/%s" % cInfo["jobOutPath"])
                    _writeJobList(cInfo["jobOutPath"], cInfo["jobOutName"], cmd)
                    splitJob['jobOutName']=splitJob['name']
                    splitJob['jobOutPath']=bsubBaseDir
                DAGhandler=DAGGenerator(parentjob=job,splitjobs=splitJobs,jobOutPath=bsubBaseDir,jobOutName=job['name'])
                DAGhandler.process()
                DAGhandler.submitDag()
                continue
            bsubBaseDir = "bsub/"
            if(args.submitCondor): bsubBaseDir = "condor/" 
            elif(args.submitSlurm or args.submitCedarContainer):   bsubBaseDir     = "slurm/" 

            os.system("mkdir -vp " + bsubBaseDir)

            cmd = ""
            if args.doTraining: 
                cmd = _getTrainingCommand(job) 
            if args.doTFDataset: 
                cmd = _getTFCmd(job) 
            if args.doTFCombine: 
                cmd = _getCombineCmd(job) 

            cInfo = {}
            cInfo["jobOutPath"] = bsubBaseDir
            cInfo["jobOutName"] = job['name']

            os.system("mkdir -p jobList/%s" % cInfo["jobOutPath"])
            _writeJobList(cInfo["jobOutPath"], cInfo["jobOutName"], cmd)

            submissionManager.addJob(cInfo)


    ##############################################################
    ##                      Submit the jobs                     ##
    ##############################################################
    ## This is the actual submission to different systems, e.g. condor, batch, grid, local
    ## Information from the jobManager is re-organized here 
    submissionManager.process()
    submissionManager.submitJob()

def _writeJobList(jobOutPath, jobOutName, cmd):
    fileName = "jobList/" + jobOutPath + "/" + jobOutName + ".sh"
    fileObj = open(fileName, 'w')
    fileObj.write("#!/bin/bash\n\n")

    if(args.submitSlurm):
        CWD = os.getcwd()
        fileObj.write("cd " + CWD + "\n")
        fileObj.write("cd ../DeepLearning/" + "\n")
        fileObj.write("source ../setup.sh\n")
        # fileObj.write("source ../../MLEnv/bin/activate\n")
    elif(not (args.runLocal or args.runInteractive)): 
        CWD = os.getcwd()
        fileObj.write("cd " + CWD + "\n")
        fileObj.write("cd ../DeepLearning/" + "\n")
        fileObj.write("source ../setup.sh\n")
    else:
        CWD = os.getcwd()
        fileObj.write("cd " + CWD + "\n")
        fileObj.write("cd ../DeepLearning/" + "\n")


    # fileObj.write("watch -n 10 nvidia-smi \n")
    # fileObj.write("watch -t -n 30 \"nvidia-smi | tee -a logfile\" \n")
        
    fileObj.write(cmd)
    fileObj.write("\n")
    if((args.runLocal or args.runInteractive)):
        CWD = os.getcwd()
        fileObj.write("cd " + CWD + "\n")

    fileObj.close()

    os.system("chmod u+x " + fileName)

def submissionFactory(args):
    if(args.submitCondor):           return submitCondor(args)
    elif(args.submitCedarContainer): return submitCedarContainer(args)
    elif(args.runLocal):             return runLocal(args)
    elif(args.runInteractive):       return runInteractive(args)
    elif(args.submitSlurm):          return submitSlurm(args)
    elif(args.dryRun):               return doDryRun(args)
    else:
        print("You did not enter where to submit to")
        print("-------------------------------------------------")
        exit(1)

def _getTrainingCommand(currJob):
    cmd =  "python src/NNTraining.py "
    cmd += ' --input "%s"' %(currJob['input'])
    cmd += ' --modelName %s' %(currJob['name'])
    cmd += ' --modelType %s' %(currJob['modelType'])
    cmd += ' --verboseLevel 2'

    if("epochs" in currJob):
        cmd += ' --epochs %i' %(currJob['epochs'])

    if("batch" in currJob):
        cmd += ' --batch %i' %(currJob['batch'])

    if("nTracks" in currJob):
        cmd += ' --nTracks %i' %(currJob['nTracks'])

    if("learningRate" in currJob):
        cmd += ' --learningRate %s' %(str(currJob['learningRate']))

    if("nTracks" in currJob):
        cmd += ' --nTracks %s' %(str(currJob['nTracks']))

    if("retrain" in currJob):
        if(currJob["retrain"]):
            cmd += ' --retrain'
            cmd += ' --preTrainModelName %s' %(str(currJob['preTrainModelName']))

    if("NNType" in currJob):
        cmd += ' --NNType %s' %(str(currJob['NNType']))


    if("forceAllEpoch" in currJob):
        if(currJob["forceAllEpoch"]):
            cmd += ' --forceAllEpochs'
    
    if("doPruning" in currJob):
        if(currJob["doPruning"]):
            cmd += ' --doPruning'
    
    if("PruningThreshold" in currJob):
        cmd += ' --PruningThreshold %s' %(str(currJob['PruningThreshold']))
    
    
    if("doQuantization" in currJob):
        if(currJob["doQuantization"]):
            cmd += ' --doQuantization'
    
    if("QuantizationBits" in currJob):
        cmd += ' --QuantizationBits %s' %(str(currJob['QuantizationBits']))

    return cmd

def _getCombineCmd(currJob):
    cmd =  "python src/combineDataset.py "
    cmd += ' --input "%s"' %(currJob['input'])
    cmd += ' --outputDir %s' %(currJob['outputDir'])
    cmd += ' --nFiles %i' %(currJob['nFiles'])

    return cmd


def _getTFCmd(currJob):
    if(currJob['inputType'] == "HT"):
        cmd =  "python src/makeDatasetFromNtuple.py "
    else:
        cmd =  "python src/makeDatasetFromNTupleATH.py "

    cmd += ' --inputFile "%s"' %(currJob['inputFile'])
    cmd += ' --outputDir %s' %(currJob['outputDir'])
    cmd += ' --type %s' %(currJob['type'])
    cmd += ' --windowSize %i' %(currJob['windowSize'])

    if("nTracks" in currJob):
        cmd += ' --nTracks %i' %(currJob['nTracks'])

    if("detectorRegion" in currJob):
        cmd += ' --detectorRegion %i' %(currJob['detectorRegion'])

    if("extrapRegion" in currJob):
        cmd += ' --extrapRegion %i' %(currJob['extrapRegion'])


    if("cylindrical" in currJob):
        if(currJob["cylindrical"]):
            cmd += ' --cylindrical'

    if("outsideIn" in currJob):
        if(currJob["outsideIn"]):
            cmd += ' --outsideIn'



    return cmd


if __name__ == '__main__':
  sys.exit( main() )
