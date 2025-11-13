import os

hostname=os.uname()[1]
if "bnl" in hostname:
    input_path_base="/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/"
    output_path_base="/usatlas/u/sabidi/atlasDisk/tfData/"
else:
    input_path_base="/home/pusharma/TrackMLTraining/"
    output_path_base="/data/pusharma/tfData/"

jobList = []


# jobList.append({"name":"Dataset_e1_windowSize4_big", "inputFile":"/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/submission/Data_extrap.txt", "outputDir": "/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap", "type":"extrap", "windowSize": 3, "inputType": "athena"})
# jobList.append({"name":"Dataset_e1", "inputFile":"/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/submission/Data_extrap.txt", "outputDir": "/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_pixelOnly", "type":"extrap", "windowSize": 3, "inputType": "athena", "extrapRegion": 2})
# jobList.append({"name":"Dataset_e2", "inputFile":"/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/submission/Data_extrap.txt", "outputDir": "/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_stripOnly", "type":"extrap", "windowSize": 3, "inputType": "athena", "extrapRegion": 3})
# jobList.append({"name":"Dataset_e3", "inputFile":"/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/submission/Data_extrap.txt", "outputDir": "/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_barrelOnly", "type":"extrap", "windowSize": 3, "inputType": "athena", "extrapRegion": 4})
# jobList.append({"name":"Dataset_e4", "inputFile":"/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/submission/Data_extrap.txt", "outputDir": "/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_ecOnly", "type":"extrap", "windowSize": 3, "inputType": "athena", "extrapRegion": 5})
# jobList.append({"name":"Dataset_e5", "inputFile":"/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/submission/Data_extrap.txt", "outputDir": "/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_4window", "type":"extrap", "windowSize": 4, "inputType": "athena"})

# jobList.append({"name":"Dataset_eOutSideIn", "inputFile":"/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/submission/Data_extrap.txt", "outputDir": "/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_oustideIn", "type":"extrap", "windowSize": 3, "inputType": "athena", "outsideIn": True})


# jobList.append({"name":"Dataset_p1", "inputFile":"/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/submission/Data_param.txt", "outputDir": "/usatlas/u/sabidi/atlasDisk/tfData/v10/param", "type":"param", "windowSize": 10, "inputType": "athena"})
# jobList.append({"name":"Dataset_c1", "inputFile":"/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/submission/Data_class.txt", "outputDir": "/usatlas/u/sabidi/atlasDisk/tfData/v10/class", "type":"class", "windowSize": 10, "inputType": "athena"})


# jobList.append({"name":"Dataset_e6", "inputFile":"/gpfs/mnt/atlasgpfs01/usatlas/data/sabidi/Tracking/TrackMLTraining/submission/Data_HT_param_extrap.txt", "outputDir": "/usatlas/u/sabidi/atlasDisk/tfData/HT_v5/extrap/", "type":"extrap", "windowSize": 3, "inputType":"HT"})
# jobList.append({"name":"Dataset_F600_region0_param", "inputFile":"/data/vcavaliere/HoughRootOutput_1Mevents.root", "outputDir": "/data/pusharma/tfData/F600_region0", "type":"param", "windowSize": 10, "inputType":"HT"})
jobList.append({"name":"Dataset_F600_region0_stage1_param", "inputFile":"/data/pusharma/DataFromKevin/datasetStage1.txt", "outputDir": "/data/pusharma/tfData/F600_region0/stage1/param", "type":"param", "windowSize": 5, "inputType":"HT"})
jobList.append({"name":"Dataset_F600_region0_stage1_class", "inputFile":"/data/pusharma/DataFromKevin/datasetStage1.txt", "outputDir": "/data/pusharma/tfData/F600_region0/stage1/class", "type":"class", "windowSize": 5, "inputType":"HT"})
jobList.append({"name":"Dataset_extrap_boundaryCondition", "inputFile":"/data/vcavaliere/HoughRootOutput_700k_1502.root", "outputDir": "/data/pusharma/tfData/F600_region0/extrap_boundaryCondition", "type":"extrap", "windowSize": 4, "inputType":"HT"})


print(jobList)
