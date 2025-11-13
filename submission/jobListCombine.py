import os



jobList = []


# jobList.append({"name":"Dataset_c0", "input":"/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap/datasetList.txt",            "outputDir":"/usatlas/u/sabidi/atlasDisk/tfData/v10/combinedSmall_extrap", "nFiles": 1})
# jobList.append({"name":"Dataset_c1", "input":"/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_pixelOnly/datasetList.txt",  "outputDir":"/usatlas/u/sabidi/atlasDisk/tfData/v10/combinedSmall_extrap_pixelOnly", "nFiles": 1})
# jobList.append({"name":"Dataset_c2", "input":"/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_stripOnly/datasetList.txt",  "outputDir":"/usatlas/u/sabidi/atlasDisk/tfData/v10/combinedSmall_extrap_stripOnly", "nFiles": 1})
# jobList.append({"name":"Dataset_c3", "input":"/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_barrelOnly/datasetList.txt", "outputDir":"/usatlas/u/sabidi/atlasDisk/tfData/v10/combinedSmall_extrap_barrelOnly", "nFiles": 1})
# jobList.append({"name":"Dataset_c4", "input":"/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_ecOnly/datasetList.txt",     "outputDir":"/usatlas/u/sabidi/atlasDisk/tfData/v10/combinedSmall_extrap_ecOnly", "nFiles": 1})
# jobList.append({"name":"Dataset_c5", "input":"/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_4window/datasetList.txt",    "outputDir":"/usatlas/u/sabidi/atlasDisk/tfData/v10/combinedSmall_extrap_4window", "nFiles": 0})

# jobList.append({"name":"Dataset_h0", "input":"/gpfs/mnt/atlasgpfs01/usatlas/workarea/sabidi/tfData/HT_v5/class/datasetList.txt",    "outputDir":"/usatlas/u/sabidi/atlasDisk/tfData/HT_v5/combined_class", "nFiles": 1})
# jobList.append({"name":"Dataset_h1", "input":"/gpfs/mnt/atlasgpfs01/usatlas/workarea/sabidi/tfData/HT_v5/param/datasetList.txt",    "outputDir":"/usatlas/u/sabidi/atlasDisk/tfData/HT_v5/combined_param", "nFiles": 1})
# jobList.append({"name":"Dataset_h3", "input":"/usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_oustideIn/datasetList.txt",    "outputDir":"/usatlas/u/sabidi/atlasDisk/tfData/v10/combined_extrap_oustideIn", "nFiles": 1})
jobList.append({"name":"Dataset_F600_region0", "input":"/data/pusharma/tfData/F600_region0/extrap/datasetList.txt",    "outputDir":"/data/pusharma/tfData/F600_region0/combined_extrap", "nFiles": 1})

print(jobList)
