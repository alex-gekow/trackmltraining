import os

hostname=os.uname()[1]
if "bnl" in hostname:
    input_path_base="/usatlas/u/sabidi/atlasDisk/tfData/"
else:
    input_path_base="/data/sabidi/tfData/"

jobList = [


# {"name":"Ath_Extrap_v51_6_superBig",  "input":f"{input_path_base}/v10/combined_extrap/datasetList.txt",              "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"superBig", 'nTrainingSplit':5},

# {"name":"Ath_Extrap_v51_6_superBig",  "input":f"{input_path_base}/v10/combined_extrap/datasetList.txt",              "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"superBig", },
# {"name":"Ath_Extrap_v51_6_nominal",   "input":f"{input_path_base}/v10/combined_extrap/datasetList.txt",              "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"big_noDrop", },
# {"name":"Ath_Extrap_v51_6_4Window",   "input":f"{input_path_base}/v10/combined_extrap_4window/datasetList.txt",      "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"big_noDrop", },
# {"name":"Ath_Extrap_v51_6_barOnly",   "input":f"{input_path_base}/v10/combined_extrap_barrelOnly/datasetList.txt",   "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"big_noDrop", },
# {"name":"Ath_Extrap_v51_6_ecOnly",    "input":f"{input_path_base}/v10/combined_extrap_ecOnly/datasetList.txt",       "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"big_noDrop", },
# {"name":"Ath_Extrap_v51_6_pixOnly",   "input":f"{input_path_base}/v10/combined_extrap_pixelOnly/datasetList.txt",    "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"big_noDrop", },
# {"name":"Ath_Extrap_v51_6_srpOnly",   "input":f"{input_path_base}/v10/combined_extrap_stripOnly/datasetList.txt",    "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"big_noDrop", },

# {"name":"Ath_Extrap_v51_6_tanH_superBig",  "input":f"{input_path_base}/v10/combined_extrap/datasetList.txt",              "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"superBigtanH", },
# {"name":"Ath_Extrap_v51_6_tanH_nominal",   "input":f"{input_path_base}/v10/combined_extrap/datasetList.txt",              "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"bigtanH", },
# {"name":"Ath_Extrap_v51_6_tanH_4Window",   "input":f"{input_path_base}/v10/combined_extrap_4window/datasetList.txt",      "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"bigtanH", },
# {"name":"Ath_Extrap_v51_6_tanH_barOnly",   "input":f"{input_path_base}/v10/combined_extrap_barrelOnly/datasetList.txt",   "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"bigtanH", },
# {"name":"Ath_Extrap_v51_6_tanH_ecOnly",    "input":f"{input_path_base}/v10/combined_extrap_ecOnly/datasetList.txt",       "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"bigtanH", },
# {"name":"Ath_Extrap_v51_6_tanH_pixOnly",   "input":f"{input_path_base}/v10/combined_extrap_pixelOnly/datasetList.txt",    "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"bigtanH", },
# {"name":"Ath_Extrap_v51_6_tanH_srpOnly",   "input":f"{input_path_base}/v10/combined_extrap_stripOnly/datasetList.txt",    "modelType":"extrap",   "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"bigtanH", },




#  {"name":"Ath_Extrap_v47_full_v3",               "input":f"{input_path_base}/v10/extrap/datasetList.txt",         "modelType":"extrap",   "epochs":10, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.02, 'NNType':"big_noDrop" },
#  {"name":"Ath_Extrap_v47_full_v10",               "input":"/home/sabidi/Tracking/TrackMLTraining/submission/testList.txt",         "modelType":"extrap",   "epochs":1, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.02, 'NNType':"big_noDrop" },
#{"name":"Ath_Extrap_v47",                "input":f"{input_path_base}/v10/extrap/datasetList.txt",         "modelType":"extrap",   "epochs":20, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.02, 'NNType':"big_noDrop" },
# {"name":"Ath_Extrap_v49",                "input":f"{input_path_base}/v10/extrap/datasetList.txt",         "modelType":"extrap",   "epochs":5, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"big_noDrop", "retrain": True, "preTrainModelName":"Ath_Extrap_v47_long" },
#{"name":"Ath_Extrap_v50_t3",                "input":f"{input_path_base}/v10/extrap/datasetList.txt",         "modelType":"extrap",   "epochs":20, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"big_noDrop", "retrain": True, "preTrainModelName":"Ath_Extrap_v47_long" },
# {"name":"Ath_Extrap_v50_t2",                "input":f"{input_path_base}/v10/extrap/datasetList.txt",         "modelType":"extrap",   "epochs":20, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"big_noDrop", "retrain": True, "preTrainModelName":"Ath_Extrap_v47_long" },
# {"name":"Ath_ExtrapDetector_v46",       "input":f"{input_path_base}/v9/extrap/datasetList.txt",         "modelType":"detector", "epochs":250,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.02 },
# {"name":"Ath_ParamEstimation_v46",      "input":f"{input_path_base}/v9/param/datasetList.txt",          "modelType":"param",    "epochs":250,  'forceAllEpoch':True, "batch":2048, 'learningRate':0.02 },
# {"name":"Ath_Extrap_v47_short",               "input":f"{input_path_base}/v10/extrap/datasetList.txt",         "modelType":"extrap",   "epochs":20, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.02, 'NNType':"big_noDrop" },
# {"name":"Ath_Extrap_v47_long",                "input":f"{input_path_base}/v10/extrap/datasetList.txt",         "modelType":"extrap",   "epochs":250, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.02, 'NNType':"big_noDrop" },
# {"name":"Ath_Extrap_v48_singleMu",                "input":f"{input_path_base}/v10/extrap/datasetList.txt",         "modelType":"extrap",   "epochs":300, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.01, 'NNType':"big_noDrop", "retrain": False},
# {"name":"Ath_Extrap_v48_singleMu",                "input":f"{input_path_base}/v10/extrap/datasetList.txt",         "modelType":"extrap",   "epochs":300, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.01, 'NNType':"big_noDrop", "retrain": False},
# {"name":"Ath_Extrap_v48_singleMu_Q1",                "input":f"/home/pusharma/cleanSetup/datasetList_small_for_QPcheck.txt",         "modelType":"extrap",   "epochs":200, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.01, 'NNType':"big_noDrop", "retrain": False, 'doQuantization':True, 'QuantizationBits':16},
# {"name":"Ath_Extrap_v48_ttbar",                "input":f"{input_path_base}/v10/extrap_ttbar/datasetList.txt",         "modelType":"extrap",   "epochs":300, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.01, 'NNType':"big_noDrop", "retrain": False, "preTrainModelName":"Ath_Extrap_v47_long" },
# {"name":"Ath_ExtrapDetector_v48_singleMu",       "input":f"{input_path_base}/v10/extrap/datasetList.txt",         "modelType":"detector", "epochs":250,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.02 },
# {"name":"Ath_ExtrapDetector_v48_singleMu_Q1",       "input":f"/home/pusharma/cleanSetup/datasetList_small_for_QPcheck.txt",         "modelType":"detector", "epochs":200,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.02, 'doQuantization':True,"retrain": False, 'QuantizationBits':16},
# {"name":"Ath_ParamEstimation_v46_Q1",      "input":f"/home/pusharma/cleanSetup/data_athena_param_check/param/datasetList.txt",          "modelType":"param",    "epochs":250,  'forceAllEpoch':True, "batch":4096, 'learningRate':0.01, 'doQuantization':True,"retrain": False, 'QuantizationBits':16 },

# {"name":"ExtrapDirect_v47_small", "input":f"{input_path_base}/v8/extrap/datasetList_small.txt",   "modelType":"extrapdirect", "epochs":100, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.02 },
# {"name":"ExtrapDirect_v46", "input":"/usatlas/u/sabidi/atlasDisk/tfData/v8/extrap/datasetList.txt",   "modelType":"extrapdirect", "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.02 },


# {"name":"ExtrapHT_v5",               "input":"/usatlas/u/sabidi/atlasDisk/tfData/HT_v3/extrap/datasetList.txt",         "modelType":"extrap",   "epochs":50, ' forceAllEpoch':True, "batch":8192, 'learningRate':0.02, 'NNType':"big_noDrop" },
# {"name":"ExtrapDetectorHT_v5",       "input":"/usatlas/u/sabidi/atlasDisk/tfData/HT_v3/extrap/datasetList.txt",         "modelType":"detector", "epochs":25, ' forceAllEpoch':True, "batch":8192, 'learningRate':0.02 },
# {"name":"HT_param_v6",      "input":"/usatlas/u/sabidi/atlasDisk/tfData/HT_v5/combined_param/datasetList.txt",       "modelType":"param",     "epochs":1000,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005 },
# {"name":"HT_class_v6",      "input":"/usatlas/u/sabidi/atlasDisk/tfData/HT_v5/combined_class/datasetList.txt",      "modelType":"classify",  "epochs":20,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.01 },
# {"name":"HT_extrap_v6",      "input":"usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_oustideIn//datasetList.txt",         "modelType":"extrap",   "epochs":50, ' forceAllEpoch':True, "batch":8192, 'learningRate':0.02, 'NNType':"big_noDrop" },
# {"name":"HT_detector_v6",    "input":"usatlas/u/sabidi/atlasDisk/tfData/v10/extrap_oustideIn//datasetList.txt",         "modelType":"detector", "epochs":25, ' forceAllEpoch':True, "batch":8192, 'learningRate':0.02, 'NNType':"big_noDrop" },

# {"name":"Ath_Extrap_v48_singleMu_Q1_P5",                "input":f"/home/pusharma/cleanSetup/datasetList_small_for_QPcheck.txt",         "modelType":"extrap",   "epochs":200, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.01, 'NNType':"big_noDrop", "retrain": False, 'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.5},

# {"name":"HT_detector_v6",  "input":f"{input_path_base}/v10/combined_extrap_oustideIn/datasetList.txt",              "modelType":"detector",  "epochs":500, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"big_noDrop", 'nTrainingSplit':5},

# {"name":"HT_class_v7_16_0p5",  "input":f"/data/pusharma/tfData/HT_v7/class/datasetList_small.txt",              "modelType":"classify",  "epochs":50, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005,'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.5},
# {"name":"HT_class_v7_16_0p6",  "input":f"/data/pusharma/tfData/HT_v7/class/datasetList_small.txt",              "modelType":"classify",  "epochs":50, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005,'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.5},
# {"name":"HT_class_v7_16_0p7",  "input":f"/data/pusharma/tfData/HT_v7/class/datasetList_small.txt",              "modelType":"classify",  "epochs":50, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005,'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.5},
# {"name":"HT_class_v7_16_0p8",  "input":f"/data/pusharma/tfData/HT_v7/class/datasetList_small.txt",              "modelType":"classify",  "epochs":50, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005,'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.5},
# {"name":"HT_class_v7_16_0p9",  "input":f"/data/pusharma/tfData/HT_v7/class/datasetList_small.txt",              "modelType":"classify",  "epochs":50, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005,'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.5},

# {"name":"HT_class_v7_8_0p5",  "input":f"/data/pusharma/tfData/HT_v7/class/datasetList_small.txt",              "modelType":"classify",  "epochs":50, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005,'doQuantization':True, 'QuantizationBits':8, 'doPruning': True,'PruningThreshold':0.5},
# {"name":"HT_class_v7_8_0p6",  "input":f"/data/pusharma/tfData/HT_v7/class/datasetList_small.txt",              "modelType":"classify",  "epochs":50, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005,'doQuantization':True, 'QuantizationBits':8, 'doPruning': True,'PruningThreshold':0.6},
# {"name":"HT_class_v7_8_0p7",  "input":f"/data/pusharma/tfData/HT_v7/class/datasetList_small.txt",              "modelType":"classify",  "epochs":50, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005,'doQuantization':True, 'QuantizationBits':8, 'doPruning': True,'PruningThreshold':0.7},
# {"name":"HT_class_v7_8_0p8",  "input":f"/data/pusharma/tfData/HT_v7/class/datasetList_small.txt",              "modelType":"classify",  "epochs":50, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005,'doQuantization':True, 'QuantizationBits':8, 'doPruning': True,'PruningThreshold':0.8},
# {"name":"HT_class_v7_8_0p9",  "input":f"/data/pusharma/tfData/HT_v7/class/datasetList_small.txt",              "modelType":"classify",  "epochs":50, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005,'doQuantization':True, 'QuantizationBits':8, 'doPruning': True,'PruningThreshold':0.9},

# {"name":"HT_param_v7_16_0p5",  "input":"/data/pusharma/tfData/HT_v7/param/datasetList.txt",       "modelType":"param",     "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.5},
# {"name":"HT_param_v7_16_0p6",  "input":"/data/pusharma/tfData/HT_v7/param/datasetList.txt",       "modelType":"param",     "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.6},
# {"name":"HT_param_v7_16_0p7",  "input":"/data/pusharma/tfData/HT_v7/param/datasetList.txt",       "modelType":"param",     "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.7},
# {"name":"HT_param_v7_16_0p8",  "input":"/data/pusharma/tfData/HT_v7/param/datasetList.txt",       "modelType":"param",     "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.8},
# {"name":"HT_param_v7_16_0p9",  "input":"/data/pusharma/tfData/HT_v7/param/datasetList.txt",       "modelType":"param",     "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'doQuantization':True, 'QuantizationBits':16, 'doPruning': True,'PruningThreshold':0.9},

# {"name":"HT_param_v7_8_0p5",  "input":"/data/pusharma/tfData/HT_v7/param/datasetList.txt",       "modelType":"param",     "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'doQuantization':True, 'QuantizationBits':8, 'doPruning': True,'PruningThreshold':0.5},
# {"name":"HT_param_v7_8_0p6",  "input":"/data/pusharma/tfData/HT_v7/param/datasetList.txt",       "modelType":"param",     "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'doQuantization':True, 'QuantizationBits':8, 'doPruning': True,'PruningThreshold':0.6},
# {"name":"HT_param_v7_8_0p7",  "input":"/data/pusharma/tfData/HT_v7/param/datasetList.txt",       "modelType":"param",     "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'doQuantization':True, 'QuantizationBits':8, 'doPruning': True,'PruningThreshold':0.7},
# {"name":"HT_param_v7_8_0p8",  "input":"/data/pusharma/tfData/HT_v7/param/datasetList.txt",       "modelType":"param",     "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'doQuantization':True, 'QuantizationBits':8, 'doPruning': True,'PruningThreshold':0.8},
# {"name":"HT_param_v7_8_0p9",  "input":"/data/pusharma/tfData/HT_v7/param/datasetList.txt",       "modelType":"param",     "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'doQuantization':True, 'QuantizationBits':8, 'doPruning': True,'PruningThreshold':0.9},


# {"name":"Param_Stage1_5Hits_V001",      "input":"/data/pusharma/tfData/F600_region0/stage1/combined_param/datasetList.txt",       "modelType":"param",     "epochs":1000,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'nTrainingSplit':5 },
# {"name":"Class_Stage1_5Hits_V001",      "input":"/data/pusharma/tfData/F600_region0/stage1/combined_class/datasetList.txt",      "modelType":"classify",  "epochs":100,  'forceAllEpoch':True, "batch":8192, 'learningRate':0.001 },

{"name":"NNPathfinderVol_4Hits_V005_200e",                "input":f"/data/pusharma/tfData/F600_region0/combined_extrap_boundaryCondition/datasetList.txt",         "modelType":"detector",   "epochs":200, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"superBig"},
{"name":"NNPathfinderHit_4Hits_V005_200e",                "input":f"/data/pusharma/tfData/F600_region0/combined_extrap_boundaryCondition/datasetList.txt",         "modelType":"extrap",   "epochs":200, 'forceAllEpoch':True, "batch":8192, 'learningRate':0.005, 'NNType':"superBig"},

]
