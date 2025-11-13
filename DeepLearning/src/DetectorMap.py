# Mapping of volume and layers
from enum import Enum
import numpy as np

class ExtrapRegion(Enum):
    FULL        = 1
    PIXELREG    = 2
    STRIPREG    = 3
    BARRELONLY  = 4
    ENDCAPONLY  = 5

class DetectorRegion(Enum):
    BARREL = 1
    ENDCAP = 2
    FULL   = 3

class DetectorType(Enum):
    PIXEL = 1
    STRIP = 2

BarrelVolumes = {DetectorType.PIXEL:[0],    DetectorType.STRIP:[10]}
EndcapVolumes = {DetectorType.PIXEL:[-2,2], DetectorType.STRIP:[8,12]}

BarrelLayers = {DetectorType.PIXEL:[0,1,2,3,4],         DetectorType.STRIP:[0,1,2,3]}
EndcapLayers = {DetectorType.PIXEL:[0,1,2,3,4,5,6,7,8], DetectorType.STRIP:[0,1,2,3,4,5]}

DetectorRegionDict = {"Volumes":{DetectorRegion.BARREL: BarrelVolumes, DetectorRegion.ENDCAP: EndcapVolumes},
                    "Layers":{DetectorRegion.BARREL: BarrelLayers, DetectorRegion.ENDCAP: EndcapLayers}
            
    }

def IsInDetector(hitVolumeID, detectorRegion:DetectorRegion):
    if detectorRegion == DetectorRegion.FULL:
        return True

    # vols = DetectorRegionDict["Volumes"][detectorRegion][DetectorType.PIXEL] + DetectorRegionDict["Volumes"][detectorRegion][DetectorType.STRIP]
    barrel_vols = DetectorRegionDict["Volumes"][DetectorRegion.BARREL][DetectorType.PIXEL] + DetectorRegionDict["Volumes"][DetectorRegion.BARREL][DetectorType.STRIP]
    # if np.all(hitVolumeID) in vols:
    #     return True
   
    if detectorRegion == DetectorRegion.ENDCAP:
        if not set(hitVolumeID).issubset(set(barrel_vols)):
            return True       
    elif detectorRegion == DetectorRegion.BARREL:
        if set(hitVolumeID).issubset(set(barrel_vols)):
            return True
    
    return False

from IPython import embed

def GetIndexList(indices, volumeID, windowSize, extrapRegion:ExtrapRegion):
    if extrapRegion == ExtrapRegion.FULL:
        return indices

    volumeAllowed = []
    if(extrapRegion == ExtrapRegion.PIXELREG):
        volumeAllowed += DetectorRegionDict["Volumes"][DetectorRegion.BARREL][DetectorType.PIXEL]
        volumeAllowed += DetectorRegionDict["Volumes"][DetectorRegion.ENDCAP][DetectorType.PIXEL]
    elif(extrapRegion == ExtrapRegion.STRIPREG):
        volumeAllowed += DetectorRegionDict["Volumes"][DetectorRegion.BARREL][DetectorType.STRIP]
        volumeAllowed += DetectorRegionDict["Volumes"][DetectorRegion.ENDCAP][DetectorType.STRIP]
    elif(extrapRegion == ExtrapRegion.BARRELONLY):
        volumeAllowed += DetectorRegionDict["Volumes"][DetectorRegion.BARREL][DetectorType.PIXEL]
        volumeAllowed += DetectorRegionDict["Volumes"][DetectorRegion.BARREL][DetectorType.STRIP]
    elif(extrapRegion == ExtrapRegion.ENDCAPONLY):
        volumeAllowed += DetectorRegionDict["Volumes"][DetectorRegion.ENDCAP][DetectorType.PIXEL]
        volumeAllowed += DetectorRegionDict["Volumes"][DetectorRegion.ENDCAP][DetectorType.STRIP]
    # find the first index of the volume that is in the region
    # print(extrapRegion, "volumeAllowed", volumeAllowed)

    firstIndexinRegion = None
    lastIndexinRegion = None
    for index in range(len(indices)):
        # print(volumeID[index], (volumeID[index] in volumeAllowed))
        if(volumeID[index] in volumeAllowed):
            if(firstIndexinRegion  == None):
                firstIndexinRegion = index
            else:
                lastIndexinRegion = index + 1
        elif(firstIndexinRegion is not None): # if first index has been assigned, we find a hit that is not in the region, we break
            break 

    if((firstIndexinRegion is None) or (lastIndexinRegion is None)):
        return []
    
    ## add the seed index
    firstIndexinRegion = max(0, firstIndexinRegion - windowSize)
    
    # print("first", firstIndexinRegion, "last", lastIndexinRegion)
    toReturn = indices[firstIndexinRegion: lastIndexinRegion]

    if(len(toReturn) <= windowSize):
        return []
    
    return toReturn
