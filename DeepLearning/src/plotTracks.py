import numpy as np
import argparse
import uproot
import matplotlib.pyplot as plt


class PlotTrack:
    """
    A class with helper methods to plot tracks
    """
    def __init__(self, doRZ=False, doXY=True, ntracks=1):
        self.doRZ = doRZ
        self.doXY = doXY
        self.ax=None
        self.inputfile = None
        self.track_arr_Hits = []
        self.ntracks = ntracks
    
    
    # Set labels for the plot
    def setLabels(self, ax):
        if self.doRZ:
            ax.set_xlabel('Z [mm]')
            ax.set_ylabel('R [mm]')
        if self.doXY:
            ax.set_xlabel('X [mm]')
            ax.set_ylabel('Y [mm]')
        ax.set_title('Tracks')
    
    #  Load data from the input file
    def load_data(self, file_path):
        self.inputfile = uproot.open(file_path)
        truthTreeName = "RecoTracks"
        hitTreeName = "HitInfo"
        hitTree = self.inputfile[hitTreeName]
        truthTree = self.inputfile[truthTreeName]
        track_indices = truthTree.arrays("track_clusterIndex", library='np')
        track_pt_T = truthTree.arrays("track_Pt", library='np')
        track_pt = track_pt_T["track_Pt"]
        cluster_idx = track_indices["track_clusterIndex"]
        coordinate_branches = ["hit_x", "hit_y", "hit_z"]
        coordinate_dict = hitTree.arrays(coordinate_branches, library='np')
        detector_branches = ["hit_fineID", "hit_volumeID", "hit_layerID"]
        detectorID = hitTree.arrays(detector_branches, library='np')
        c1 = np.array(coordinate_dict[coordinate_branches[0]])
        c2 = np.array(coordinate_dict[coordinate_branches[1]])
        c3 = np.array(coordinate_dict[coordinate_branches[2]])
        totalTracks=0
        for event in range(len(cluster_idx)):
            trk_idx = []
            for i,j in enumerate(cluster_idx[event]):
                if len(j) > 0:
                    trk_idx.append(i)
            totalTracks += len(trk_idx)
        
        for i, event in enumerate(range(len(cluster_idx))):
            for trackIdx in range(len(cluster_idx[event])):
                # Cut at 1 GeV
                if track_pt[event][trackIdx] < 1000: #MeV
                    print(f"Track {trackIdx} in event {event} has pt {track_pt[event][trackIdx]} MeV. Skipping")
                    continue                
                indices = np.array(cluster_idx[event][trackIdx], dtype=np.int32) - 1 #indices start at 1
                ID_arr = detectorID["hit_fineID"][event][indices]
                unique_indexes = np.unique(ID_arr, return_index=True)[1]
                indices = [indices[index] for index in sorted(unique_indexes)]
                c1_arr = c1[event][indices]
                c2_arr = c2[event][indices]
                c3_arr = c3[event][indices]
                
                l = len(c1_arr)
                c1_arr = c1_arr.reshape(l,1) 
                c2_arr = c2_arr.reshape(l,1)
                c3_arr = c3_arr.reshape(l,1) 
                track = np.hstack((c1_arr[::-1], c2_arr[::-1], c3_arr[::-1]))
                self.track_arr_Hits.append(track)
        
        
    #  Base Plotting function
    def simpleplot(self, hit_a, hit_b, ax):
        ax.scatter(hit_a, hit_b, c='#F2385A', marker='o', s=5, label='Hits')
        ax.plot(hit_a, hit_b, c='#F2385A')

    # Plot XY
    def plot_xy(self):
        fig = plt.figure()
        self.ax = fig.add_subplot(111)
        for i, track in enumerate(self.track_arr_Hits):
            if i < self.ntracks:
                hit_x = [sub_array[0] for sub_array in self.track_arr_Hits[i]]
                hit_y = [sub_array[1] for sub_array in self.track_arr_Hits[i]]
                self.simpleplot(hit_x,hit_y, self.ax)
        self.setLabels(self.ax)
        plt.savefig("tracks_xy.png")
    
    # Plot RZ
    def plot_rz(self):
        fig = plt.figure()
        self.ax = fig.add_subplot(111)
        for i, track in enumerate(self.track_arr_Hits):
            if i < self.ntracks:
                hit_z = [sub_array[2] for sub_array in self.track_arr_Hits[i]]
                hit_r = [np.sqrt(np.square(sub_array[0])+np.square(sub_array[1])) for sub_array in self.track_arr_Hits[i]]  
                self.simpleplot(hit_z, hit_r, self.ax)
            else:
                break
        self.setLabels(self.ax)
        plt.savefig("tracks_rz.png")
    
    # Plot tracks
    def plot_tracks(self):
        if self.doRZ:
            self.plot_rz()
        if self.doXY:
            self.plot_xy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot tracks')
    parser.add_argument('--input', type=str, help='Input file', required=True)
    parser.add_argument('--rz', action='store_true', help='Plot RZ')
    parser.add_argument('--xy', action='store_true', help='Plot XY')
    parser.add_argument('--ntracks', type=int, help='Number of tracks to plot', default=1)
    args = parser.parse_args()
    plotTrack = PlotTrack(doRZ=args.rz, doXY=args.xy, ntracks=args.ntracks)
    plotTrack.load_data(args.input)
    print(f"Loaded {len(plotTrack.track_arr_Hits)} tracks")
    print(f"Plotting {args.ntracks} tracks")
    plotTrack.plot_tracks()
    