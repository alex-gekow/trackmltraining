import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import matplotlib.gridspec as gridspec
#from IPython import embed

def plotParameterResiduals(predictions, targets, save = False, figure_name="figure.png"):
    plt.rcParams["text.usetex"] = False
    fig, ax = plt.subplots(2,3,figsize=(16,12))

    numVars = len(targets[0])
    varName = ["q/pt", "eta", "phi", "d0", "z0"]

    axisZero = [0, 0, 0, 1, 1]
    axisOne  = [0, 1, 2, 0, 1]

    for i in range(numVars):
        aZ = axisZero[i]
        aO = axisOne[i]

        ax[aZ,aO].hist(targets[:,i] - predictions[:,i], bins=50)
        ax[aZ,aO].set_xlabel(varName[i] + " true - pred")
        res = targets[:,i] - predictions[:,i]
        res = res[res > -20]
        resNum = res[res < 20].std()
        meanNum = res[res < 20].mean()
        # 
        ax[aZ,aO].text(0.7, 0.8, f"mean={meanNum:.4f} \n stddev={resNum:.4f}",
                color="black", fontsize=10,
                horizontalalignment="center", verticalalignment="center",
                bbox=dict(boxstyle="round", fc="white", ec="black", pad=0.2),  transform=ax[aZ,aO].transAxes )
    if save:
        fig.savefig(figure_name)
    return

def plotParameterScatter(predictions, targets, save = False, figure_name="figure.png"):
    plt.rcParams["text.usetex"] = False
    fig, ax = plt.subplots(2,3,figsize=(16,12))

    numVars = len(targets[0])
    varName = ["q/pt", "eta", "phi", "d0", "z0"]

    axisZero = [0, 0, 0, 1, 1]
    axisOne  = [0, 1, 2, 0, 1]

    for i in range(numVars):
        aZ = axisZero[i]
        aO = axisOne[i]

        ax[aZ,aO].scatter(targets[:,i], predictions[:,i], s=0.5,label="true")
        ax[aZ,aO].set_xlabel(varName[i] + " true")
        ax[aZ,aO].set_ylabel(varName[i] + " pred")

    if save:
        fig.savefig(figure_name)
    return

def plotParameterResidualsPercentage(predictions, targets, save = False, figure_name="figure.png"):
    plt.rcParams["text.usetex"] = False
    fig, ax = plt.subplots(2,3,figsize=(16,12))

    numVars = len(targets[0])
    varName = ["q/pt", "eta", "phi", "d0", "z0"]

    axisZero = [0, 0, 0, 1, 1]
    axisOne  = [0, 1, 2, 0, 1]

    for i in range(numVars):
        aZ = axisZero[i]
        aO = axisOne[i]

        ax[aZ,aO].hist((targets[:,i] - predictions[:,i])/targets[:,i], bins=50)
        ax[aZ,aO].set_xlabel(varName[i] + " percentage true - pred")
        res = (targets[:,i] - predictions[:,i])/targets[:,i]
        res = res[res > -20]
        res = res[res < 20].std()
        # 
        ax[aZ,aO].text(0.7, 0.8, f"stddev={res:.4f}",
                color="black", fontsize=10,
                horizontalalignment="center", verticalalignment="center",
                bbox=dict(boxstyle="round", fc="white", ec="black", pad=0.2),  transform=ax[aZ,aO].transAxes )
    if save:
        fig.savefig(figure_name)
    return




def plotParameter(predictions, save = False, figure_name="figure.png"):
    plt.rcParams["text.usetex"] = False
    fig, ax = plt.subplots(2,3,figsize=(16,12))
    numVars = len(predictions[0])
    varName = ["q/pt", "eta", "phi", "d0", "z0"]

    axisZero = [0, 0, 0, 1, 1]
    axisOne  = [0, 1, 2, 0, 1]

    for i in range(numVars):
        aZ = axisZero[i]
        aO = axisOne[i]

        ax[aZ,aO].hist(predictions[:,i], bins=50)
        ax[aZ,aO].set_xlabel(varName[i])

    if save:
        fig.savefig(figure_name)
    return

def plotHitsCartesian(predictions, targets, save = False, figure_name="figure.png", trackList = None):
    # X/Y and Z/Rho plots
    fig, ax = plt.subplots(1,2,figsize=(12,6))
    ax[0].scatter(targets[:,0], targets[:,1], s=0.5,label="true")
    ax[0].scatter(predictions[:,0], predictions[:,1], s=0.5, label="predicted")
    if(trackList is not None):
        for trackInfo in trackList:
            ax[0].scatter(trackInfo[:,0], trackInfo[:,1], s=15, label="track")

    ax[0].set_xlabel("X [mm]")
    ax[0].set_ylabel("Y [mm]")
    ax[0].legend()

    ax[1].scatter(targets[:,2], np.sqrt(targets[:,0]**2 + targets[:,1]**2), s=0.5, label="true")
    ax[1].scatter(predictions[:,2], np.sqrt(predictions[:,0]**2 + predictions[:,1]**2), s=0.5, label="predicted")
    if(trackList is not None):
        for trackInfo in trackList:
            ax[1].scatter(trackInfo[:,2], np.sqrt(trackInfo[:,0]**2 + trackInfo[:,1]**2), s=15, label="track")
    ax[1].set_xlabel("Z [mm]")
    ax[1].set_ylabel("r [mm]")
    ax[1].legend()
    if save:
        fig.savefig(figure_name)

def plotHitsCylindrical(predictions, targets, save = False, figure_name="figure.png"):
    # X/Y and Z/Rho plots
    x_target = targets[:,1]*np.cos(targets[:,0])
    y_target = targets[:,1]*np.sin(targets[:,0])

    x_predicted = predictions[:,1]*np.cos(predictions[:,0])
    y_predicted = predictions[:,1]*np.sin(predictions[:,0])

    fig, ax = plt.subplots(1,2,figsize=(12,6))
    ax[0].scatter(x_target, y_target, label="true")
    ax[0].scatter(x_predicted, y_predicted, label="predicted")
    ax[0].set_xlabel("X [mm]")
    ax[0].set_ylabel("Y [mm]")
    ax[0].legend()

    ax[1].scatter(targets[:,2], targets[:,0], label="true")
    ax[1].scatter(predictions[:,2],targets[:,0], label="predicted")
    ax[1].set_xlabel("Z [mm]")
    ax[1].set_ylabel("r [mm]")
    ax[1].legend()
    if save:
        fig.savefig(figure_name)
    else:
        fig.show()

def plotCoordinateResiduals_splitDetector(predictions, targets, targets_detector, save = False, figure_name="figure.png"):
    # plot the inclusive
    name = figure_name.split(".")
    name[-2] += "_incl"
    plotCoordinateResiduals(predictions, targets, save, '.'.join(name), "inclusive")

    detectMap = {}
    detectMap["strip_barrel"] = [0, 4]       
    detectMap["strip_nveEC"]  = [4, 10]       
    detectMap["strip_pveEC"]  = [10, 16]       
    detectMap["pixel_barrel"] = [16, 21]       
    detectMap["pixel_nveEC"]  = [21, 116]       
    detectMap["pixel_pveEC"]  = [116, 300]       

    for key in detectMap:
        lwrLim = detectMap[key][0]
        uprLim = detectMap[key][1]
        subList = np.where((targets_detector >= lwrLim) & (targets_detector < uprLim))[0]
        name = figure_name.split(".")
        name[-2] += "_" + key
        plotCoordinateResiduals(predictions[subList], targets[subList], save, '.'.join(name), key)


def plotCoordinateResiduals(predictions, targets, save = False, figure_name="figure.png", title = ""):
    # Plot Residuals
    plt.rcParams["text.usetex"] = False
    fig, axs = plt.subplots(1,3,figsize=(12,6))
    plt.title(title)
    axs[0].hist(targets[:,0] - predictions[:,0], bins=100)
    axs[0].set_xlabel("c1 true - pred")
    axs[0].text(0.7, 0.8, f"mean={round(np.mean((targets[:,0] - predictions[:,0])),2)} \n stddev={round(np.std((targets[:,0] - predictions[:,0])),2)}",
            color="black", fontsize=10,
            horizontalalignment="center", verticalalignment="center",
            bbox=dict(boxstyle="round", fc="white", ec="black", pad=0.2),  transform=axs[0].transAxes )
    axs[1].hist(targets[:,1] - predictions[:,1], bins=100)
    axs[1].set_xlabel("c2 true - pred")
    axs[1].text(0.7, 0.8, f"mean={round(np.mean((targets[:,1] - predictions[:,1])),2)} \n stddev={round(np.std((targets[:,1] - predictions[:,1])),2)}",
            color="black", fontsize=10,
            horizontalalignment="center", verticalalignment="center",
            bbox=dict(boxstyle="round", fc="white", ec="black", pad=0.2),  transform=axs[1].transAxes )
    axs[2].hist(targets[:,2] - predictions[:,2], bins=100)
    axs[2].set_xlabel("c3 true - pred")
    axs[2].text(0.7, 0.8, f"mean={round(np.mean((targets[:,2] - predictions[:,2])),2)} \n stddev={round(np.std((targets[:,2] - predictions[:,2])),2)}",
            color="black", fontsize=10,
            horizontalalignment="center", verticalalignment="center",
            bbox=dict(boxstyle="round", fc="white", ec="black", pad=0.2),  transform=axs[2].transAxes )
    if save:
        fig.savefig(figure_name)
    else:
        fig.show()

def plotClassifierOutput(predictions, targets, predictions_train, targets_train, save=False, figure_name="figure.png"):
    maxRange = np.max(predictions_train)
    minRange = np.min(predictions_train)

    targets_true = np.where(targets > 0.95)[0]
    targets_fake = np.where(targets < 0.8)[0]

    targets_traint_true = np.where(targets_train > 0.95)[0]
    targets_traint_fake = np.where(targets_train < 0.8)[0]

    fig = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1])

    ax_main = plt.subplot(gs[0])
    ax_ratio = plt.subplot(gs[1], sharex=ax_main)

    ax_main.hist(predictions_train[targets_traint_fake].flatten(), range=[minRange, maxRange], color='red', label='train fake', bins=100, alpha=0.5, density=True)
    ax_main.hist(predictions_train[targets_traint_true].flatten(), range=[minRange, maxRange], color='green', label='train true', bins=100, alpha=0.5, density=True)

    counts_fake, bin_edges = np.histogram(predictions[targets_fake].flatten(), range=[minRange, maxRange], bins=100, density=True)
    counts_true, _ = np.histogram(predictions[targets_true].flatten(), range=[minRange, maxRange], bins=100, density=True)

    bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]

    ax_main.plot(bin_centers, counts_fake, marker='o', color='red', label='test fake', markersize=2, linewidth=0)
    ax_main.plot(bin_centers, counts_true, marker='o', color='green', label='test true', markersize=2, linewidth=0)
    ax_main.set_yscale('log')
    ax_main.set_ylabel("Density")
    ax_main.legend()

    # Ratio plot
    ratio = np.divide(counts_true, counts_fake, out=np.zeros_like(counts_true), where=counts_fake != 0)
    ax_ratio.plot(bin_centers, ratio, color='blue', marker='o', markersize=2)
    ax_ratio.axhline(1.0, linestyle='--', color='gray', linewidth=1)
    ax_ratio.set_ylabel("True/Fake")
    ax_ratio.set_xlabel("NN Score")
    ax_ratio.grid(True)

    plt.tight_layout()
    if save:
        fig.savefig(figure_name)
    else:
        plt.show()

def plotConfusionMatrix(true, predictions, save=False, figure_name="confusion_matrix.png"):
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    # conf_matrix = confusion_matrix(true, predictions)
    # disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix)
    disp = ConfusionMatrixDisplay.from_predictions(true, predictions, normalize='all', cmap="Purples")
    if save:
        # disp = disp.plot(include_values=False, cmap='Blues', ax=None, xticks_rotation='horizontal')
        fig, ax = plt.subplots()
        disp = disp.plot(ax=ax, include_values=None, cmap="Purples", im_kw={"norm":LogNorm()})

        ax.xaxis.set_tick_params(size=2, labelsize=2)
        ax.yaxis.set_tick_params(size=2, labelsize=2)

        # disp.figure_.zscale('log')

        # Show the plot
        fig.savefig(figure_name)
    else:
        disp.plot()


def plotLoss(history, save = False, figure_name="figure.png"):
    plt.figure()
    # plt.plot(history.history['loss'])
    # plt.plot(history.history['val_loss'])

    legend = []
    for key in history.history:
        plt.plot(history.history[key])
        legend.append(key)

    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.yscale('log')
    plt.legend(legend, loc='upper left')
    if save:
        plt.savefig(figure_name)

"""
Functions to plot predicted coordinates & uncertainties 
"""

def plot_correlation_with_error(targets, predictions, error, save=False, figure_name="figure.png"):
    """
    targets: Full array of x,y,z targets            shape=(batch, features)
    predictions: Full array of x,y,z predictions    shape=(batch ,features)
    error: Full array of x,y,z error preidctions    shape=(batch, features)
    """
    fig, axs = plt.subplots(1,3,figsize=(12,6))
    labels = ["x","y","z"]
    for idx in range(3):
        axs[idx].errorbar(targets[:,idx], predictions[:,idx], yerr=error[:,idx], color='blue', fmt='.', ecolor='red', ms=0.5)
        axs[idx].scatter(targets[:,idx], predictions[:,idx], s=1, color='blue')
        axs[idx].set_xlabel(labels[idx]+" true")
        axs[idx].set_ylabel(labels[idx]+" predicted")

    if save==True:
        plt.savefig(figure_name)

def plot_correlation_with_error_cylindrical(targets, predictions, errors, save=False, figure_name="figure.png"):

    fig, axs = plt.subplots(1,3,figsize=(12,6))
    
    targets_rho = np.sqrt(targets[:,0]**2 + targets[:,1]**2)
    pred_rho = np.sqrt(predictions[:,0]**2 + pred[:,1]**2)
    error = np.sqrt(errors[:,0]**2 + errors[:,1]**2)
    axs[0].errorbar(targets_rho, pred_rho, yerr=error, color='red', fmt='none',zorder=0, label='estimated error')
    axs[0].scatter(targets_rho, pred_rho, s=0.5);
    axs[0].set_xlabel("true rho")
    axs[0].set_ylabel("predicted rho")
    
    targets_phi = np.arctan2(targets[:,1], targets[:,0])
    pred_phi = np.arctan2(predictions[:,1], predictions[:,0])
    error_phi = np.sqrt((predictions[:,0]*errors[:,1])**2 + (predictions[:,1]*errors[:,0])**2) / (predictions[:,0]**2+predictions[:,1]**2)
    
    axs[1].errorbar(targets_phi, pred_phi, yerr=error_phi, color='red', fmt='none',zorder=0, label='estimated error')
    axs[1].scatter(targets_phi, pred_phi, s=0.5);
    axs[1].set_xlabel("true phi")
    axs[1].set_ylabel("predicted phi")
    axs[1].legend()
    
    res = targets[:,2]-predictions[:,2]
    axs[2].errorbar(targets[:,2], predictions[:,2], yerr=errors[:,2], color='red', fmt='none',zorder=0, label='estimated error')
    axs[2].scatter(targets[:,2], predictions[:,2], s=0.5);
    axs[2].set_xlabel("true z")
    axs[2].set_ylabel("predicted z")
    axs[2].legend()

    if save==True:
        plt.savefig(figure_name)


def plot_residuals_with_error(targets, predictions, errors, save=False, figure_name="figure.png"):
    fig, axs = plt.subplots(1,3,figsize=(12,6))
    labels = ["x","y","z"]
    for idx in range(3):
        res = targets[:,idx]-predictions[:,idx]
        axs[idx].errorbar(predictions[:,idx], np.zeros(len(targets)), yerr=errors[:,idx], color='red', fmt='none',zorder=0, label='estimated error')
        axs[idx].scatter(predictions[:,idx], res, s=0.5, label='residuals');
        axs[idx].set_xlabel(labels[idx])
        axs[idx].set_ylabel("residual")
        axs[idx].legend()

    if save==True:
        plt.savefig(figure_name)

# Plot errors in cylindrical
def plot_residuals_with_error_cylindrical(targets, predictions, errors, save=False, figure_name="figure.png"):

    fig, axs = plt.subplots(1,3,figsize=(12,6))
    
    targets_rho = np.sqrt(targets[:,0]**2 + targets[:,1]**2)
    pred_rho = np.sqrt(predictions[:,0]**2 + predictions[:,1]**2)
    res_rho = targets_rho-pred_rho
    error = np.sqrt(errors[:,0]**2 + errors[:,1]**2)
    axs[0].errorbar(pred_rho, np.zeros(len(targets_rho)), yerr=error, color='red', fmt='none',zorder=0, label='estimated error')
    axs[0].scatter(pred_rho, res_rho, s=0.5, label='residuals');
    axs[0].set_xlabel("rho")
    axs[0].set_ylabel("residuals")
    axs[0].legend()
    
    targets_phi = np.arctan2(targets[:,1], targets[:,0])
    pred_phi = np.arctan2(predictions[:,1], predictions[:,0])
    error_phi = np.sqrt((predictions[:,0]*errors[:,1])**2 + (predictions[:,1]*errors[:,0])**2) / (predictions[:,0]**2+predictions[:,1]**2)
    res_phi = targets_phi - pred_phi
    res_phi_corr = []
    for phi in res_phi:
        if phi > np.pi:
            phi = 2*np.pi - phi
        elif phi < -np.pi:
            phi = 2*np.pi + phi
        res_phi_corr.append(phi)
    res_phi = np.array(res_phi_corr)
    axs[1].errorbar(res_phi, np.zeros(len(targets_phi)), yerr=error_phi, color='red', fmt='none',zorder=0, label='estimated error')
    axs[1].scatter(res_phi, res_phi, s=0.5, label='residuals');
    axs[1].set_xlabel("phi")
    axs[1].set_ylabel("residuals")
    axs[1].legend()
    
    res = targets[:,2]-predictions[:,2]
    axs[2].errorbar(predictions[:,2], np.zeros(len(targets)), yerr=errors[:,2], color='red', fmt='none',zorder=0, label='estimated error')
    axs[2].scatter(predictions[:,2], res, s=0.5, label='residuals');
    axs[2].set_xlabel("z")
    axs[2].set_ylabel("residuals")
    axs[2].legend()

    if save==True:
        plt.savefig(figure_name)


def plot_stddevs(targets, predictions, error, bin_edges:list, xlabel="", save=False, figure_name="figure.png"):
    """
    Plot the predicted error vs. the true error distribution in bins of the input variables.
    Takes in a list/array for a single variable rather than the whole prediction array.
    This is so it is easy to configure bin_edges per variable.
    """

    # Create binned dataset dicionaries
    binned_data  = {}
    binned_error = {}
    for b in range(len(bin_edges)-1):
        binned_data[b] = []
        binned_error[b] = []

    # accumulate data & error into bins
    for d in range(len(targets)):
        data_point = targets[d]
        for b in range(len(bin_edges)-1):
            if data_point >= bin_edges[b] and data_point < bin_edges[b+1]:
                res = data_point - predictions[d]
                err = error[d]
                binned_data[b].append(res)
                binned_error[b].append(err)
                break

    true_err = []
    pred_err = []
    bin_means = [(bin_edges[b] + bin_edges[b+1])/2 for b in range(len(bin_edges)-1)]
    for key in binned_data:
        true_err.append(np.std(binned_data[key])) # Take true uncertainty as the standard deviation of residuals
        pred_err.append(np.mean(binned_error[key])) # Estimated uncertainty as the average predicted uncertainty in the bin
    
    plt.plot(bin_means, true_err, label="stddev of residuals")
    plt.plot(bin_means, pred_err, label="predicted stddev")
    plt.xlabel(xlabel)
    plt.ylabel("uncertainty")
    plt.legend()

    if save==True:
        plt.savefig(figure_name)