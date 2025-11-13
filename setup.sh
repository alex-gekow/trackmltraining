#!/bin/bash

# source /cvmfs/sft.cern.ch/lcg/views/dev4cuda/latest/x86_64-centos7-gcc11-opt/setup.sh 
# source /cvmfs/sft.cern.ch/lcg/views/LCG_105a_cuda/x86_64-centos7-gcc11-opt/setup.sh


# >>> conda initialize >>>
# !! Contents within this block are managed by 'conda init' !!
hostname=$(hostname)
echo "Hostname: $hostname"

# Check if the hostname contains "bnl"
if [[ $hostname == *"bnl"* ]]; then
 __conda_setup="$('/usatlas/u/pusharma/atlasdisk/miniconda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
    if [ $? -eq 0 ]; then
        eval "$__conda_setup"
    else
        if [ -f "/usatlas/u/pusharma/atlasdisk/miniconda/etc/profile.d/conda.sh" ]; then
            . "/usatlas/u/pusharma/atlasdisk/miniconda/etc/profile.d/conda.sh"
        else
            export PATH="/usatlas/u/pusharma/atlasdisk/miniconda/bin:$PATH"
        fi
    fi
else
__conda_setup="$('/data/pusharma/miniconda3/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
    if [ $? -eq 0 ]; then
        eval "$__conda_setup"
    else
        if [ -f "/data/pusharma/miniconda3/etc/profile.d/conda.sh" ]; then
            . "/data/pusharma/miniconda3/etc/profile.d/conda.sh"
        else
            export PATH="/data/pusharma/miniconda3/bin:$PATH"
        fi
    fi    
fi

unset __conda_setup
# <<< conda initialize <<<
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/:$LD_LIBRARY_PATH

# conda activate mltrack_tf2p18
conda activate mltrack
conda info --envs

nvidia-smi

echo "Environment set!"
python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
