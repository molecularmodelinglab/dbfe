eval "$(conda shell.bash hook)"

# check if mamba exists and if not, just use conda
if ! command -v mamba &> /dev/null
then
    alias mamba='conda'
fi

mamba create -n dbfe python=3.10 -y && 
conda activate dbfe &&
mamba install -c conda-forge cudatoolkit=11.8 openmm openff-toolkit openff-forcefields openmmtools pdbfixer openbabel gsl=2.7.0 cupy openmmforcefields=0.12.0 -y &&
pip install -r requirements.txt
