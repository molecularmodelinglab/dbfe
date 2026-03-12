# check if mamba exists and if not, just use conda
if ! command -v mamba &> /dev/null
then
    alias mamba=conda
fi

mamba create -n yank -c conda-forge python=3.9 yank -y
mambda activate yank
pip install pymbar==3.1.0 seaborn matplotlib jupyter