# DBFE

Here is the code for running and benchmarking **Direct Absolute Binding Free Energy (DBFE)**, a new method for estimating binding free energies without alchemical intermediates in implicit solvent. Check out the [paper](https://arxiv.org/abs/2603.12253)!

## Setting up environment
```bash
# Create the conda environment with all dependencies
bash env.sh
conda activate dbfe
```

## Running DBFE

Run DBFE on a single protein-ligand pair:

```bash
python -m direct_abfe.run-r protein.pdb -l ligand.sdf -c config.yaml -o output.json --cache-dir ./cache
```

## Analyzing results

Pre-computed benchmark results are included in the `output/` directory. To regenerate figures and LaTeX tables:

```bash
python figures.py

## Implementation notes

I used [nbdev](https://nbdev.fast.ai/) for this project, which means all the sources code lives in Jupyter notebooks (`nbs/`) and python files are auto-generated. TBH I wouldn't use this again (it's a cool idea, but it's pretty awkward with other tooling). But it was an interesting thing to try for a project.

To generate the python files, run:

```bash
nbdev-export
```

## License

MIT
