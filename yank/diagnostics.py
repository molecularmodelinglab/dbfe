import os
import sys
import pickle
from yank.analyze import get_analyzer

store_directory = sys.argv[1]
out_filename = sys.argv[2]

diagnostics = {}
for phase in ["complex", "solvent"]:
    storage_path = os.path.join(store_directory, phase + '.nc')
    analyzer = get_analyzer(storage_path)
    mixing_stats = analyzer.generate_mixing_statistics()

    phase_diagnostics = {
        f"{phase}_max_transition_mat": mixing_stats.transition_matrix.max(),
        f"{phase}_perron_eigenvalue": mixing_stats.eigenvalues[1],
    }
    diagnostics.update(phase_diagnostics)

with open(out_filename, "wb") as f:
    pickle.dump(diagnostics, f)