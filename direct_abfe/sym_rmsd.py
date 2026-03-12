from typing import List, Optional, Tuple
import numpy as np
from direct_abfe.alignment import align_subset, rigid_align
from direct_abfe.core import MolData, get_full_nonbonded_params
from spyrmsd import graph, qcp, utils
import openmm as mm
from openmm import app

def my_rmsd_isomorphic_core(
    coords1: np.ndarray,
    coords2: np.ndarray,
    aprops1: np.ndarray,
    aprops2: np.ndarray,
    am1: np.ndarray,
    am2: np.ndarray,
    center: bool = False,
    minimize: bool = False,
    isomorphisms: Optional[List[Tuple[List[int], List[int]]]] = None,
    atol: float = 1e-9,
) -> Tuple[float, List[Tuple[List[int], List[int]]]]:
    """
    Compute RMSD using graph isomorphism.
    This was taken from https://github.com/RMeli/spyrmsd/blob/08764e1c3a9eb4b636c14ddf083e1cbbe50014f9/spyrmsd/rmsd.py#L117,
    and modified to also return the isomorphism the produces the minimum RMSD

    Parameters
    ----------
    coords1: np.ndarray
        Coordinate of molecule 1
    coords2: np.ndarray
        Coordinates of molecule 2
    aprops1: np.ndarray
        Atomic properties for molecule 1
    aprops2: np.ndarray
        Atomic properties for molecule 2
    am1: np.ndarray
        Adjacency matrix for molecule 1
    am2: np.ndarray
        Adjacency matrix for molecule 2
    center: bool
        Centering flag
    minimize: bool
        Compute minized RMSD
    isomorphisms: Optional[List[Dict[int,int]]]
        Previously computed graph isomorphism
    atol: float
        Absolute tolerance parameter for QCP (see :func:`qcp_rmsd`)

    Returns
    -------
    Tuple[float, List[Dict[int, int]], Dict[int, int]]
        RMSD (after graph matching), graph isomorphisms, and min isomorphism
    """

    assert coords1.shape == coords2.shape

    n = coords1.shape[0]

    # Center coordinates if required
    c1 = utils.center(coords1) if center or minimize else coords1
    c2 = utils.center(coords2) if center or minimize else coords2

    # No cached isomorphisms
    if isomorphisms is None:
        # Convert molecules to graphs
        G1 = graph.graph_from_adjacency_matrix(am1, aprops1)
        G2 = graph.graph_from_adjacency_matrix(am2, aprops2)

        # Get all the possible graph isomorphisms
        isomorphisms = graph.match_graphs(G1, G2)

    # Minimum result
    # Squared displacement (not minimize) or RMSD (minimize)
    min_result = np.inf
    min_isomorphism = isomorphisms[0]

    # Loop over all graph isomorphisms to find the lowest RMSD
    for idx1, idx2 in isomorphisms:
        # Use the isomorphism to shuffle coordinates around (from original order)
        c1i = c1[idx1, :]
        c2i = c2[idx2, :]

        if not minimize:
            # Compute square displacement
            # Avoid dividing by n and an expensive sqrt() operation
            result = np.sum((c1i - c2i) ** 2)
        else:
            # Compute minimized RMSD using QCP
            result = qcp.qcp_rmsd(c1i, c2i, atol)

        if result < min_result:
            min_result = result
            min_isomorphism = (idx1, idx2)

    if not minimize:
        # Compute actual RMSD from square displacement
        min_result = np.sqrt(min_result / n)

    # Return the actual RMSD
    return min_result, isomorphisms, min_isomorphism

def get_adjacency_matrix(topology: app.Topology):
    """ Returns the adjacency matrix for the molecule """
    n_atoms = topology.getNumAtoms()
    adj = np.zeros((n_atoms, n_atoms), dtype=bool)
    for bond in topology.bonds():
        i = bond.atom1.index
        j = bond.atom2.index
        adj[i, j] = 1
        adj[j, i] = 1
    return adj

def get_nonbonded_atom_types(system):
    """ Returns an int ndarray of shape (n_atoms,) containing
    atom "types" that correspond to unique eps, sigma, and charge
    values. THis is used later to compute symmetry-corrected RMSDs """
    nb_params = np.stack(get_full_nonbonded_params(system), -1)
    return np.unique(nb_params, axis=0, return_inverse=True)[-1]

def get_full_graph(mol: MolData, system: mm.System):
    """ Returns a (symrmsd) graph object from a mol. All atoms """
    am = get_adjacency_matrix(mol.topology)
    aprops = get_nonbonded_atom_types(system)
    return graph.graph_from_adjacency_matrix(am, aprops)

def get_heavy_graph(mol: MolData, system: mm.System):
    """ Returns a (symrmsd) graph object from a mol. Just the heavy atoms! """
    idx = mol.get_heavy_atom_indices()
    am = get_adjacency_matrix(mol.topology)[idx][:,idx]
    aprops = get_nonbonded_atom_types(system)[idx]
    return graph.graph_from_adjacency_matrix(am, aprops)

def get_isomorphisms(G):
    """ Returns isomorphisms for a graph """
    return graph.match_graphs(G, G)

def get_min_isomorphism(coords1, coords2, isomorphisms, minimize=False, center=False, atol=1e-9):
    """
    Simpler version of the first function above. Returns just
    the min isomorphism.
    """

    assert coords1.shape == coords2.shape

    n = coords1.shape[0]

    # Center coordinates if required
    c1 = utils.center(coords1) if center or minimize else coords1
    c2 = utils.center(coords2) if center or minimize else coords2

    # Minimum result
    # Squared displacement (not minimize) or RMSD (minimize)
    min_result = np.inf
    min_isomorphism = isomorphisms[0]

    # Loop over all graph isomorphisms to find the lowest RMSD
    for idx1, idx2 in isomorphisms:
        # Use the isomorphism to shuffle coordinates around (from original order)
        c1i = c1[idx1, :]
        c2i = c2[idx2, :]

        if not minimize:
            # Compute square displacement
            # Avoid dividing by n and an expensive sqrt() operation
            result = np.sum((c1i - c2i) ** 2)
        else:
            # Compute minimized RMSD using QCP
            result = qcp.qcp_rmsd(c1i, c2i, atol)

        if result < min_result:
            min_result = result
            min_isomorphism = (idx1, idx2)

    if not minimize:
        # Compute actual RMSD from square displacement
        min_result = np.sqrt(min_result / n)

    # make sure to return the identity permutation as as idx1
    if not np.all(min_isomorphism[1] == np.arange(len(min_isomorphism[1]))):
        min_isomorphism = (min_isomorphism[1], min_isomorphism[0])
        assert np.all(min_isomorphism[1] == np.arange(len(min_isomorphism[1])))

    # Return the actual RMSD
    return min_isomorphism

def rigid_align_sym(A, B, mask, isomorphisms):
    """ Aligns A to B using Kabsch algorithm, after choosing the
    isomorphism that minimizes the RMSD. Mask is the indices whose isomorphisms
    we care about (eg heavy atoms). Mask and Isomorphisms may be None
    if we are not using symmetry-corrected RMSD """
    if isomorphisms is None:
        assert mask is None
        return rigid_align(A, B)
    assert mask is not None
    idx0, idx1 = get_min_isomorphism(B[mask], A[mask], isomorphisms, minimize=True)
    # idx1 should be the identity permutation
    assert np.all(idx1 == np.arange(len(idx1)))
    return align_subset(A, B[mask][idx0], mask)

def rigid_align_batched_sym(A, B, mask, isomorphisms):
    """ Batched version of above. Not sure if we could vectorize this
    even if we wanted to """
    ret = []
    for a in A:
        ret.append(rigid_align_sym(a, B, mask, isomorphisms))
    return np.array(ret)