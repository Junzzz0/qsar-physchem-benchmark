"""The 11 physicochemical descriptors used in the original QSAR baseline."""

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors


def physicochemical_descriptors(smiles: str) -> np.ndarray:
    """Return a descriptor vector for one SMILES string."""
    if not smiles or not smiles.strip():
        raise ValueError("SMILES is empty")
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles.strip())
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError("SMILES could not be parsed")

    return np.array([
        Descriptors.ExactMolWt(molecule),
        Descriptors.MolLogP(molecule),
        Descriptors.NumHDonors(molecule),
        Descriptors.NumHAcceptors(molecule),
        Descriptors.NumRotatableBonds(molecule),
        molecule.GetNumAtoms(),
        molecule.GetNumHeavyAtoms(),
        Crippen.MolMR(molecule),
        QED.properties(molecule).PSA,
        Chem.rdmolops.GetFormalCharge(molecule),
        rdMolDescriptors.CalcNumRings(molecule),
    ], dtype=np.float32)
