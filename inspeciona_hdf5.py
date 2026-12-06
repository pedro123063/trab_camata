from pathlib import Path

import h5py
import numpy as np

CAMINHO_ORIGINAL = Path("2D_DarcyFlow_beta1.0_Train.hdf5")


def mostra(nome, obj):
    # imprime forma, tipo e atributos de cada dataset ou grupo
    if isinstance(obj, h5py.Dataset):
        print(f"{nome:20s} {str(obj.shape):25s} {obj.dtype}  {dict(obj.attrs)}")
    else:
        print(f"{nome:20s} (grupo)  {dict(obj.attrs)}")


with h5py.File(CAMINHO_ORIGINAL, "r") as f:
    print("atributos da raiz:", dict(f.attrs))
    f.visititems(mostra)
    for nome, dset in f.items():
        if isinstance(dset, h5py.Dataset) and dset.ndim <= 1:
            print(f"{nome}: {dset[:5]} ... {dset[-5:]}")
        elif isinstance(dset, h5py.Dataset):
            amostra = dset[0]
            print(f"{nome}[0]: min={amostra.min():.4e} max={amostra.max():.4e} "
                  f"valores únicos={np.unique(amostra).size}")
