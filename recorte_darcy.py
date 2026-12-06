import hashlib
from pathlib import Path

import h5py
import numpy as np

CAMINHO_ORIGINAL = Path("2D_DarcyFlow_beta1.0_Train.hdf5")
CAMINHO_RECORTE = Path("darcy_recorte.h5")
MD5_OFICIAL = "81694ed31306ff2e5f6b76349b0b4389"

N_AMOSTRAS = 1000
PASSO_ESPACIAL = 2
SEMENTE_RECORTE = 2026
BETA = 1.0

CITACAO = ("Takamoto, M.; Praditia, T.; Leiteritz, R.; MacKinlay, D.; Alesiani, F.; "
           "Pflüger, D.; Niepert, M. (2022). PDEBench Datasets. DaRUS, V8. "
           "https://doi.org/10.18419/darus-2986")
ARTIGO = ("Takamoto, M. et al. PDEBench: An extensive benchmark for scientific "
          "machine learning. NeurIPS 2022, Datasets and Benchmarks Track.")


def md5_arquivo(caminho, tamanho_bloco=2**24):
    # MD5 do arquivo, lido em blocos
    hash_md5 = hashlib.md5()
    with open(caminho, "rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(tamanho_bloco), b""):
            hash_md5.update(bloco)
    return hash_md5.hexdigest()


def grava_estatisticas(dset, valores):
    # mínimo, máximo, média e desvio como atributos do dataset
    dset.attrs["minimo"] = float(valores.min())
    dset.attrs["maximo"] = float(valores.max())
    dset.attrs["media"] = float(valores.mean())
    dset.attrs["desvio"] = float(valores.std())


md5 = md5_arquivo(CAMINHO_ORIGINAL)
print(f"MD5 do original: {md5} | confere com o DaRUS: {md5 == MD5_OFICIAL}")

with h5py.File(CAMINHO_ORIGINAL, "r") as f:
    n_original = f["nu"].shape[0]
    resolucao_original = f["nu"].shape[1:]
    gerador = np.random.default_rng(SEMENTE_RECORTE)
    indices = np.sort(gerador.choice(n_original, N_AMOSTRAS, replace=False))

    nu = f["nu"][indices][:, ::PASSO_ESPACIAL, ::PASSO_ESPACIAL]             # (N_AMOSTRAS, 64, 64)
    u = f["tensor"][indices][:, 0, ::PASSO_ESPACIAL, ::PASSO_ESPACIAL]       # (N_AMOSTRAS, 64, 64)
    x1 = f["x-coordinate"][::PASSO_ESPACIAL]                                # (64,)
    x2 = f["y-coordinate"][::PASSO_ESPACIAL]                                # (64,)

print("nu:", nu.shape, nu.dtype, "| u:", u.shape, u.dtype)
print("valores distintos de nu:", np.unique(nu))

with h5py.File(CAMINHO_RECORTE, "w") as f:
    f.attrs["titulo"] = "Recorte do Darcy 2D (beta = 1) do PDEBench"
    f.attrs["citacao_conjunto"] = CITACAO
    f.attrs["citacao_artigo"] = ARTIGO
    f.attrs["doi"] = "10.18419/darus-2986"
    f.attrs["licenca"] = "CC BY 4.0"
    f.attrs["arquivo_original"] = CAMINHO_ORIGINAL.name
    f.attrs["md5_original"] = md5
    f.attrs["equacao"] = "-div(nu(x) grad u(x)) = beta, x em (0,1)^2"
    f.attrs["contorno"] = "u = 0 em todo o contorno (Dirichlet homogêneo)"
    f.attrs["beta"] = BETA
    f.attrs["dominio"] = "(0,1) x (0,1)"
    f.attrs["grade"] = "regular, pontos nos centros das células"
    f.attrs["unidades"] = "adimensionais"
    f.attrs["ordem_eixos"] = "(amostra, x1, x2)"
    f.attrs["n_amostras_original"] = n_original
    f.attrs["n_amostras"] = N_AMOSTRAS
    f.attrs["resolucao_original"] = np.asarray(resolucao_original)
    f.attrs["resolucao_recorte"] = np.asarray(nu.shape[1:])
    f.attrs["passo_espacial"] = PASSO_ESPACIAL
    f.attrs["semente_recorte"] = SEMENTE_RECORTE
    f.attrs["criterio_selecao"] = ("sorteio sem reposição de N_AMOSTRAS índices com "
                                   "numpy.random.default_rng(SEMENTE_RECORTE).choice; "
                                   "um ponto a cada PASSO_ESPACIAL em cada direção")

    opcoes = dict(compression="gzip", compression_opts=4, shuffle=True,
                  chunks=(1,) + nu.shape[1:])

    d = f.create_dataset("entrada/nu", data=nu, **opcoes)
    d.attrs["descricao"] = "coeficiente de difusão (permeabilidade), dois valores: 0.1 e 1.0"
    d.attrs["fracao_nu_1"] = float((nu > 0.5).mean())
    grava_estatisticas(d, nu)

    d = f.create_dataset("saida/u", data=u, **opcoes)
    d.attrs["descricao"] = "solução estacionária (pressão)"
    grava_estatisticas(d, u)

    f.create_dataset("coordenadas/x1", data=x1)
    f.create_dataset("coordenadas/x2", data=x2)
    d = f.create_dataset("indices_originais", data=indices)
    d.attrs["descricao"] = "índice de cada amostra no arquivo original"

print(f"recorte gravado: {CAMINHO_RECORTE} ({CAMINHO_RECORTE.stat().st_size / 1024**2:.1f} MiB)")

with h5py.File(CAMINHO_RECORTE, "r") as f:
    f.visititems(lambda nome, obj: print(f"  {nome:22s} {getattr(obj, 'shape', '')}"))
    for nome in ("entrada/nu", "saida/u"):
        print(f"  {nome}: {dict(f[nome].attrs)}")
