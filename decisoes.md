# Registro de decisões — modelo substitutivo (Darcy 2D)

**Entra / sai.** A rede recebe o coeficiente de difusão ν(x₁, x₂) numa grade 32×32 e devolve
a solução u(x₁, x₂) numa grade 64×64, para −∇·(ν∇u) = 1 em (0,1)², u = 0 no contorno.

## Ordem de execução

1. `python recorte_darcy.py` → gera `darcy_recorte.h5` (uma vez).
2. `surrogate_darcy.ipynb` → etapas 2 a 6; grava tudo em `resultados/`.
3. `analise_darcy.ipynb` → tabelas e figuras a partir de `resultados/` (salva em `resultados/figuras/`).

Ambiente: `pip install -r requirements.txt` (PyTorch com CUDA conforme o site do PyTorch).

## Etapa 1 — Dados

| Decisão | Valor | Motivo |
|---|---|---|
| Conjunto | PDEBench, `2D_DarcyFlow_beta1.0_Train.hdf5` (DaRUS, V8, DOI 10.18419/darus-2986, CC BY 4.0) | conjunto público citado no enunciado; campo → campo; pares independentes |
| Integridade | MD5 `81694ed31306ff2e5f6b76349b0b4389` | confere com o valor publicado no DaRUS |
| Estrutura original | `nu` (10000, 128, 128), `tensor` (10000, 1, 128, 128), coordenadas (128,) nos centros das células | lida do próprio arquivo |
| ν | só dois valores, 0,1 e 1,0 (≈ 48% em 1,0) | conferido numa amostra de 200 campos |
| Tamanho do recorte | 1000 amostras, sorteio sem reposição, semente 2026 | algumas centenas de pares por conjunto bastam para problemas 2D de resolução moderada (enunciado); treino rápido |
| Resolução | 128 → 64 (um ponto a cada 2) | mantém valores do solver original, sem suavização; ν continua binário |
| Estatísticas descritivas | calculadas no recorte inteiro, gravadas como atributos | descrevem o conjunto (etapa 1); não entram em nenhuma escolha do modelo |
| Tempo do solver | não disponível | o PDEBench não publica o custo por simulação; reportamos só o tempo de inferência e de treino |

## Etapa 2 — Divisão

| Decisão | Valor | Motivo |
|---|---|---|
| Estratégia | sorteio de amostras | cada campo ν é sorteado de forma independente; não há parâmetro contínuo nem ordem temporal |
| Proporção | 70/15/15 → 700/150/150 | proporção sugerida no enunciado |
| Reprodutibilidade | semente 2026; índices em `resultados.h5/divisao` | exigência do enunciado |
| Teste fechado | teste só é lido do disco na etapa 6 (`le_amostras(idx_teste)`) | garante que não entra em normalização, POD, baseline nem busca |

## Etapa 3 — Normalização e POD

| Decisão | Valor | Motivo |
|---|---|---|
| Entrada | ν amostrado a cada 2 pontos (32×32 = 1024), z-score global | ν binário; uma média e um desvio bastam; 1024 entradas mantêm a MLP pequena |
| Saída | subtrai o campo médio do treino e divide por um desvio global | é a centralização do POD; desvio único preserva as proporções entre pontos |
| POD | SVD do treino normalizado, até `R_MAX = 128` modos | u é suave: poucos modos concentram a energia; a rede prevê coeficientes em vez de 4096 valores |
| Escala dos coeficientes | c = (ũ·φ)/√M | soma dos quadrados dos erros nos coeficientes = erro quadrático médio por ponto do campo normalizado |
| Verificação | ida e volta da entrada e da saída com `np.allclose` | exigência do enunciado |

## Etapa 4 — Arquitetura e baseline

| Decisão | Valor | Motivo |
|---|---|---|
| Modelo | POD + MLP (ν 32×32 → r coeficientes), GELU, dropout | sugerido no enunciado para campos que a SVD comprime; barato de treinar |
| Baseline | POD + regressão ridge (mesma entrada → mesmos coeficientes) | é o "POD com regressão linear" do enunciado; isola o ganho da não linearidade |
| Ajuste do baseline | λ ∈ 10⁻²…10⁴ e r ∈ {8,…,128} em grade, pela validação | 1024 entradas e 700 amostras: sem penalidade o sistema é mal condicionado |
| Métrica de seleção | erro relativo L2 médio na validação, escala física | declarada antes da busca; é a εₖ do enunciado |

## Etapa 5 — Hiperparâmetros

| Decisão | Valor | Motivo |
|---|---|---|
| Ferramenta | Optuna, TPE (10 tentativas iniciais) + MedianPruner (aquecimento de 100 épocas) | como na prática de Optuna |
| Tentativas | 60, todas com 400 épocas | acima do mínimo de 20; mesmo orçamento para todas |
| Espaço | lr (10⁻⁴–10⁻², log), largura {128, 256, 512, 1024}, camadas 1–6, dropout 0–0,3, weight decay 10⁻⁶–10⁻¹ (log), lote {32, 64, 128}, r 8–128 (log) | sete hiperparâmetros, incluindo o número de modos |
| Otimizador | AdamW + CosineAnnealingLR por passo | weight decay separado da atualização; agenda usada nas práticas |
| Faixa de camadas | ampliada de 1–4 para 1–6 | na primeira busca as cinco melhores tentativas usaram 4 camadas, o limite da faixa; resultados da primeira busca guardados em `resultados_busca_camadas_1a4/` |
| Primeira tentativa | configuração inicial na fila (`enqueue_trial`) | referência para saber se a busca melhorou |

## Etapa 6 — Treino final e teste

| Decisão | Valor | Motivo |
|---|---|---|
| Treino final | melhor configuração, mesmo orçamento, pesos da época de menor E_val | checkpoint pela validação, como pede o enunciado |
| Métricas | MAE, RMSE, erro máximo, ε média e mediana, R², na escala física | Seção 4 do enunciado; u é adimensional |
| Tempo | inferência por amostra (lote e isolada, com sincronização da GPU) e tempo total de treino | exigência do enunciado |
| Arquivos | `modelo_final.pt` (pesos, arquitetura, otimizador, normalização, modos), `resultados.h5`, `tentativas_optuna.csv`, `metricas_teste.csv` | análise sem retreinar |

## Implementação

- `DTYPE = torch.float64` no cabeçalho; trocar para `torch.float32` muda tudo.
- Dados inteiros na GPU; lotes por `torch.randperm` a cada época (cada amostra uma vez por época).
- Dentro do laço de treino só há tensores e arrays; o histórico é pré-alocado e o melhor estado
  é guardado como vetor (`parameters_to_vector`).

## Em aberto

- Juntar o notebook de análise ao principal para a entrega no Colab, se o professor exigir um único notebook.
- Hospedar `darcy_recorte.h5` (Drive ou Kaggle Dataset) e baixar pelo link no início do notebook.
