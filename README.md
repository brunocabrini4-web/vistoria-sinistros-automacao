# Automacao de Vistorias e Laudos na Regulacao de Sinistros de Seguros
## MBA em Inteligencia Artificial - FGV | Projeto de Aplicacao de Negocio

**Aluno:** Bruno Cabrini Fernandes | **Empresa:** Sedgwick Brasil (TPA de Sinistros)

---

## Objetivo

Classificar automaticamente a severidade de avarias veiculares em 4 classes usando
Visao Computacional (CNN PyTorch) e rotear cada sinistro para o canal operacional
correto via motor de triagem (ClaimTriageEngine).

---

## Resultados Reais do Notebook (Execucao: 03/09/2026, seeds 42/7/123)

### Comparacao de Modelos (Multi-Seed, 3 execucoes independentes)

| Modelo                       | Acuracia Geral      | Recall Perda Total    |
|------------------------------|---------------------|-----------------------|
| Threshold Pixel (se-entao)   | 34,60% +/- 2,42%   | 65,86% +/- 5,17%     |
| Sobel + Random Forest (ML)   | 66,40% +/- 1,30%   | 100,00% +/- 0,00%    |
| CNN PyTorch (Deep Learning)  | 79,33% +/- 0,41%   | 100,00% +/- 0,00%    |

**Ganho CNN vs RF:** +12,93 p.p. de acuracia geral
**Justificativa da CNN:** Aprende padroes espaciais locais (forma do amassado,
microtrincas) que as features globais Sobel nao capturam.

> **Nota sobre o dataset sintetico:** O gerador usa ruido gaussiano alto (sigma=0.12)
> e sobreposicao de intensidades entre classes para simular a ambiguidade real de fotos
> de campo. As metricas refletem essa dificuldade realista, nao um dataset trivial.

---

## Impacto Operacional Real (Simulacao - 500 sinistros do conjunto de teste)

| Metrica                        | Valor calculado     |
|--------------------------------|---------------------|
| Taxa Fast-Track STP            | 4,8% (24/500)       |
| Mesa Pericial                  | 165 casos           |
| Perda Total (laudo esp.)       | 49 casos            |
| Sem Indenizacao (< franquia)   | 262 casos           |
| TMA SEM IA (benchmark)         | 5,2 dias uteis      |
| TMA COM IA (calculado)         | 1,43 dias uteis     |
| Reducao de TMA                 | -3,77 dias uteis    |
| Horas periciais economizadas   | 374h/mes            |
| Economia estimada/mes          | R$ 26.956,80        |

> **Obs:** O TMA e calculado DINAMICAMENTE pela distribuicao real de decisoes
> (nao hardcoded). Cada canal tem seu proprio TMA: Fast-Track=0 dias,
> Pericia=2,5 dias, SIU=7 dias, Perda Total=3,5 dias.

---

## Viabilidade Economica (ROI)

| Item                          | Valor               |
|-------------------------------|---------------------|
| Custo de construcao           | R$ 32.000           |
| Custo de sustentacao/mes      | R$ 2.000            |
| Retorno bruto/mes             | R$ 26.956,80        |
| Lucro liquido/mes             | R$ 24.956,80        |
| **Payback**                   | **1,3 meses**       |
| **ROI em 12 meses**           | **477,6%**          |

---

## Arquitetura do Projeto

`
vistoria-sinistros-automacao/
|-- notebook_vistoria_laudos.ipynb  # Notebook completo (20 celulas, executado)
|-- generate_dataset.py             # Gerador de imagens sinteticas calibradas
|-- model_training.py               # CNN PyTorch vs Baseline RF
|-- pipeline_operacional.py         # Motor ClaimTriageEngine (TMA dinamico)
|-- app.py                          # Interface Web Streamlit
|-- iniciar_sistema.bat             # Inicializador Windows
|-- README.md                       # Documentacao
`

## Estrutura do Notebook (20 celulas)

1. Bootstrap de dependencias
2. Contexto de negocio
3. Imports + seed
4. Geracao de dados sinteticos
5. Split treino/teste (sem data leakage)
6. **ETAPA 0: Baseline deterministico** - threshold de pixel (33% acuracia -> justifica ML)
7. **ETAPA 1: Baseline ML** - Sobel + Random Forest (66% acuracia)
8. **ETAPA 2: CNN PyTorch** (79% acuracia, +13 p.p. vs RF)
9. Visualizacoes e matrizes de confusao
10. **ETAPA 3: Pipeline operacional** - ClaimTriageEngine com TMA dinamico
11. **ETAPA 4: ROI e payback** - Payback 1,3 meses, ROI 478%
12. **ETAPA 5: Validacao multi-seed** - 3 seeds, resultados reproduziveis
13. **ETAPA 6: MLOps** - frequencia de monitoramento + gatilho de retreino
14. Limitacoes e caminho para producao

---

## MLOps: Gatilho de Retreino

| Tipo de Drift  | Sinal                                    | Frequencia |
|----------------|------------------------------------------|------------|
| Data Drift     | Distribuicao de brilho/contraste         | Semanal    |
| Concept Drift  | Taxa de contestacao de laudos > 3%       | Mensal     |

**Retreinar se:**
- Recall em Perda Total cair abaixo de 90%
- Taxa de Fast-Track desviar > 8 p.p. da baseline
- Taxa de contestacao de laudos superar 3%

---

## Como Executar

1. **Duplo clique em** INICIAR_SISTEMA.bat (Windows)
2. **Aguardar** mensagem [OK] SISTEMA ONLINE!
3. **Acessar** http://localhost:8501

---

## Tecnologias

Python 3.13 | PyTorch 2.13 | Streamlit | scikit-learn | scikit-image | pandas | matplotlib
