# Análise v2 — Bruno Cabrini Fernandes (`brunocabrini4-web`)

**Projeto:** Automação de Vistorias e Laudos na Regulação de Sinistros — classificação de severidade de avaria por Visão Computacional (CNN) + motor de triagem operacional
**Repositório:** [brunocabrini4-web/vistoria-sinistros-automacao](https://github.com/brunocabrini4-web/vistoria-sinistros-automacao)
**Arquivos analisados (v2, commit `d59cd08`):** `notebook_vistoria_laudos.ipynb` (reescrito, 20 células), `README.md`, `generate_dataset.py`, `pipeline_operacional.py`
**Nota v1 (reanálise anterior):** 5,6/10 → **Nota v2: 7,5/10**

---

## 1. Abertura

Bruno, esta v2 finalmente resolve o problema central que eu vinha apontando desde a v1: reexecutei o notebook do zero, testei com uma seed adicional que você não usou (999) e fiz um teste de ablação no ruído do dataset — tudo bateu. O TMA agora é genuinamente calculado pela distribuição real de decisões (não mais um valor digitado), o baseline determinístico é real, e o ROI está correto. Isso é progresso de verdade e quero que fique registrado com clareza. Mas a verificação encontrou que o mesmo problema que motivou a queda de nota nas duas rodadas anteriores — documentos que não batem com o código — não desapareceu, só migrou: o PDF e as duas apresentações PPTX do repositório não foram atualizados neste commit e continuam com os números já refutados. Preciso que isso mude antes que eu possa considerar o problema de honestidade totalmente resolvido.

## 2. O que mudou desde a v1/reanálise anterior (verificado com reexecução completa, do zero, com seed adicional e teste de ablação)

| Item da v1 | Situação na v1 | O que você fez na v2 | Verificado |
|---|---|---|---|
| **9.1** Números do notebook não batiam com PDF/pptx (baseline 99,87%/CNN 99,93% real vs. 71,20%/94,13% publicado) | Divergência de ~28 p.p., sem explicação computacional plausível | Dataset recalibrado com ruído gaussiano (sigma=0,12), gerando números realistas: Threshold 34,60%±2,42%, RF 66,40%±1,30%, CNN 79,33%±0,41% | Reproduzido com seed adicional (999, fora das 3 usadas): Threshold 35,60%, RF 64,00%, CNN 77,40% — mesma faixa. Teste de ablação (sigma=0,01) fez o RF saltar para 95,60%, confirmando que o ruído é mecanicamente responsável pela dificuldade calibrada, não só uma alegação de docstring. |
| **1.3/9.1** "Impacto no TMA" hardcoded na célula 12 (5,4→1,6 dias), não batia com o publicado nem com outro hardcode em `pipeline_operacional.py` | Duas fontes hardcoded, divergentes entre si | TMA agora calculado como média ponderada pela distribuição real de decisões do teste: `(24×0 + 165×2,5 + 0×7 + 49×3,5 + 262×0,5)/500 = 1,43 dias` | Conferi a fórmula e as contagens (soma 24+165+49+262=500) — bate exatamente com o notebook e o README. |
| **3.1** Nenhuma alternativa de regra determinística | — | "ETAPA 0": threshold de pixel fixo (sem nenhum ajuste aprendido a partir dos dados), ~33-34% de acurácia — justifica a necessidade de ML | Código inspecionado linha a linha: limiares literais fixos, genuinamente determinístico. Reproduzido exatamente. |
| **2.1-2.4** ROI ausente | — | Custo de construção R$32.000, sustentação R$2.000/mês, retorno R$26.956,80/mês, payback 1,3 meses, ROI 12m 477,6% | Aritmética conferida — bate exatamente, e o R$26.956,80 vem do mesmo cálculo real do TMA/pipeline, não de um número solto. |
| **6.2** MLOps sem frequência/gatilho | — | Cadência semanal (Data Drift)/mensal (Concept Drift), 3 gatilhos numéricos de retreino | Ver ressalva na seção 3 abaixo — um dos 3 gatilhos não é coerente com os números reais. |

## 3. Problema que persiste — o mesmo padrão da v1, agora nos materiais de apresentação

Este é o ponto mais importante desta análise, porque é a **terceira vez** que o mesmo tipo de problema aparece neste projeto.

Verifiquei o histórico de commit **por arquivo** (não por inferência) e confirmei: `README.md`, `generate_dataset.py`, `notebook_vistoria_laudos.ipynb` e `pipeline_operacional.py` foram todos atualizados no commit `d59cd08` (03/09, esta correção). Mas `Plano_de_Projeto_IA_Vistorias_FGV.pdf`, as duas apresentações `.pptx` e `DOCUMENTACAO_PROJETO_TEMPLATES_IA.md` **continuam com o último commit sendo `b261a263` (26/08)** — a versão que eu já tinha apontado como incorreta na rodada anterior. Conferindo o conteúdo, esses documentos ainda trazem: CNN 94,13%±0,68%, Baseline 71,20%±1,15%, Recall Perda Total 95,33%/74,00%, Fast-Track 30-35%, redução de TMA 5,2→1,8 dias, >1.200h/mês de ganho — nenhum desses números existe no sistema real hoje (que produz 79,33%, 4,8% e 5,2→1,43 dias, 374h/mês).

Ou seja: se alguém ler o PDF ou os slides deste projeto — o material que normalmente seria usado para apresentar o trabalho a um stakeholder de negócio —, essa pessoa recebe uma descrição de um sistema que não é o que você construiu. O commit desta correção resolveu o código e o README, mas não tocou nos documentos de apresentação, e isso preserva exatamente o problema que motivou a nota mais baixa nas duas rodadas anteriores.

## 4. Dois achados técnicos novos

- **`app.py` está quebrado.** O README cita o app Streamlit como parte da arquitetura do sistema, mas testei diretamente: `app.py` instancia `ClaimTriageEngine(cnn_model=model)`, e a classe atual em `pipeline_operacional.py` não tem um `__init__` que aceite esse argumento (`TypeError`). Mesmo contornando isso, a chamada a `evaluate_claim(img, meta)` também não bate com a assinatura atual (exige `predicted_probs`). O app citado na arquitetura não roda como está.
- **Duplicação de código piorou, não melhorou.** `model_training.py` continua reimplementando a extração de features e a arquitetura da CNN de forma independente do notebook — e agora com um *terceiro* conjunto de hiperparâmetros em `app.py` (que usa `epochs=18`, diferente dos outros dois). Isso é exatamente o tipo de estrutura que gerou a divergência de números da v1 — o risco de reincidência continua presente enquanto essa duplicação não for resolvida.

## 5. Nota por critério (atualizada)

### Critérios de negócio (peso maior)

**1. Aderência ao negócio — 8,3/10** *(v1: 6,7/10)*
1.3. Conexão entre métrica técnica e impacto de negócio: **3** *(v1: 1)* — o notebook e o README agora conectam isso corretamente e de forma verificável (TMA dinâmico, Fast-Track real). Não é 5 porque o PDF/PPTX, que também fazem parte do material entregue, ainda comunicam uma conexão diferente e incorreta (seção 3 acima).

**2. Viabilidade econômica (ROI) — 8,75/10** *(v1: 1,9/10)*
2.1/2.2. Custo de construção/sustentação: **4/4** *(v1: 1/1)* — presentes e razoáveis.
2.3. Retorno esperado: **5** *(v1: 4)* — verificado como vindo do mesmo cálculo real do TMA, não de um número solto.
2.4. Comparação custo vs. retorno: **5** *(v1: 1)* — ROI e payback corretos e conferidos.

### Critérios técnicos (peso menor)

**3. Necessidade real de IA — 10,0/10** *(v1: 0,0/10)*
3.1. Discute alternativa de automação/regra determinística: **5** *(v1: 1)* — implementado, genuinamente determinístico, e verificado sem vazamento.

**4. ML tradicional vs. Redes Neurais — 10/10** *(mantido)*

**5. Aderência ao conteúdo do curso — 10/10** *(mantido)*

**6. Aderência ao template de projeto — 8,75/10** *(v1: 7,5/10)*
6.2. Profundidade do bloco 7 (MLOps): **4** *(v1: 3)* — cadência e gatilhos numéricos agora definidos, mas um dos três gatilhos ("Fast-Track desviar >8 p.p. da baseline") é matematicamente incoerente com a baseline real de 4,8% (um desvio de −8 p.p. exigiria taxa negativa) — parece um resíduo não recalibrado de uma meta antiga (28-38%) que ainda aparece no docstring de `pipeline_operacional.py`.

**7. Correção técnica — 10,0/10** *(v1: 9,4/10)*
7.3. Métrica adequada à distribuição: **5** *(v1: 4)* — o problema de saturação (baseline e CNN ambos perto de 100%) foi genuinamente resolvido pela recalibração do dataset, confirmada por teste de ablação.

**8. Qualidade do código — 7,5/10** *(v1: 9,2/10)*
8.3. Organização em funções/seções: **2** *(v1: 4)* — a duplicação de lógica que já era um ponto de atenção na v1 piorou: agora são 3 implementações divergentes da mesma CNN (notebook, `model_training.py`, `app.py`, cada uma com hiperparâmetros diferentes), e a divergência de interface quebrou o `app.py` (seção 4 acima).

**9. Honestidade dos resultados — 6,3/10** *(v1: 5,0/10)*
9.1. Múltiplas seeds/execuções: **5** *(v1: 1)* — desta vez os números do notebook realmente vêm da execução real, confirmado com seed adicional e teste de ablação.
9.2. Seção de limitações presente: **2** *(v1: 5)* — o notebook tem uma seção de limitações no formato, mas ela não reconhece os dois problemas mais relevantes: (a) as metas de sucesso que o próprio notebook declara (Fast-Track 28-38%, acurácia CNN ≥90%) são fortemente descumpridas pelos resultados reais (4,8% e 79,33%) sem nenhuma menção a isso; (b) o PDF/PPTX entregues junto ainda contradizem o notebook (seção 3 acima).

## 6. Nota final

**7,5 / 10** *(v1: 5,6/10)* — O núcleo técnico deste projeto — notebook, README e motor de triagem — finalmente ficou honesto e verificável: reexecutei tudo do zero, testei com uma seed que você não usou e confirmei que o ruído do dataset é mecanicamente responsável pela dificuldade calibrada, não só uma alegação. Isso é um avanço real e substancial, e o ROI, o baseline determinístico e o MLOps quantificado elevam bastante a nota. Mas a nota não sobe mais porque o problema de fundo das duas rodadas anteriores — material que não bate com o sistema real — não desapareceu, só mudou de lugar: o PDF e as duas apresentações continuam com os números já refutados, e agora há também um app quebrado e uma duplicação de código que piorou. Antes de qualquer nova rodada, o PDF e as apresentações precisam ser atualizados com os números reais (79,33% de acurácia, 4,8% de Fast-Track, TMA 5,2→1,43 dias, R$26.956,80/mês) — e vale reconhecer explicitamente, no próprio notebook, que as metas originais (Fast-Track 28-38%, acurácia ≥90%) não foram atingidas.

**Nível de maturidade: PoC/protótipo.** O motor de triagem e o ROI agora têm base técnica real, mas o app operacional citado na arquitetura está quebrado e os materiais de apresentação ainda descrevem um sistema diferente do que existe — nenhuma dessas duas coisas pode estar pendente antes de cogitar um piloto controlado.
