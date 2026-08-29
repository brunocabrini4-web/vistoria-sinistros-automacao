# Análise — Bruno Cabrini Fernandes (`brunocabrini4-web`)

**Projeto:** Automação de Vistorias e Laudos na Regulação de Seguros — classificação de severidade de avaria por Visão Computacional (CNN) + motor de triagem operacional (Fast-Track/STP)
**Repositório:** [brunocabrini4-web/vistoria-sinistros-automacao](https://github.com/brunocabrini4-web/vistoria-sinistros-automacao)
**Arquivos analisados (reanálise pós-commit `b261a263`, 26/08 19:41):** `notebook_vistoria_laudos.ipynb`, `Plano_de_Projeto_IA_Vistorias_FGV.pdf`, `DOCUMENTACAO_PROJETO_TEMPLATES_IA.md`, `README.md`, `generate_dataset.py`, `model_training.py`, `pipeline_operacional.py`, `app.py`, apresentações `Apresentacao_Projeto_FGV_Vistorias_IA.pptx` (9 slides) e `Apresentacao_Executiva_3_Slides_FGV.pptx` (3 slides — conferida, repete os mesmos números fabricados 94,1%/35%/95,3%/5,2→1,8, não altera nenhuma nota)

> **Nota sobre esta reanálise:** uma análise anterior deste mesmo repositório havia identificado que os números publicados no PDF/pptx contradiziam o resultado real do notebook. O aluno fez um novo commit (`b261a263`, 26/08 19:41) cuja mensagem afirma corrigir isso ("CNN PyTorch: 94.1% de acuracia vs Baseline Sobel+RF: 71.2%"). Esta reanálise reexecutou a verificação do zero, célula a célula, e **a inconsistência não foi corrigida** — ver critério "Honestidade dos resultados" abaixo para a comparação numérica completa.

---

## 1. Abertura

Bruno, obrigado por continuar iterando no projeto! Como Analista de Operações na Sedgwick — uma das maiores TPAs (*third-party administrators*) de sinistros do mundo — o tema de automatizar a triagem de vistorias e laudos continua extremamente aderente ao seu dia a dia, e o motor de regras em `pipeline_operacional.py` e o app em `app.py` seguem mostrando pensamento de produtização real. Só que esta reanálise, focada especificamente em confirmar se a divergência de números apontada antes havia sido corrigida, encontrou que ela persiste de forma quase idêntica — é o ponto que precisa da sua atenção antes de qualquer outra melhoria.

## 2. Resumo do projeto

O projeto usa um dataset sintético de 2.000 "vistorias" (imagens 32×32 em escala de cinza) para classificar a severidade de avarias veiculares em 4 classes (Sem Dano, Leve, Médio, Perda Total). Compara um baseline de visão computacional tradicional (features estatísticas + gradiente Sobel alimentando um Random Forest) contra uma CNN em PyTorch (3 blocos convolucionais + BatchNorm + Dropout), e propõe um motor de triagem (`ClaimTriageEngine`) que roteia cada sinistro para Fast-Track, Mesa Pericial, Perda Total ou Investigação Antifraude (SIU) com base na saída do modelo e nos metadados financeiros do sinistro.

## 3. Nota por critério

### Critérios de negócio (peso maior)

**1. Aderência ao negócio — 6,7/10**
1.1. Métrica de sucesso nomeada como receita/custo: **5** — "Economia Estimada em Vistorias: R$ 56.160,00" e "R$ 180/caso" (célula 12 do notebook e slide "Ganhos em Excelência Operacional" do pptx).
1.2. Métrica quantificada: **5** — taxa de Fast-Track (30-35%) e >1.200h/mês estão numéricos no PDF (seção 1) e no pptx; já o TMA (5,2→1,8 dias) é quantificado no pptx/README/`DOCUMENTACAO_PROJETO_TEMPLATES_IA.md`, mas o PDF (seção 1) só registra a meta ("reduzir o TMA médio para menos de 2 dias úteis"), sem o valor de partida 5,2.
1.3. Conexão entre métrica técnica e impacto de negócio: **1** — o PDF conecta Recall em Perda Total a "evitar autorização indevida de reparo leve" (seção 6) usando o número de 95,3%, que **não corresponde** ao que o notebook produz (ver Honestidade). Além disso, a própria taxa de Fast-Track que o notebook calcula de fato diverge da que é publicada: a célula 12 imprime `🚀 Aprovados no Fast-Track (STP): 312 (62.4%)`, quase o dobro dos "30% a 35%" citados no PDF (seção 1) e no pptx ("🚀 32% a 35% — Taxa de Fast-Track (STP)"). A mesma célula 12 ainda imprime "Impacto no TMA: Redução estimada de 5.4 dias para 1.6 dias" — um número hardcoded, não calculado a partir dos dados de teste, que diverge tanto do 5,2→1,8 publicado quanto do hardcoded (também sem cálculo real) em `pipeline_operacional.py`. O elo entre o que o modelo realmente produz e o que é reportado como impacto de negócio está quebrado em três pontos diferentes, não só um.

**2. Viabilidade econômica (ROI) — 1,9/10**
2.1. Custo de construção estimado: **1** — ausente em todo o material (PDF, pptx, `DOCUMENTACAO_PROJETO_TEMPLATES_IA.md`, `README.md`).
2.2. Custo de sustentação estimado: **1** — a seção 7 do PDF fala de monitoramento de drift, mas não estima custo de retraining/infra.
2.3. Retorno esperado com número: **4** — R$ 56.160 (célula 12) e >1.200h/mês (PDF seção 1) são números concretos.
2.4. Comparação custo vs. retorno: **1** — nenhum payback, ROI% ou breakeven é calculado em nenhum lugar do material.

### Critérios técnicos (peso menor)

**3. Necessidade real de IA — 0/10**
3.1. Discute alternativa de automação/regra determinística: **1** — o "baseline" apresentado (Sobel + Random Forest) já é ML, não uma regra determinística simples; nenhum documento discute se um threshold direto sobre alguma estatística de imagem (sem qualquer classificador) resolveria parte do problema antes de partir para IA.

**4. ML tradicional vs. Redes Neurais — 10/10**
4.1. Compara explicitamente contra ML tradicional: **5** — Random Forest com features Sobel vs. CNN, com justificativa (seção 4 do PDF, célula 6-7 do notebook).
4.2. Baseline executado e comparado de fato: **5** — ambos treinados e avaliados no mesmo split (`X_train_img`/`X_test_img`, célula 7 e célula 9).

**5. Aderência ao conteúdo do curso — 10/10**
5.1. Nomeia arquitetura vista em aula: **5** — CNN com Conv2D+BatchNorm+ReLU+MaxPool (Aula 4).
5.2. Arquitetura adequada ao tipo de dado: **5** — dado é imagem (avaria fotografada), CNN é a escolha correta.
5.3. *(não aplicável — problema não é de texto)*

**6. Aderência ao template de projeto — 7,5/10**
6.1. Cobre os 7 blocos do `templates_projetos_ia.md`: **5** — `Plano_de_Projeto_IA_Vistorias_FGV.pdf` cobre rigorosamente as 7 seções, e o novo `DOCUMENTACAO_PROJETO_TEMPLATES_IA.md` vai além, formalizando também o Template de Prompt Estruturado (14 passos) e o roteiro de slides — cobertura acima da média da turma.
6.2. Profundidade do bloco 7 (MLOps): **3** — a seção 7 do PDF descreve uma arquitetura de implantação concreta ("Microsserviço encapsulado em API REST (FastAPI/PyTorch) integrado a uma interface web operacional em Streamlit") e nomeia sinais reais de monitoramento — Data Drift ("alterações no padrão de iluminação e resolução de novas câmeras") e Concept Drift ("taxa de contestação de orçamentos pelas oficinas parceiras") — o que já vai além do genérico "monitorar periodicamente". Mas a seção não define **nenhuma frequência** de monitoramento nem um **gatilho** (nem sequer qualitativo) de quando retreinar ou quando o modelo deve ser revisado/aposentado: o PDF não diz o que fazer quando o drift for de fato detectado. Falta a metade do bloco que orienta a decisão real de produção.

**7. Correção técnica — 9,4/10**
7.1. Código executa sem erro: **5** — as 9 células de código têm `execution_count` sequencial (1→9) e nenhuma saída de erro.
7.2. Split antes de pré-processamento: **5** — `train_test_split` (célula 7) ocorre antes da extração de features Sobel (`extract_sobel_features`), que é calculada por imagem, sem ajuste de parâmetros no conjunto completo.
7.3. Métrica adequada à distribuição: **4** — usa Acurácia + Recall na classe minoritária (Perda Total, 10% da base), adequado ao desbalanceamento, mas a Acurácia geral por si é pouco informativa dado que os dois modelos saturam perto de 100% (célula 7: baseline 99,80%; célula 9: CNN 100,00%).
7.4. Baseline no mesmo split/dados: **5** — ambos usam `X_train_img`/`X_test_img` idênticos (célula 7 e célula 9).

**8. Qualidade do código — 9,2/10**
8.1. Seeds fixadas: **5** — `SEED=42`, `np.random.seed`, `torch.manual_seed` e `random_state=SEED` no Random Forest (célula 2 e 7).
8.2. Dependências declaradas: **5** — célula 0, `%pip install -q numpy pandas matplotlib seaborn scikit-learn scipy torch`.
8.3. Organização em funções/seções: **4** — notebook bem seccionado com markdown, e o projeto vai além do notebook com módulos separados (`generate_dataset.py`, `model_training.py`, `pipeline_operacional.py`, `app.py`). Ressalva ainda presente: esses módulos continuam duplicando (em vez de reaproveitar via `import`) a lógica do notebook — `extract_baseline_features` (`model_training.py`) e `extract_sobel_features` (célula 7 do notebook) são a mesma função escrita duas vezes; `generate_synthetic_damage_images` (`generate_dataset.py`) e `generate_inspection_dataset` (célula 4) idem.

**9. Honestidade dos resultados — 5,0/10**
9.1. Múltiplas seeds/execuções ou justificativa: **1** — a validação multi-seed está implementada (célula 14, seeds 42/7/123), o que segue sendo louvável como *procedimento*. Mas os **números continuam não batendo, e de forma praticamente idêntica à análise anterior**:

   | Métrica | **Notebook (célula 14, real)** | **PDF / pptx / `DOCUMENTACAO_PROJETO_TEMPLATES_IA.md`** |
   |---|---|---|
   | Acurácia Geral — Baseline | **99,87% ± 0,09%** | 71,20% ± 1,15% |
   | Acurácia Geral — CNN | **99,93% ± 0,09%** | 94,13% ± 0,68% (▲ +22,9 p.p.) |
   | Recall Perda Total — Baseline | **100,00% ± 0,00%** | 74,00% ± 2,30% |
   | Recall Perda Total — CNN | **99,32% ± 0,96%** | 95,33% ± 1,15% (▲ +21,3 p.p.) |

   O notebook entregue mostra o baseline **empatando ou superando** a CNN (100,00% vs. 99,32% de recall na classe crítica). Os valores publicados (71,20%/74,00% vs. 94,13%/95,33%) não aparecem em nenhuma saída de célula do notebook. A mensagem do commit `b261a263` ("CNN PyTorch: 94.1% de acuracia vs Baseline Sobel+RF: 71.2%") reproduz exatamente os números do PDF/pptx — ou seja, o aluno atualizou a *narrativa* do commit e possivelmente os textos, mas **não** a execução real do pipeline. Conferi ainda `generate_dataset.py` e `model_training.py`: usam a mesma função de geração de dados (`generate_synthetic_damage_images`/`generate_inspection_dataset`, corpo idêntico) e os mesmos hiperparâmetros do notebook (`RandomForestClassifier(n_estimators=100, max_depth=6)`, mesma arquitetura `DamageCNN`) — não há uma "versão alternativa" plausível do código que produza os números publicados. Isto é agravado por um segundo ponto de divergência interno, novo nesta versão: a célula 12 do próprio notebook calcula a taxa de Fast-Track real (312/500 = 62,4%), que também diverge dos "30% a 35%" reportados no PDF/pptx. Há ainda um **terceiro ponto**, na mesma célula 12: o print "Impacto no TMA: Redução estimada de 5.4 dias para 1.6 dias" é uma string hardcoded, não calculada a partir dos dados de teste — e diverge tanto do valor publicado no PDF/pptx (5,2→1,8 dias) quanto do hardcoded em `pipeline_operacional.py` (que também fixa 5,2→1,8, igualmente sem cálculo real a partir de dados). Ou seja, nem o notebook nem o script de produção calculam essa métrica de fato, e os dois hardcodes sequer batem entre si. A conclusão central do projeto (CNN muito superior ao baseline) continua sem sustentação no código entregue.
9.2. Seção de limitações presente: **5** — o slide 8 do pptx `Apresentacao_Projeto_FGV_Vistorias_IA.pptx` traz uma seção de limitações explícita e honesta ("Dados Sintéticos... Ausência de Ruídos Extremos... Ângulo Único"); a célula 15 do notebook, por sua vez, também é uma seção de limitações honesta, mas sobre outro conteúdo ("Ângulos e Oclusões", "Fraude de Imagem (Spoofing)", "Resolução e Pré-processamento") — nenhuma das duas menciona a divergência acima.

## 4. Pontos fortes

- **6.1 Cobertura dos 7 blocos do template** (5/5): `Plano_de_Projeto_IA_Vistorias_FGV.pdf` cobre rigorosamente as 7 seções, e o novo `DOCUMENTACAO_PROJETO_TEMPLATES_IA.md` vai além, formalizando também o Template de Prompt Estruturado e o roteiro de apresentação executiva — nível de detalhe acima da média da turma.
- **4.2 Baseline executado e comparado de fato** (5/5): Random Forest com features Sobel e CNN treinados e avaliados no mesmo split (`X_train_img`/`X_test_img`, célula 7 e célula 9), não apenas discutido em texto.
- **7.2 Split antes de pré-processamento** (5/5): `train_test_split` (célula 7) ocorre antes da extração de features Sobel (`extract_sobel_features`), sem ajuste de parâmetros no conjunto completo — sem vazamento.
- **9.2 Seção de limitações presente** (5/5): slide 8 do pptx `Apresentacao_Projeto_FGV_Vistorias_IA.pptx` traz uma seção de limitações explícita e honesta ("Dados Sintéticos... Ausência de Ruídos Extremos... Ângulo Único"); a célula 15 do notebook também é honesta, mas sobre outro conteúdo ("Ângulos e Oclusões", "Fraude de Imagem (Spoofing)", "Resolução e Pré-processamento").

## 5. Pontos de melhoria

- **9.1 Múltiplas seeds/execuções ou justificativa** (1/5): a validação multi-seed está implementada (célula 14, seeds 42/7/123) — louvável como procedimento —, mas os números publicados no PDF/pptx/`DOCUMENTACAO_PROJETO_TEMPLATES_IA.md` (Baseline 71,20%/CNN 94,13%) não correspondem ao que a célula 14 realmente produz (Baseline 99,87%/CNN 99,93%); é o achado central desta reanálise e o que mais penaliza a nota.
- **1.3 Conexão entre métrica técnica e impacto de negócio** (1/5): além da divergência acima, a própria taxa de Fast-Track calculada pelo notebook (célula 12: 62,4%) diverge da publicada no PDF/pptx (30-35%), e o mesmo print da célula 12 traz um "Impacto no TMA" hardcoded (5,4→1,6 dias) que não bate nem com o publicado (5,2→1,8) nem com o hardcoded de `pipeline_operacional.py` — o elo entre o que o modelo produz e o que é reportado como impacto de negócio está quebrado em três pontos diferentes.
- **2.1/2.2 Custo de construção e sustentação** (1/5 cada): ausentes em todo o material, apesar do retorno (R$ 56.160/mês, >1.200h/mês) já estar quantificado.
- **2.4 Comparação custo vs. retorno** (1/5): nenhum payback, ROI% ou breakeven é calculado em nenhum lugar do material.

## 6. Nota final

**5,6 / 10** — Projeto continua bem estruturado no plano de negócio e no MLOps (motor de triagem + app funcional), com cobertura completa do template e arquitetura correta para o tipo de dado. A nota cai em relação à análise anterior (5,9) porque a reanálise, feita especificamente para verificar a correção prometida no commit `b261a263`, confirmou que **a inconsistência entre notebook e material publicado não foi corrigida** — os números do notebook são quase idênticos aos da versão anterior — e descobriu duas divergências internas adicionais (taxa de Fast-Track 62,4% real vs. 30-35% publicado, e um "Impacto no TMA" hardcoded na célula 12 que não bate nem com o valor publicado nem com o hardcoded de `pipeline_operacional.py`). Combinado com a ausência total de análise de ROI/custo, os dois fatores de maior peso na rubrica seguem sendo os que mais penalizam o trabalho.

**Nível de maturidade: PoC/protótipo.** A seção 7 do PDF já projeta uma arquitetura de deploy real (API FastAPI/PyTorch + app Streamlit) e nomeia sinais concretos de drift, mas sem nenhuma estimativa de custo de construção/sustentação (2.1, 2.2, 2.4) nem frequência ou gatilho de retreino (6.2), ainda falta base para decidir uma entrada em produção — e a inconsistência entre os números do notebook e do material publicado (critério 9) precisa ser resolvida antes mesmo de cogitar um piloto controlado.

## 7. Task list para evoluir o trabalho

**1. Aderência ao negócio**
- [ ] **1.3 Conexão entre métrica técnica e impacto de negócio (1/5):** o Bloco D é direto — "Traduza a complexidade técnica em valor financeiro e operacional." — e o Bloco B pergunta "qual métrica de negócio define sucesso?". Aqui o problema não é a ausência da tradução (ela existe, célula 12/PDF seção 1), mas que ela **não bate com o que o pipeline realmente produz**: a célula 12 calcula 62,4% de Fast-Track, o PDF/pptx publicam 30-35%. Como em `01-deteccao-fraude.ipynb` (célula 21), que pondera o custo assimétrico de aprovar por engano um caso grave vs. mandar um caso simples para perícia, use esse mesmo raciocínio para justificar o threshold de orçamento (R$ 3.500) do `ClaimTriageEngine` com o número real de Fast-Track, não com uma meta publicada que o código não confirma. — ver célula 12 do notebook e `pipeline_operacional.py`

**2. Viabilidade econômica (ROI)**
- [ ] **2.1 Custo de construção (1/5):** o Bloco C trata isso como "custo computacional — treino e inferência têm custo, meça contra o orçamento disponível" e recomenda "comece sempre por um baseline simples. Se ele já resolve, um modelo mais complexo só se justifica se o ganho superar o custo." Estime o custo de rotulagem das fotos de vistoria, o tempo/infra de treino da CNN (25 épocas, mini-batches de 64) e o custo de construir a API FastAPI + app Streamlit descritos na seção 7 do PDF. — ver `Plano_de_Projeto_IA_Vistorias_FGV.pdf` (seções 4 e 7)
- [ ] **2.2 Custo de sustentação (1/5):** o Bloco B contrasta automação com IA — "atualiza-se a regra manualmente" vs. "retreina-se o modelo periodicamente" — esse é o custo recorrente que falta estimar: frequência de retreino diante do Data Drift já identificado na própria seção 7 do PDF (câmeras/resoluções novas) e custo de manter o motor de triagem monitorado. — ver `Plano_de_Projeto_IA_Vistorias_FGV.pdf` (seção 7)
- [ ] **2.3 Retorno esperado com número (4/5):** já numérico (R$ 56.160/mês, >1.200h/mês, célula 12 e PDF seção 1), mas falta a memória de cálculo (quantos sinistros/mês, valor médio de vistoria evitada) que sustente esses números — o Bloco D recomenda usar placeholders explícitos (`[Inserir...]`) quando a suposição não é exata em vez de publicar só o resultado final. Tornar essa conta auditável também ajudaria a expor a divergência do item 1.3 antes da publicação. — ver célula 12 e PDF seção 1
- [ ] **2.4 Comparação custo vs. retorno (1/5):** o Bloco C fecha o raciocínio de seleção de algoritmo com "um modelo mais complexo só se justifica se o ganho superar o custo". O curso não formaliza uma fórmula de ROI/payback, mas depois de estimar 2.1/2.2 (custo) e já ter 2.3 (retorno quantificado), aplique `ROI = (retorno - custo) / custo` ou um payback em meses para checar se a CNN se paga frente ao baseline Sobel+RF, bem mais barato de treinar e manter. — ausente em todo o material

**3. Necessidade real de IA**
- [ ] **3.1 Discute alternativa de automação/regra simples (1/5):** o Bloco B traz o teste direto: "A lógica pode virar regras fixas (se-então)? O problema muda muito/tem grande variação? Há dados históricos suficientes? Três "sim" seguidos = provavelmente um projeto de IA. Se alguma resposta for "não", automação simples resolve com menos custo e mais previsibilidade." O próprio "baseline" do projeto (Sobel + Random Forest) já é ML, não uma regra determinística. Como em `06-diagnostico-imagem-medica.ipynb` (célula 13, limiar de intensidade de pixel) ou `05-visao-computacional-varejo.ipynb` (célula 11, limiar de intensidade média), teste um threshold simples sobre alguma estatística da imagem (ex: área de pixels escuros/deformados) antes de justificar Random Forest ou CNN — talvez ele já resolva sozinho o caso mais fácil ("Sem Dano" vs. resto). — nenhuma menção encontrada no PDF nem no notebook

**6. Aderência ao template de projeto**
- [ ] **6.2 Profundidade do bloco 7/MLOps (3/5):** o plano já nomeia sinais concretos de drift (mudança de câmera/resolução para Data Drift; taxa de contestação de orçamentos para Concept Drift) e uma arquitetura de deploy real (API FastAPI + Streamlit) — mas não diz o que fazer quando esse drift for de fato detectado. Defina uma frequência de revisão (ex: mensal) e um gatilho numérico de retreino/aposentadoria (ex: "retreinar se o Recall em Perda Total cair abaixo de 90%"), no mesmo padrão de precisão que a própria seção 6 do PDF já usa para a meta de 95,3%. — ver `Plano_de_Projeto_IA_Vistorias_FGV.pdf` (seção 7)

**7. Correção técnica**
- [ ] **7.3 Métrica adequada à distribuição (4/5):** isso não tem um trecho específico no material do curso sobre "teto de métrica", mas a Acurácia geral pouco discrimina quando baseline e CNN saturam perto de 100% (célula 7: 99,80%; célula 9: 100,00%). A causa raiz é o dataset sintético (célula 4/`generate_dataset.py`) ser fácil demais; considere reportar F1 macro ou AUC-PR por classe além de Acurácia/Recall, e recalibrar a dificuldade do dataset para que a métrica volte a discriminar de fato os dois modelos. — ver células 4, 7 e 9

**8. Qualidade do código**
- [ ] **8.3 Organização em funções/seções (4/5):** isso não é conteúdo do curso (é engenharia de software, fora do escopo de Redes Neurais Aplicadas a Negócios), mas vale como dica prática: sincronizar `model_training.py`, `generate_dataset.py` e `pipeline_operacional.py` com o notebook via `import` — hoje há cópias duplicadas da mesma lógica (`extract_baseline_features`/`extract_sobel_features`; `generate_synthetic_damage_images`/`generate_inspection_dataset`), o que aumenta o risco de inconsistências como as apontadas no critério 9. — ver `model_training.py` e `generate_dataset.py`

**9. Honestidade dos resultados**
- [ ] **9.1 Múltiplas seeds/execuções (1/5):** o Bloco A é direto — "Cada comparação foi rodada com 3 sementes aleatórias diferentes (não uma vez só), para separar ganho real de sorte da rodada." — e esse procedimento já está implementado corretamente na célula 14 (seeds 42/7/123). O problema não é o processo, é a divulgação: reexecute `notebook_vistoria_laudos.ipynb` do zero (Restart & Run All) e copie literalmente o output da célula 14 para o PDF/pptx/`DOCUMENTACAO_PROJETO_TEMPLATES_IA.md`/`README.md`, em vez de manter os números antigos (71,20%/94,13%) que a mensagem do commit `b261a263` reafirma sem que o código tenha mudado. — ver célula 14 do notebook

## 8. Tópicos para o aluno revisar

- **Honestidade e robustez de resultados / validação multi-seed** (Bloco C — Design de Projetos de IA) — motivado por `notebook_vistoria_laudos.ipynb` (célula 14) comparado ao PDF/pptx e à mensagem do commit `b261a263`: o procedimento de multi-seed está correto, mas os números reportados não vêm dessa execução. Antes de mais mudanças, vale reconferir manualmente célula por célula que o que está escrito no PDF é uma cópia literal do output do notebook, e não um valor digitado à parte.
- **ROI e viabilidade econômica de projetos de IA** (Bloco C / `templates_projetos_ia.md`, seção MLOps) — motivado pela ausência de qualquer estimativa de custo no PDF: o template pede explicitamente custo de dados/treino/infra vs. retorno, e essa parte segue totalmente ausente no trabalho.
- **Necessidade real de IA vs. automação simples** (Bloco C) — motivado pela ausência de qualquer discussão de alternativa determinística no PDF/notebook: antes de justificar Random Forest ou CNN, vale exercitar a pergunta "um threshold simples resolveria parte disso?".
- **Desenho de datasets sintéticos para comparação justa** (Aula 4 — CNN, e Bloco B — Redes Neurais) — motivado pela célula 4 do notebook: quando baseline e modelo avançado saturam ambos perto de 100%, a comparação deixa de discriminar a real vantagem da rede neural; vale revisar como calibrar a dificuldade de um dataset sintético para que ele seja um teste válido da hipótese.
