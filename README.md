# Automação de Vistorias e Laudos na Regulação de Seguros 🚗🔍

Projeto de Ciência de Dados e Inteligência Artificial desenvolvido para **Excelência Operacional e Regulação de Sinistros**, aplicando **Visão Computacional (CNN)** e **Processamento de Regras de Negócio** para triagem automatizada, esteira de *Fast-Track* (STP) e redução do Tempo Médio de Atendimento (TMA).

---

## 📌 Contexto & Desafios Operacionais

Nas seguradoras e empresas de regulação, o fluxo convencional de sinistros enfrenta:
1. **Gargalo Pericial:** Peritos dedicando tempo a pequenos arranhões e orçamentos triviais.
2. **Alto TMA:** Demora de 3 a 7 dias úteis entre o aviso de sinistro e a autorização de reparo.
3. **Falta de Padronização:** Variações subjetivas no julgamento de avarias entre oficinas e reguladores.

### Solução Proposta
Uma esteira híbrida com:
- **Rede Neural Convolucional (CNN):** Classificação automática da severidade da avaria a partir das fotos do sinistro (*Sem Dano*, *Leve*, *Médio*, *Perda Total*).
- **Motor de Triagem Inteligente (*Triage Engine*):** Combinação do score de visão computacional com o valor do orçamento, franquia e histórico do cliente.
- **Roteamento Dinâmico:**
  - 🚀 **Fast-Track (STP):** Auto-aprovação em segundos de sinistros de baixo risco.
  - 🛠️ **Mesa Pericial:** Encaminhamento direto de casos médios e complexos.
  - 🚨 **Unidade Especial de Investigação (SIU):** Alerta de divergências e suspeitas de fraude.

---

## 📊 Arquitetura de Modelos

| Componente | Baseline Tradicional | Deep Learning (CNN) |
|---|---|---|
| **Abordagem** | Filtros Sobel + Estatísticas + Random Forest | PyTorch CNN (3 blocos Conv2D + BatchNorm + MaxPool + Dropout) |
| **Padrões Capturados** | Apenas intensidade média e gradientes simples | Deformações geométricas, microfissuras e texturas complexas |
| **Invariância a Iluminação** | Baixa (sensível a sombras e brilhos) | Alta (robusta a variações de celular e luz) |
| **Recall Perda Total** | ~68% - 75% | **> 92%** |

---

## 📈 Impactos em Excelência Operacional (Simulação de 2.000 Vistorias)

- **Taxa de Fast-Track (STP):** ~32% a 40% dos sinistros aprovados sem intervenção humana.
- **Economia de Horas Periciais:** > 1.600 horas de reguladores liberadas para casos complexos.
- **Redução de TMA:** Queda do tempo médio de liquidação de **5.2 dias para 1.8 dias**.
- **Satisfação do Cliente (NPS):** Liberação de indenizações/ordens de serviço em minutos para casos leves.

---

## 📁 Estrutura de Arquivos

```
vistoria-sinistros-automacao/
│
├── notebook_vistoria_laudos.ipynb   # Notebook completo no padrão didático FGV
├── generate_dataset.py              # Gerador de fotos de avarias e metadados
├── model_training.py                # Treinador Baseline vs CNN e validação
├── pipeline_operacional.py          # Motor de decisão e simulação de KPIs
└── README.md                        # Documentação executiva e técnica
```

---

## 🚀 Como Executar

Execute o pipeline completo ou abra o notebook interativo:
```bash
python generate_dataset.py
python pipeline_operacional.py
```
