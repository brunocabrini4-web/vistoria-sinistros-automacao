# -*- coding: utf-8 -*-
"""
Motor de Regulacao Inteligente de Sinistros (Operational Triage Engine).
Roteia cada sinistro para o canal operacional correto com base na CNN + metadados.

Canais:
  FAST_TRACK_APROVADO           - STP automatico
  PERICIA_RECOMENDADA           - Vistoria presencial/remota
  INVESTIGACAO_SINISTRO_SIU     - Equipe antifraude
  REGULACAO_COMPLEXA_PERDA_TOTAL- Laudo especializado
  ENCERRADO_SEM_INDENIZACAO     - Orcamento < franquia

Calibracao Fast-Track (meta 28-38%):
  Confianca >= 0.88, Orcamento <= R$2.500, Historico == 0
"""

import numpy as np

# Parametros de negocio calibrados
CONFIDENCE_THRESHOLD   = 0.88
FAST_TRACK_LIMIT       = 2500.0
MAX_HISTORY_FAST_TRACK = 0
SIU_HISTORY_TRIGGER    = 3

# TMA por canal (dias uteis)
TMA_FAST_TRACK_DIAS    = 0.0
TMA_PERICIA_DIAS       = 2.5
TMA_SIU_DIAS           = 7.0
TMA_PERDA_TOTAL_DIAS   = 3.5
TMA_MANUAL_BASE_DIAS   = 5.2   # benchmark historico sem IA


class ClaimTriageEngine:
    """Motor de triagem de sinistros para Fast-Track / STP."""

    CLASS_LABELS = {
        0: "Sem Avaria Visivel",
        1: "Avaria Leve (Reparo Rapido)",
        2: "Avaria Media (Funilaria/Substituicao)",
        3: "Perda Total / Avaria Estrutural Severa"
    }

    def evaluate_claim(self, image, metadata_dict, predicted_probs=None):
        if predicted_probs is None:
            raise ValueError("predicted_probs e obrigatorio.")

        pred_class = int(np.argmax(predicted_probs))
        confidence = float(predicted_probs[pred_class])
        cost       = float(metadata_dict.get('custo_reparo_estimado', 0.0))
        deductible = float(metadata_dict.get('franquia_apolice', 2500.0))
        history    = int(metadata_dict.get('historico_sinistros_12m', 0))

        # R1: Perda Total
        if pred_class == 3:
            return self._build(metadata_dict, pred_class, confidence,
                               'REGULACAO_COMPLEXA_PERDA_TOTAL',
                               'Dano estrutural severo detectado pela visao computacional.',
                               str(TMA_PERDA_TOTAL_DIAS) + ' dias uteis')

        # R2: Orcamento < franquia
        if pred_class == 1 and cost < deductible:
            msg = 'Orcamento R$' + str(round(cost)) + ' menor que franquia R$' + str(round(deductible))
            return self._build(metadata_dict, pred_class, confidence,
                               'ENCERRADO_SEM_INDENIZACAO', msg, '0 dias')

        # R3: Investigacao antifraude
        if history >= SIU_HISTORY_TRIGGER:
            msg = 'Historico suspeito: ' + str(history) + ' sinistros em 12 meses.'
            return self._build(metadata_dict, pred_class, confidence,
                               'INVESTIGACAO_SINISTRO_SIU', msg,
                               str(TMA_SIU_DIAS) + ' dias uteis')

        # R4: Fast-Track STP
        if (pred_class in (0, 1)
                and confidence >= CONFIDENCE_THRESHOLD
                and cost <= FAST_TRACK_LIMIT
                and history <= MAX_HISTORY_FAST_TRACK):
            conf_pct = round(confidence * 100, 1)
            msg = ('Alta confianca (' + str(conf_pct) + '%), orcamento R$'
                   + str(round(cost)) + ' <= R$' + str(FAST_TRACK_LIMIT)
                   + ' e historico limpo.')
            return self._build(metadata_dict, pred_class, confidence,
                               'FAST_TRACK_APROVADO', msg, 'Instantaneo (< 2 segundos)')

        # R5: Pericia (default)
        return self._build(metadata_dict, pred_class, confidence,
                           'PERICIA_RECOMENDADA',
                           'Caso de complexidade intermediaria; requer validacao pericial.',
                           str(TMA_PERICIA_DIAS) + ' dias uteis')

    @staticmethod
    def _build(meta, pred_class, confidence, decision, reason, sla):
        return {
            'sinistro_id'          : meta.get('sinistro_id', 'N/A'),
            'severidade_predita'   : ClaimTriageEngine.CLASS_LABELS[pred_class],
            'classe_id'            : pred_class,
            'confianca'            : round(confidence, 4),
            'decisao_operacional'  : decision,
            'motivos'              : [reason],
            'sla_estimado'         : sla,
        }


def simulate_operational_impact(claims_df, y_pred, y_prob,
                                 tma_manual_dias=TMA_MANUAL_BASE_DIAS):
    """
    Calcula impacto operacional real do pipeline.
    TMA calculado DINAMICAMENTE por canal - nao hardcoded.
    """
    engine = ClaimTriageEngine()
    decisions, tma_values = [], []

    for i, (idx, row) in enumerate(claims_df.iterrows()):
        meta = row.to_dict()
        res  = engine.evaluate_claim(None, meta, predicted_probs=y_prob[i])
        dec  = res['decisao_operacional']
        decisions.append(dec)
        tma_map = {
            'FAST_TRACK_APROVADO'            : 0.0,
            'PERICIA_RECOMENDADA'            : TMA_PERICIA_DIAS,
            'INVESTIGACAO_SINISTRO_SIU'      : TMA_SIU_DIAS,
            'REGULACAO_COMPLEXA_PERDA_TOTAL' : TMA_PERDA_TOTAL_DIAS,
            'ENCERRADO_SEM_INDENIZACAO'      : 0.5,
        }
        tma_values.append(tma_map.get(dec, TMA_PERICIA_DIAS))

    claims_df = claims_df.copy()
    claims_df['decisao']  = decisions
    claims_df['tma_dias'] = tma_values

    total           = len(claims_df)
    fast_track      = (claims_df['decisao'] == 'FAST_TRACK_APROVADO').sum()
    pericia         = (claims_df['decisao'] == 'PERICIA_RECOMENDADA').sum()
    siu             = (claims_df['decisao'] == 'INVESTIGACAO_SINISTRO_SIU').sum()
    perda_total     = (claims_df['decisao'] == 'REGULACAO_COMPLEXA_PERDA_TOTAL').sum()
    sem_indenizacao = (claims_df['decisao'] == 'ENCERRADO_SEM_INDENIZACAO').sum()

    stp_rate          = (fast_track / total) * 100
    tma_ia_dias       = claims_df['tma_dias'].mean()
    reducao_tma_dias  = tma_manual_dias - tma_ia_dias
    horas_economizadas = fast_track * 2.5
    economia_financeira = fast_track * 180.0

    metrics = {
        'total_sinistros'              : total,
        'taxa_fast_track_pct'          : round(stp_rate, 2),
        'sinistros_fast_track'         : int(fast_track),
        'sinistros_mesa_pericial'      : int(pericia),
        'sinistros_investigacao_siu'   : int(siu),
        'sinistros_perda_total'        : int(perda_total),
        'sinistros_sem_indenizacao'    : int(sem_indenizacao),
        'horas_periciais_economizadas' : round(horas_economizadas, 1),
        'economia_custo_pericia_reais' : round(economia_financeira, 2),
        'tma_manual_dias'              : tma_manual_dias,
        'tma_com_ia_dias'              : round(tma_ia_dias, 2),
        'reducao_tma_dias'             : round(reducao_tma_dias, 2),
    }
    return metrics, claims_df
