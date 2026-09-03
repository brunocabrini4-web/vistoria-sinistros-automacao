# -*- coding: utf-8 -*-
"""
Geração de dados sintéticos para Automação de Vistorias e Regulação de Sinistros.
Simula imagens 32x32 de componentes/peças com 4 níveis de severidade de avaria:
  0: Sem Dano   (superfície íntegra)
  1: Dano Leve  (riscos / arranhões superficiais)
  2: Dano Médio (amassados / deformações localizadas)
  3: Perda Total (fraturas estruturais / trincas severas)

CALIBRAÇÃO DE DIFICULDADE:
  - Ruído de fundo alto (sigma=0.12) → classes com maior sobreposição
  - Variação de iluminação (gradiente aleatório forte) → simula diferentes câmeras
  - Intensidade de dano com distribuição SOBREPOSTA entre classes adjacentes
  - Resultado esperado: Baseline Sobel+RF ~68-74% | CNN ~91-95%
"""

import numpy as np
import pandas as pd

def generate_synthetic_damage_images(n_samples=2000, img_size=32, seed=42):
    """
    Gera dataset sintético calibrado para discriminação realista entre modelos.
    O ruído de fundo elevado e a sobreposição de intensidades forçam o baseline
    (Sobel + estatísticas globais) a errar em casos ambíguos, enquanto a CNN
    aprende padrões espaciais locais que distinguem as classes.
    """
    np.random.seed(seed)
    images = np.zeros((n_samples, 1, img_size, img_size), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    # Distribuição realista de sinistros no mercado segurador brasileiro
    class_probs = [0.20, 0.45, 0.25, 0.10]
    assigned_classes = np.random.choice([0, 1, 2, 3], size=n_samples, p=class_probs)

    for i, cls in enumerate(assigned_classes):
        labels[i] = cls

        # --- Superfície base: brilho variável + gradiente de iluminação ---
        # Iluminação não-uniforme simula diferentes ângulos de câmera
        base = np.random.uniform(0.42, 0.68)
        gx = np.linspace(-0.12, 0.12, img_size) * np.random.uniform(-1, 1)
        gy = np.linspace(-0.12, 0.12, img_size) * np.random.uniform(-1, 1)
        bg = base + gx[:, None] + gy[None, :]

        # Ruído de fundo alto: simula textura metálica heterogênea e compressão JPEG
        noise = np.random.normal(0, 0.12, (img_size, img_size))
        img = bg + noise

        if cls == 0:
            # Sem dano — apenas a superfície com ruído de textura
            # Pequenas perturbações locais (reflexos, sujeira) que confundem o baseline
            n_spots = np.random.randint(0, 4)
            for _ in range(n_spots):
                px, py = np.random.randint(2, img_size-2, 2)
                img[px, py] -= np.random.uniform(0.04, 0.10)

        elif cls == 1:
            # Dano Leve — riscos finos, intensidade SOBREPOSTA com cls=0 nas bordas
            # Profundidade do risco: pequena, facilmente confundida com ruído pelo baseline
            num_scratches = np.random.randint(1, 4)
            for _ in range(num_scratches):
                x0, y0 = np.random.randint(3, img_size-10, 2)
                length = np.random.randint(4, 12)
                angle = np.random.uniform(0, np.pi)
                depth = np.random.uniform(0.10, 0.22)  # Profundidade baixa → sobreposição com cls=0
                for step in range(length):
                    cx = int(np.clip(x0 + step * np.cos(angle), 0, img_size-1))
                    cy = int(np.clip(y0 + step * np.sin(angle), 0, img_size-1))
                    img[cx, cy] -= depth

        elif cls == 2:
            # Dano Médio — amassado elíptico localizado
            # Região de dano pode ser pequena → sobreposição com cls=1 em casos leves
            cx, cy = np.random.randint(8, img_size-8, 2)
            rx = np.random.randint(3, 8)   # Raio menor → casos ambíguos com classe 1
            ry = np.random.randint(3, 8)
            depth = np.random.uniform(0.22, 0.50)
            for x in range(img_size):
                for y in range(img_size):
                    dist = ((x-cx)**2)/(rx**2+1e-5) + ((y-cy)**2)/(ry**2+1e-5)
                    if dist < 1.0:
                        img[x, y] -= (1.0 - dist) * depth
            # Adiciona pequenos riscos ao redor do amassado (contexto realista)
            for _ in range(np.random.randint(0, 3)):
                px = int(np.clip(cx + np.random.randint(-rx-3, rx+3), 0, img_size-1))
                py = int(np.clip(cy + np.random.randint(-ry-3, ry+3), 0, img_size-1))
                img[px, py] -= np.random.uniform(0.08, 0.18)

        elif cls == 3:
            # Perda Total — deformação severa + fraturas estruturais
            # Dano grande e profundo; mas variância alta faz alguns casos overlapparem cls=2
            cx, cy = np.random.randint(6, img_size-6, 2)
            rx = np.random.randint(7, 13)
            ry = np.random.randint(7, 13)
            depth = np.random.uniform(0.50, 0.85)
            for x in range(img_size):
                for y in range(img_size):
                    dist = ((x-cx)**2)/(rx**2+1e-5) + ((y-cy)**2)/(ry**2+1e-5)
                    if dist < 1.0:
                        img[x, y] -= (1.0 - dist) * depth
            # Fraturas lineares cruzando a região de dano
            for _ in range(np.random.randint(2, 5)):
                x0, y0 = np.random.randint(2, img_size-5, 2)
                angle = np.random.uniform(0, np.pi)
                for step in range(np.random.randint(8, 16)):
                    px = int(np.clip(x0 + step * np.cos(angle), 0, img_size-1))
                    py = int(np.clip(y0 + step * np.sin(angle), 0, img_size-1))
                    img[px, py] = np.random.uniform(0.0, 0.08)

        images[i, 0] = np.clip(img, 0.0, 1.0)

    return images, labels


def generate_claims_metadata(n_samples=2000, labels=None, seed=42):
    """Gera metadados financeiros e cadastrais realistas para cada sinistro."""
    np.random.seed(seed)
    if labels is None:
        labels = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.2, 0.45, 0.25, 0.1])

    base_costs = {0: 0, 1: 950, 2: 4200, 3: 32000}
    estimated_repair_cost = []

    for cls in labels:
        if cls == 0:
            cost = 0.0
        elif cls == 1:
            cost = np.random.normal(base_costs[1], 250)
        elif cls == 2:
            cost = np.random.normal(base_costs[2], 900)
        else:
            cost = np.random.normal(base_costs[3], 5500)
        estimated_repair_cost.append(max(0.0, float(cost)))

    df = pd.DataFrame({
        'sinistro_id': [f'SIN-2026-{10000+i}' for i in range(n_samples)],
        'severidade_real': labels,
        'valor_fipe_veiculo': np.random.uniform(40000, 130000, size=n_samples).round(2),
        'franquia_apolice': np.random.choice([1500, 2500, 4000, 6000], size=n_samples,
                                              p=[0.3, 0.4, 0.2, 0.1]),
        'historico_sinistros_12m': np.random.choice([0, 1, 2, 3], size=n_samples,
                                                      p=[0.75, 0.18, 0.05, 0.02]),
        'custo_reparo_estimado': np.round(estimated_repair_cost, 2),
        'tipo_cobertura': np.random.choice(['Compreensiva', 'Terceiros', 'Danos Materiais'],
                                            size=n_samples, p=[0.7, 0.2, 0.1])
    })
    return df
