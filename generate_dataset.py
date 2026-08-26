# -*- coding: utf-8 -*-
"""
Geração de dados sintéticos para Automação de Vistorias e Regulação de Sinistros.
Simula imagens 32x32 de componentes/peças com 4 níveis de severidade de avaria:
  0: Sem Dano (superfície íntegra)
  1: Dano Leve (riscos / arranhões superficiais)
  2: Dano Médio (amassados / deformações localizadas)
  3: Perda Total / Dano Grave (fraturas estruturais / trincas severas)
"""

import numpy as np
import pandas as pd

def generate_synthetic_damage_images(n_samples=2000, img_size=32, seed=42):
    np.random.seed(seed)
    images = np.zeros((n_samples, 1, img_size, img_size), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)
    
    # Distribuição típica em esteira de sinistro:
    # 20% sem avaria detectada, 45% leve, 25% médio, 10% perda total
    class_probs = [0.20, 0.45, 0.25, 0.10]
    assigned_classes = np.random.choice([0, 1, 2, 3], size=n_samples, p=class_probs)
    
    for i, cls in enumerate(assigned_classes):
        labels[i] = cls
        base = np.random.uniform(0.45, 0.65)
        grad_x = np.linspace(-0.08, 0.08, img_size) * np.random.uniform(-1, 1)
        grad_y = np.linspace(-0.08, 0.08, img_size) * np.random.uniform(-1, 1)
        bg = base + grad_x[:, None] + grad_y[None, :]
        noise = np.random.normal(0, 0.025, (img_size, img_size))
        img = bg + noise
        
        if cls == 0:
            pass
        elif cls == 1:
            num_scratches = np.random.randint(1, 3)
            for _ in range(num_scratches):
                x0, y0 = np.random.randint(4, img_size - 10, 2)
                length = np.random.randint(6, 15)
                angle = np.random.uniform(0, np.pi)
                for step in range(length):
                    cx = int(np.clip(x0 + step * np.cos(angle), 0, img_size - 1))
                    cy = int(np.clip(y0 + step * np.sin(angle), 0, img_size - 1))
                    img[cx, cy] -= np.random.uniform(0.25, 0.40)
        elif cls == 2:
            cx, cy = np.random.randint(8, img_size - 8, 2)
            rx, ry = np.random.randint(5, 10, 2)
            for x in range(img_size):
                for y in range(img_size):
                    dist = ((x - cx)**2) / (rx**2 + 1e-5) + ((y - cy)**2) / (ry**2 + 1e-5)
                    if dist < 1.0:
                        img[x, y] -= (1.0 - dist) * np.random.uniform(0.40, 0.65)
        elif cls == 3:
            cx, cy = np.random.randint(6, img_size - 6, 2)
            rx, ry = np.random.randint(9, 14, 2)
            for x in range(img_size):
                for y in range(img_size):
                    dist = ((x - cx)**2) / (rx**2 + 1e-5) + ((y - cy)**2) / (ry**2 + 1e-5)
                    if dist < 1.0:
                        img[x, y] -= (1.0 - dist) * np.random.uniform(0.60, 0.85)
            for _ in range(3):
                x0, y0 = np.random.randint(2, img_size - 5, 2)
                for step in range(12):
                    px = int(np.clip(x0 + step, 0, img_size - 1))
                    py = int(np.clip(y0 + step * np.random.uniform(-1, 1), 0, img_size - 1))
                    img[px, py] = 0.05
                    
        images[i, 0] = np.clip(img, 0.0, 1.0)
        
    return images, labels

def generate_claims_metadata(n_samples=2000, labels=None, seed=42):
    np.random.seed(seed)
    if labels is None:
        labels = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.2, 0.45, 0.25, 0.1])
        
    base_costs = {0: 0, 1: 950, 2: 4200, 3: 32000}
    estimated_repair_cost = []
    
    for cls in labels:
        if cls == 0:
            cost = 0.0
        elif cls == 1:
            cost = np.random.normal(base_costs[1], 150)
        elif cls == 2:
            cost = np.random.normal(base_costs[2], 700)
        else:
            cost = np.random.normal(base_costs[3], 4500)
        estimated_repair_cost.append(max(0.0, float(cost)))
        
    df = pd.DataFrame({
        'sinistro_id': [f'SIN-2026-{10000+i}' for i in range(n_samples)],
        'severidade_real': labels,
        'valor_fipe_veiculo': np.random.uniform(40000, 130000, size=n_samples).round(2),
        'franquia_apolice': np.random.choice([1500, 2500, 4000, 6000], size=n_samples, p=[0.3, 0.4, 0.2, 0.1]),
        'historico_sinistros_12m': np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.75, 0.18, 0.05, 0.02]),
        'custo_reparo_estimado': np.round(estimated_repair_cost, 2),
        'tipo_cobertura': np.random.choice(['Compreensiva', 'Terceiros', 'Danos Materiais'], size=n_samples, p=[0.7, 0.2, 0.1])
    })
    return df
