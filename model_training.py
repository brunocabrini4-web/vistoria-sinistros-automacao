# -*- coding: utf-8 -*-
"""
Modelos de Classificação de Vistoria:
1. Baseline: Extrator de Gradiente / Textura (Sobel/Variância) + Regressão Logística / Floresta.
2. Deep Learning: Rede Convolucional (PyTorch CNN) com Convoluções 2D, MaxPool e Dropout.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, recall_score, f1_score, confusion_matrix
from scipy.ndimage import sobel

def extract_baseline_features(images):
    """
    Extrai estatísticas tradicionais de processamento de imagem:
    - Intensidade média, desvio padrão, mínimo, percentil 10
    - Gradiente Sobel (magnitude de bordas) média e desvio padrão
    """
    n_samples = images.shape[0]
    features = []
    for i in range(n_samples):
        img = images[i, 0]
        mean_val = np.mean(img)
        std_val = np.std(img)
        min_val = np.min(img)
        p10_val = np.percentile(img, 10)
        
        # Sobel gradientes
        sx = sobel(img, axis=0)
        sy = sobel(img, axis=1)
        sobel_mag = np.hypot(sx, sy)
        sobel_mean = np.mean(sobel_mag)
        sobel_max = np.max(sobel_mag)
        sobel_std = np.std(sobel_mag)
        
        features.append([mean_val, std_val, min_val, p10_val, sobel_mean, sobel_max, sobel_std])
    return np.array(features, dtype=np.float32)

class DamageCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(DamageCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 16x16
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 8x8
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        out = self.classifier(feat)
        return out

def train_baseline(X_train_img, y_train, X_test_img, y_test, seed=42):
    X_train_feat = extract_baseline_features(X_train_img)
    X_test_feat = extract_baseline_features(X_test_img)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=seed, max_depth=6)
    clf.fit(X_train_feat, y_train)
    
    y_pred = clf.predict(X_test_feat)
    y_prob = clf.predict_proba(X_test_feat)
    
    acc = accuracy_score(y_test, y_pred)
    rec_severe = recall_score(y_test, y_pred, labels=[3], average='micro')
    
    return {
        'model': clf,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'accuracy': acc,
        'recall_severe': rec_severe,
        'report': classification_report(y_test, y_pred, output_dict=True)
    }

def train_cnn(X_train, y_train, X_test, y_test, epochs=25, batch_size=64, lr=0.002, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    model = DamageCNN(num_classes=4)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    model.train()
    for epoch in range(epochs):
        for bx, by in train_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        test_inputs = torch.tensor(X_test)
        logits = model(test_inputs)
        probs = torch.softmax(logits, dim=1).numpy()
        preds = np.argmax(probs, axis=1)
        
    acc = accuracy_score(y_test, preds)
    rec_severe = recall_score(y_test, preds, labels=[3], average='micro')
    
    return {
        'model': model,
        'y_pred': preds,
        'y_prob': probs,
        'accuracy': acc,
        'recall_severe': rec_severe,
        'report': classification_report(y_test, preds, output_dict=True)
    }
