# CW4545

#!/bin/env python3
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import(
     accuracy_score,
     f1_score,
     precision_score,
     roc_auc_score,
     recall_score,
     )
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# Load Data Set
train_df = pd.read_csv("Train.csv")
test_df = pd.read_csv("Test.csv")

drop_cols = ["label", "attack_type"]

X_train_raw = train_df.drop(columns=drop_cols)
y_train = train_df["label"].to_numpy(dtype=np.float32)

X_test_raw = test_df.drop(columns=drop_cols)
y_test = test_df["label"].to_numpy(dtype=np.float32)

#2. One-Hot Encode categorically codes consistently across train and test

cat_cols = ["protocol_type", "service", "flag"]
X_train_enc = pd.get_dummies(X_train_raw, columns=cat_cols, dtype=np.float32)
X_test_enc = pd.get_dummies(X_test_raw, columns=cat_cols, dtype=np.float32)
X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0.0)

#3. Fit scaler only on train
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_enc.to_numpy(dtype=np.float32))
X_test_scaled = scaler.transform(X_test_enc.to_numpy(dtype=np.float32))

train_loader = DataLoader(
TensorDataset(torch.tensor(X_train_scaled), torch.tensor(y_train)), batch_size = 256, shuffle=True)

test_loader = DataLoader(
TensorDataset(torch.tensor(X_test_scaled), torch.tensor(y_test)), batch_size = 256, shuffle=False)

#4. Define MLP
class TrafficNN(nn.Module):
    def __init__(self, in_features: int):
      super().__init__()
      self.net = nn.Sequential(
      nn.Linear(in_features, 256),
      nn.BatchNorm1d(256),
      nn.ReLU(),
      nn.Dropout(0.3),
      nn.Linear(256, 128),
      nn.BatchNorm1d(128),
      nn.ReLU(),
      nn.Dropout(0.2),
      nn.Linear(128, 64),
      nn.ReLU(),
      nn.Linear(64, 1), #raw logit for BCEWIthLogitsLoss
    )
      
    def forward(self, x):
      return self.net(x)
        
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TrafficNN(X_train_scaled.shape[1]).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)


#5. Train

epochs = 10
for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for xb, yb in train_loader:xb, yb = xb.to(device), yb.to(device)
    optimizer.zero_grad()
    logits = model(xb)
    yb = yb.float().view_as(logits)
    loss = criterion(logits, yb)
    loss.backward()
    optimizer.step()
    total_loss += loss.item() * len(yb)
     
if  (epoch + 1) % 5 == 0 or epoch == 0:
    print(f"Epoch {epoch + 1:02d}/{epochs:02d} - Train Loss: {total_loss / len(y_train):.4f}")
    
 #6. Evaluate on Test set
 
model.eval()
probs_list = []
with torch.no_grad():
    for xb, yb in test_loader:
      xb = xb.to(device)
      probs = torch.sigmoid(model(xb)).cpu().numpy() 
      probs_list.append(probs)
      
y_prob = np.concatenate(probs_list)
y_pred = (y_prob >= 0.5).astype(int)

print("\nTest Metrics:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision:{precision_score(y_test, y_pred, zero_division=0):.4f}")
print(f"F1 score: {f1_score(y_test, y_pred, zero_division=0):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(f"REcall: {recall_score(y_test, y_pred, zero_division=0):.4f}")
       
      
      
      
      
      
      
      
      
      
