from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

@lru_cache(maxsize=1)
def train():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    d = load_breast_cancer(as_frame=True)
    X = d.data
    y = 1 - d.target.to_numpy() # malignant = 1
    a,b,c,e = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    scaler = StandardScaler().fit(a)
    a,b = scaler.transform(a),scaler.transform(b)
    models = {'Logistic regression':LogisticRegression(max_iter=1000), 'Random forest':RandomForestClassifier(n_estimators=100,random_state=42)}
    for m in models.values(): m.fit(a,c)
    net = nn.Sequential(nn.Linear(30,32),nn.ReLU(),nn.Linear(32,1))
    opt = torch.optim.Adam(net.parameters(),lr=.005)
    tx,ty = torch.tensor(a,dtype=torch.float32),torch.tensor(c,dtype=torch.float32).reshape(-1,1)
    for _ in range(100):
        opt.zero_grad(); loss=nn.functional.binary_cross_entropy_with_logits(net(tx),ty); loss.backward(); opt.step()
    net.eval()
    def neural(x):
        with torch.no_grad(): return torch.sigmoid(net(torch.tensor(x,dtype=torch.float32))).numpy().ravel()
    scores={k:m.predict(b) for k,m in models.items()}; scores['PyTorch MLP']=(neural(b)>=.5).astype(int)
    metrics={k:dict(accuracy=accuracy_score(e,p),precision=precision_score(e,p,zero_division=0),recall=recall_score(e,p,zero_division=0),f1=f1_score(e,p,zero_division=0)) for k,p in scores.items()}
    return d,scaler,models,neural,metrics

def predict(values):
    d,s,models,neural,_=train()
    x=np.asarray(values,dtype=float)
    if x.shape!=(30,) or not np.isfinite(x).all(): raise ValueError('Provide 30 finite numeric features')
    z=s.transform(pd.DataFrame([x],columns=d.feature_names))
    out={k:float(m.predict_proba(z)[0,1]) for k,m in models.items()}; out['PyTorch MLP']=float(neural(z)[0])
    return out
