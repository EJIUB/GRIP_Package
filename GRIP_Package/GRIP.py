import scanpy as sc
import json
import scanpy.external as sce
import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd
from itertools import chain
import ast
import muon as mu
from scipy.stats import entropy
import numpy as np
from collections import Counter
import pickle
import seaborn as sns
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.sparse import spdiags
from scipy.linalg import inv
from gurobipy import Model, GRB, QuadExpr
import sys

# load in PQN package
## read in the JSON file in the parent directory
with open("../../config.json", 'r') as f:
    data = json.load(f)
# Access the dictionary
PQN_Path = data[0]["PQN_Path"]
sys.path.insert(1, PQN_Path)
# import PQN
from minConf.minConf_PQN import minConF_PQN

def L0GLObj(u, X, y, pho):
    # u (feature, 1)
    # X (instance, feature)
    # y (instance, 1)
    # pho (1, 1)
    #print(pho)
    #print(u)
    n, d = X.shape
    SpDiag = spdiags(u.flatten(), 0, d, d)
    # print(SpDiag)
    # print(f"SpDiag: {SpDiag.toarray()[-1][-1]}")
    M = inv((1/pho) * X @ SpDiag @ X.conj().T + np.eye(n))
    f = y.conj().T @ M @ y

    g = -(1/pho) * ((X.conj().T @ M @ y)**2)

    return f, g

def L0Obj(u, X, y, pho):
    # u (feature, 1)
    # X (instance, feature)
    # y (instance, 1)
    # pho (1, 1)
    #print(pho)
    n, d = X.shape
    SpDiag = spdiags(u.flatten(), 0, d, d)
    # print(SpDiag)
    # print(f"SpDiag: {SpDiag.toarray()[-1][-1]}")
    M = inv((1/pho) * X @ SpDiag @ X.conj().T + np.eye(n))
    f = y.conj().T @ M @ y

    g = -(1/pho) * ((X.conj().T @ M @ y)**2)

    return f, g

def L0GL_PPI_Obj(u, X, y, S, pho, lam):
    # u (feature, 1)
    # X (instance, feature)
    # y (instance, 1)
    # pho (1, 1)
    #print(pho)
    #print(u)
    n, d = X.shape
    SpDiag = spdiags(u.flatten(), 0, d, d)
    # print(SpDiag)
    # print(f"SpDiag: {SpDiag.toarray()[-1][-1]}")
    #A = (1/pho) * X @ SpDiag @ X.T + np.eye(n)
    #print("Shape of A:", A.shape)
    #print("Any NaN or Inf?", np.any(~np.isfinite(A)))
    M = inv((1/(pho)) * X @ SpDiag @ X.T + np.eye(n))
    f = (1./n) * y.T @ M @ y + lam * u.T @ S @ u

    g = -(1./n) * (1/(pho)) * ((X.T @ M @ y)**2) + 2 * lam * S @ u

    return f, g

def L0GL_PPI_Obj_Print(u, X, y, S, pho, lam):
    n, d = X.shape
    #print(n)
    SpDiag = spdiags(u.flatten(), 0, d, d)
    # print(SpDiag)
    # print(f"SpDiag: {SpDiag.toarray()[-1][-1]}")
    #A = (1/pho) * X @ SpDiag @ X.T + np.eye(n)
    #print("Shape of A:", A.shape)
    #print("Any NaN or Inf?", np.any(~np.isfinite(A)))
    M = inv((1/(pho)) * X @ SpDiag @ X.T + np.eye(n))
    objp1 = (1./n) * y.T @ M @ y
    objp2 = u.T @ S @ u
    f = objp1 + lam * objp2
    
    #print("MSE Error:", objp1, "Graph Error:", objp2)


def ProjCSimplex(u, k):
    """
    Projects vector u onto the simplex defined by the sum of elements equal to k.
    """
    # u = u.flatten()
    # print(u.shape)
    n, m = u.shape
    #print(f"n: {n}, {m}")

    H = 0.5*np.eye(n)
    f = -0.5 * u
    A = np.ones((1, n))
    b = k

    lb = np.zeros((n, 1))
    ub = np.ones((n, 1))
    
    if np.sum(u) < k and np.all(np.logical_and(u >= 0, u <= 1)):
        up = u
    else:
        d = len(u)
        e = np.ones((d, 1))
        z0 = np.zeros((d, 1))
        l0 = float(0 + np.random.rand() * np.min(u))
        error = 100
        idt = 0
        while error > 1e-8:
            tmp = u - l0
            # tmp[tmp > 1] = 1
            # tmp[tmp < 0] = 0
            tmp = np.clip(tmp, 0, 1)
            error = k - np.sum(tmp)
            n = np.count_nonzero(tmp)
            if n == 0:
                l0 = float(0+np.random.rand() * np.min(u))
                error = 100
                continue
            idt += 1
            l1 = l0 - (error / n)
            tmp = u - l1
            # tmp[tmp > 1] = 1
            # tmp[tmp < 0] = 0
            tmp = np.clip(tmp, 0, 1)
            error = np.abs(k - np.sum(tmp))
            l0 = l1
        
        if l0 < 0:
            l0 = 0
        tmp = u - l0
        # tmp[tmp > 1] = 1
        # tmp[tmp < 0] = 0
        tmp = np.clip(tmp, 0, 1)
        up = tmp

    # print(f"up: {up[-1][-1]}")
    
    return up

def ProjCSimplexGL_Gurobi(u, k, Group, h):
    n, m = u.shape
    g = len(Group)
    
    # Create matrices H1 and H2
    H1 = np.eye(n)
    f1 = -2*u.flatten()

    H2 = np.zeros((g, g))
    f2 = np.zeros(g)

    H = np.block([[H1, np.zeros((n, g))], [np.zeros((g, n)), H2]])
    f = np.concatenate([f1, f2])
    #print(u.shape)
    #print(f.shape)

    # Constructing constraint matrices A1 and A2
    A1 = np.ones((1, n))
    A2 = np.zeros((1, g))
    gcn = 0

    for i in range(g):
        for j in range(len(Group[i])):
            A1t = np.zeros((1, n))
            A1t[0, Group[i][j]] = 1
            A1 = np.vstack([A1, A1t])
            
            A2t = np.zeros((1, g))
            A2t[0, i] = -1
            A2 = np.vstack([A2, A2t])
            gcn += 1

    A1 = np.vstack([A1, np.zeros((1, n))])
    A2 = np.vstack([A2, np.ones((1, g))])
    A = np.hstack([A1, A2])

    # RHS vector
    b = np.zeros(gcn + 2)
    b[0] = k
    b[-1] = h

    # Lower and upper bounds
    lb = np.zeros(n + g)
    ub = np.ones(n + g)

    # Setup Gurobi model
    model = Model()

    # Add variables
    Q = H
    x = model.addMVar(n + g, ub=1.0, lb=0.0)
    
    model.setObjective(x@Q@x+ x@f)
    model.addConstr(A @ x <= b)
    

    # Set Gurobi parameters
    model.setParam('OutputFlag', 0)
    model.setParam('IterationLimit', 500)

    # Optimize model
    model.optimize()

    # Get the results
    up = x.x[:n]
    zp = x.x[n:]

    #print(up.shape)
    return up[:,np.newaxis]

# used for PQN,comparing to ProjCSimplexGL_Gurobi_LB, it has two output
def ProjCSimplexGL_Gurobi_v2(u, k, Group, h):
    n, m = u.shape
    g = len(Group)
    
    # Create matrices H1 and H2
    H1 = np.eye(n)
    f1 = -2*u.flatten()

    H2 = np.zeros((g, g))
    f2 = np.zeros(g)

    H = np.block([[H1, np.zeros((n, g))], [np.zeros((g, n)), H2]])
    f = np.concatenate([f1, f2])
    #print(u.shape)
    #print(f.shape)

    # Constructing constraint matrices A1 and A2
    A1 = np.ones((1, n))
    A2 = np.zeros((1, g))
    gcn = 0

    for i in range(g):
        for j in range(len(Group[i])):
            A1t = np.zeros((1, n))
            A1t[0, Group[i][j]] = 1
            A1 = np.vstack([A1, A1t])
            
            A2t = np.zeros((1, g))
            A2t[0, i] = -1
            A2 = np.vstack([A2, A2t])
            gcn += 1

    A1 = np.vstack([A1, np.zeros((1, n))])
    A2 = np.vstack([A2, np.ones((1, g))])
    A = np.hstack([A1, A2])

    # RHS vector
    b = np.zeros(gcn + 2)
    b[0] = k
    b[-1] = h

    # Lower and upper bounds
    lb = np.zeros(n + g)
    ub = np.ones(n + g)

    # Setup Gurobi model
    model = Model()

    # Add variables
    Q = H
    x = model.addMVar(n + g, ub=1.0, lb=0.0)
    
    model.setObjective(x@Q@x+ x@f)
    model.addConstr(A @ x <= b)
    

    # Set Gurobi parameters
    model.setParam('OutputFlag', 0)
    model.setParam('IterationLimit', 500)

    # Optimize model
    model.optimize()

    # Get the results
    up = x.x[:n]
    zp = x.x[n:]

    #print(up.shape)
    return up[:,np.newaxis], zp[:,np.newaxis]

# used for project, comparing to ProjCSimplexGL_Gurobi_v2, it only has one output
def ProjCSimplexGL_Gurobi_LB(u, k, Group, h):
    n, m = u.shape
    g = len(Group)
    
    # Create matrices H1 and H2
    H1 = np.eye(n)
    f1 = -2*u.flatten()

    H2 = np.zeros((g, g))
    f2 = np.zeros(g)

    H = np.block([[H1, np.zeros((n, g))], [np.zeros((g, n)), H2]])
    f = np.concatenate([f1, f2])
    #print(u.shape)
    #print(f.shape)

    # Constructing constraint matrices A1 and A2
    A1 = np.ones((1, n))
    A1t = -np.ones((1, n))
    A1 = np.vstack([A1, A1t])
    A2 = np.zeros((2, g))
    gcn = 0

    for i in range(g):
        for j in range(len(Group[i])):
            A1t = np.zeros((1, n))
            A1t[0, Group[i][j]] = 1
            A1 = np.vstack([A1, A1t])
            
            A2t = np.zeros((1, g))
            A2t[0, i] = -1
            A2 = np.vstack([A2, A2t])
            gcn += 1

    A1 = np.vstack([A1, np.zeros((1, n))])
    A2 = np.vstack([A2, np.ones((1, g))])
    A = np.hstack([A1, A2])

    # RHS vector
    b = np.zeros(gcn + 3)
    b[0] = k
    b[1] = -k+1
    b[-1] = h

    # Lower and upper bounds
    lb = np.zeros(n + g)
    ub = np.ones(n + g)

    # Setup Gurobi model
    model = Model()

    # Add variables
    Q = H
    x = model.addMVar(n + g, ub=1.0, lb=0.0)
    
    model.setObjective(x@Q@x+ x@f)
    model.addConstr(A @ x <= b)
    

    # Set Gurobi parameters
    model.setParam('OutputFlag', 0)
    model.setParam('IterationLimit', 500)

    # Optimize model
    model.optimize()

    #print(x)
    # Get the results
    up = x.x[:n]
    zp = x.x[n:]

    #print(up.shape)
    return up[:,np.newaxis]

def ProjCSimplexGL_Gurobi_LB_v2(u, k, Group, h):
    n, m = u.shape
    g = len(Group)
    
    # Create matrices H1 and H2
    H1 = np.eye(n)
    f1 = -2*u.flatten()

    H2 = np.zeros((g, g))
    f2 = np.zeros(g)

    H = np.block([[H1, np.zeros((n, g))], [np.zeros((g, n)), H2]])
    f = np.concatenate([f1, f2])
    #print(u.shape)
    #print(f.shape)

    # Constructing constraint matrices A1 and A2
    A1 = np.ones((1, n))
    A1t = -np.ones((1, n))
    A1 = np.vstack([A1, A1t])
    A2 = np.zeros((2, g))
    gcn = 0

    for i in range(g):
        for j in range(len(Group[i])):
            A1t = np.zeros((1, n))
            A1t[0, Group[i][j]] = 1
            A1 = np.vstack([A1, A1t])
            
            A2t = np.zeros((1, g))
            A2t[0, i] = -1
            A2 = np.vstack([A2, A2t])
            gcn += 1

    A1 = np.vstack([A1, np.zeros((1, n))])
    A2 = np.vstack([A2, np.ones((1, g))])
    A = np.hstack([A1, A2])

    # RHS vector
    b = np.zeros(gcn + 3)
    b[0] = k
    b[1] = -k+1
    b[-1] = h

    # Lower and upper bounds
    lb = np.zeros(n + g)
    ub = np.ones(n + g)

    # Setup Gurobi model
    model = Model()

    # Add variables
    Q = H
    x = model.addMVar(n + g, ub=1.0, lb=0.0)
    
    model.setObjective(x@Q@x+ x@f)
    model.addConstr(A @ x <= b)
    

    # Set Gurobi parameters
    model.setParam('OutputFlag', 0)
    model.setParam('IterationLimit', 500)

    # Optimize model
    model.optimize()

    # Get the results
    up = x.x[:n]
    zp = x.x[n:]

    #print(up.shape)
    return up[:,np.newaxis], zp[:,np.newaxis]


# used for project, comparing to ProjCSimplexGL_Gurobi_v2, it only has one output
def ProjCSimplex_Gurobi_LB(u, k):
    n, m = u.shape
    #g = len(Group)
    
    # Create matrices H1 and H2
    H1 = np.eye(n)
    f1 = -2*u.flatten()

    #H2 = np.zeros((g, g))
    #f2 = np.zeros(g)

    #H = np.block([[H1, np.zeros((n, g))], [np.zeros((g, n)), H2]])
    #f = np.concatenate([f1, f2])
    #print(u.shape)
    #print(f.shape)

    # Constructing constraint matrices A1 and A2
    A1 = np.ones((1, n))
    #A1t = -np.ones((1, n))
    #A1 = np.vstack([A1, A1t])
    
    
    # RHS vector
    b = np.zeros(1)
    b[0] = k
    #b[1] = -k+1

    # Setup Gurobi model
    model = Model()

    # Add variables
    Q = H1
    f = f1
    A = A1
    x = model.addMVar(n, ub=1.0, lb=0.0)
    
    model.setObjective(x@Q@x+ x@f)
    model.addConstr(A @ x == b)
    

    # Set Gurobi parameters
    model.setParam('OutputFlag', 0)
    model.setParam('IterationLimit', 500)

    # Optimize model
    model.optimize()

    #print(x)
    # Get the results
    up = x.x[:n]
    zp = x.x[n:]

    #print(up.shape)
    return up[:,np.newaxis]
    
def Split_Data(RNAdata, TG, TFs, Percent):
    X = RNAdata[:, TFs].X.toarray()
    y = RNAdata[:, TG].X.toarray()
    
    # split the data into trainning and testing
    NumTotal = len(y)
    #print(NumTotal)
    Ind = np.random.permutation(NumTotal)
    NumTrain = int(NumTotal*Percent)
    NumTest = NumTotal - NumTrain
    IndTrain = Ind[0:NumTrain]
    IndTest = Ind[NumTrain:]
    #print(IndTrain)
    #print(IndTest)

    # trainning data
    y_train = y[IndTrain,:]
    X_train = X[IndTrain,:]
    #print(y_train.shape, X_train.shape)

    # test data
    y_test = y[IndTest,:]
    X_test = X[IndTest,:]
    #print(y_test.shape, X_test.shape)
    
    return X_train, y_train, X_test, y_test


def Prepare_Exp_Data(RNAdata, TG, TFs, TF_Focus):
    
    Gene_TFs = [TG] + TFs
    TG_TFFocus = [TG] + [TF_Focus]
    
    # extract gene expression data for TG and the focused TF
    RNA_TG_TFFocus = RNAdata[:,TG_TFFocus]
    
    # find mask where TG ang TF_Focus are expressed together
    ExpMat_t = RNA_TG_TFFocus.X.toarray().T
    mask = (ExpMat_t[0, :] != 0) & (ExpMat_t[1, :] != 0)
    
    # extract expression for TG ang all TFs
    RNAdata_TG_TFs = RNAdata[mask,Gene_TFs]
    
    #ExpMat = RNA_TG_TFs.X.toarray().T
    
    return RNAdata_TG_TFs
    
def Extract_Solution_v2(u_output,  k_input):
        
    u_select = u_output.flatten()
    Idt_u = np.argsort(-u_select.flatten())[0:k_input]
    
    return Idt_u

def GRIP_Ensemble(anndata_RNA, TGName, TFCandidates, SimMat, Train_Percentage, TopK, pho, lamb_range):
    # 
    Num_TFs = len(TFCandidates)
    TFs_Infered = list()
    
    for TFi in TFCandidates:
        # remove dropouts in RNA for both TG ang TFi
        RNA_TG_TFs_ = Prepare_Exp_Data(anndata_RNA, TGName, TFCandidates, TFi)
        
        # split data into training and testing
        X_train, y_train, X_test, y_test = Split_Data(RNA_TG_TFs_, TGName, TFCandidates, Train_Percentage)
        NumTest = len(y_test)
        print(X_train.shape, X_test.shape)
        if NumTest <= 3:
            continue
        
        # GRIP
        MSE_ = np.zeros(len(lamb_range))
        TF_Select_Collect = {}
        lamb_tried = {}
        for i in range(len(lamb_range)):
            lamb = lamb_range[i]
            #print("lambda = ", lamb, end=': ')
            
            uSimplex = np.ones((Num_TFs, 1)) * (1 / Num_TFs)
    
            #print(lamb)
            # Set up Objective Function
            funObj_PPI = lambda w: L0GL_PPI_Obj(w, X_train, y_train, SimMat, pho, lamb)
            # Set up Simplex Projection Function
            funProj_GL_LB = lambda w: ProjCSimplex_Gurobi_LB(w, TopK) #lambda w: ProjCSimplexGL_Gurobi_LB(w, k, Group, h)
            # parameters that can be changed
            options = {'maxIter': 400, 'verbose': -1}
            
            uout, obj, _ = minConF_PQN(funObj_PPI, uSimplex, funProj_GL_LB, options)
    
            L0GL_PPI_Obj_Print(uout, X_train, y_train, SimMat, pho, lamb)
    
            uout_ppi = ProjCSimplex_Gurobi_LB(uout, TopK)
            #print(np.sum(uout_ppi))
    
            SelectID = Extract_Solution_v2(uout_ppi, TopK)

            TF_Select = list()
            for idt in SelectID:
                TF_Select.append(TFCandidates[idt])
                #print(TF_Select)
    
            Xselect = X_train[:, SelectID]
            yselect = y_train
            #print(Xselect.shape, yselect.shape)
            w_est = np.linalg.pinv(Xselect.T @ Xselect + pho*np.eye(TopK)) @ Xselect.T @ yselect
            #print(w_est)
    
            MSE_[i] = (1. / NumTest) * np.linalg.norm(y_test - X_test[:,SelectID] @ w_est)
            lamb_tried[i] = lamb
            TF_Select_Collect[i] = TF_Select
            #print("Test ", i, "MSE: ", MSE_[i],  "Lambda = ", lamb_tried[i], "TF selected: ", TF_Select_Collect[i])
            
        min_index = np.argmin(MSE_)
        print("Final:", "TG:", TGName, "Expressed TF:", TFi, "TopK:", TF_Select_Collect[min_index])
        TFs_Infered.extend(TF_Select_Collect[min_index])    
        
    return TFs_Infered
        