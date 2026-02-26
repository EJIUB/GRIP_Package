import scanpy as sc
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
import json
import os
import sys
from pathlib import Path

curpath=Path.cwd()
parent_path = curpath.parent.parent
confpath=parent_path / 'config.json'
with open(confpath) as json_data_file:
    data = json.load(json_data_file)
print(data,flush=True)
print(data[0]['PQN_Path'],flush=True)

sys.path.insert(1, data[0]['PQN_Path'])
# import PQN
from minConf.minConf_PQN import minConF_PQN


def Fetch_OpenRegions_Around_Gene_GroundTruth(OpenReg_AroundGene_DF, PCHiC_GT_DF, GeneName, ColName):
    # Check whether the gene is in the dataframes
    if GeneName not in OpenReg_AroundGene_DF['Gene'].values:
        print(GeneName, "is not in the openregion around gene dataframe!")
        return 0
    
        
    tmplist = OpenReg_AroundGene_DF[OpenReg_AroundGene_DF['Gene'] == GeneName][ColName].tolist()
    tmplist_ = list(set(list(chain.from_iterable(tmplist))))
    #OpenRegions = list(set(OpenReg_AroundGene_DF[OpenReg_AroundGene_DF['Gene'] == GeneName][ColName].))
    
    return tmplist_

def Fetch_PCHiC_GroundTruth_OpenRegion_Around_Gene(PCHiC_GT_DF, GeneName, ColName):
    TGList = list(chain.from_iterable(PCHiC_GT_DF['baitNameList'].tolist()))
    #print(TGList[0:10])
    if GeneName not in TGList:
        #print(GeneName, "is not in the openregion around gene PCHiC dataframe!")
        return 0
        
    PCHiC_GT_Gene_DF = PCHiC_GT_DF[PCHiC_GT_DF['baitNameList'].apply(lambda x: GeneName in x)]
    
    GT_OpenReg_List = list(chain.from_iterable(PCHiC_GT_Gene_DF[ColName].tolist()))

    GT_OpenReg_List = list(set(GT_OpenReg_List))

    return GT_OpenReg_List
    
        
def Fetch_OpenRegions_Around_Gene_GroundTruth(OpenReg_AroundGene_DF, PCHiC_GT_DF, ColName_PCHiC):
    TGList = OpenReg_AroundGene_DF['Gene'].tolist()
    
    GT_TG_List = list()
    #count = 0
    for tg in TGList:
        Gene_GT_OpenReg = Fetch_PCHiC_GroundTruth_OpenRegion_Around_Gene(PCHiC_GT_DF, tg, ColName_PCHiC)
        if Gene_GT_OpenReg == 0:
            GT_TG_List.append([])
        else:
            GT_TG_List.append(Gene_GT_OpenReg)
        #count = count + 1
        #print(count)
            
    OpenReg_AroundGene_DF['GroundTruth_PCHiC'] = GT_TG_List
    
    OpenReg_AroundGene_DF['#_GroundTruth'] = OpenReg_AroundGene_DF['GroundTruth_PCHiC'].apply(len)
    
    OpenReg_AroundGene_DF_Sort = OpenReg_AroundGene_DF.sort_values(by='#_GroundTruth', ascending=False)
    
    return OpenReg_AroundGene_DF_Sort

def Fetch_TFs(TGName, OpenReg_AroundGene_DF, TFMatching_CISBP_DF, TFMatching_HOCOMOCO_DF, TFMatching_JASPAR_DF, qv_threshold):
    # Open regions around TG in scATAC
    OpenReg_List = OpenReg_AroundGene_DF[OpenReg_AroundGene_DF['Gene'] == TGName]['OpenRegion_Within_250000'].tolist()[0]
    #print(OpenReg_List) 
    
    # Open regions around TG in PCHiC
    #OpenReg_GT_List = OpenReg_AroundGene_DF[OpenReg_AroundGene_DF['Gene'] == TGName]['GroundTruth_PCHiC'].tolist()[0]
    #print()
    
    TFList_CISBP_Col = list()
    TFList_HOCOMOCO_Col = list()
    TFList_JASPAR_Col = list()
    Hit_Col = list()
    for opreg in OpenReg_List:
        
        #if opreg in OpenReg_GT_List:
        #    Hit_Col.append(1)
        #else:
        #    Hit_Col.append(0)
        
        # TF match in CISBP
        DFtmp = TFMatching_CISBP_DF[TFMatching_CISBP_DF['ATAC_seq_OpenReg'] == opreg]
        DFtmp = DFtmp[DFtmp['q-value'] <= qv_threshold]
        TFList_CISBP = DFtmp['TF'].tolist()
        TFList_CISBP = list(set(TFList_CISBP))
        TFList_CISBP_Col.append(TFList_CISBP)
        
        # TF match in HOCOMOCO
        DFtmp = TFMatching_HOCOMOCO_DF[TFMatching_HOCOMOCO_DF['ATAC_seq_OpenReg'] == opreg]
        DFtmp = DFtmp[DFtmp['q-value'] <= qv_threshold]
        TFList_HOCOMOCO = DFtmp['TF'].tolist()
        TFList_HOCOMOCO = list(set(TFList_HOCOMOCO))
        TFList_HOCOMOCO_Col.append(TFList_HOCOMOCO)
        
        # TF match in JASPAR
        DFtmp = TFMatching_JASPAR_DF[TFMatching_JASPAR_DF['ATAC_seq_OpenReg'] == opreg]
        DFtmp = DFtmp[DFtmp['q-value'] <= qv_threshold]
        TFList_JASPAR = DFtmp['TF'].tolist()
        TFList_JASPAR = list(set(TFList_JASPAR))
        TFList_JASPAR_Col.append(TFList_JASPAR)
        
        
    DF_Gene_Potential_TFs = pd.DataFrame({
                            'scATAC_OpenReg':OpenReg_List,
                            'CISBP_TFs': TFList_CISBP_Col,
                            'HOCOMOCO_TFs':TFList_HOCOMOCO_Col,
                            'JASPAR_TFs':TFList_JASPAR_Col})#,
                            #'GroundTruth': Hit_Col}) 
    
    return DF_Gene_Potential_TFs
    
    
        
def Convet_2DList_1D(List2D):
    list_1d = list(set(chain.from_iterable(List2D)))
    
    return list_1d
        
        
        
def Entropy_IntList(Array1D):
    # Count occurrences of each unique value
    counts = np.bincount(Array1D)

    # Normalize counts to get probabilities
    probabilities = counts / counts.sum()

    # Compute entropy
    entropy_value = entropy(probabilities, base=2)  # Use base 2 for bits
    #print(f"Entropy: {entropy_value}")
    
    if len(counts) <= 1:
        normal_entropy = 0.0
    else:
        normal_entropy = entropy_value / np.log2(len(counts))
        #print(normal_entropy)
    
    return normal_entropy



def normalized_entropy_from_numpy(data):
    """
    Compute the normalized entropy of a 1D NumPy integer array.
    
    Parameters:
        data (np.ndarray): Input 1D array of integers.
        
    Returns:
        float: Normalized entropy value.
    """
    # Count occurrences of each unique value
    unique, counts = np.unique(data, return_counts=True)
    
    # Convert counts to probabilities
    probabilities = counts / counts.sum()
    
    # Compute Shannon entropy
    H = -np.sum(probabilities * np.log2(probabilities))
    
    # Compute maximum possible entropy
    max_entropy = np.log2(len(unique))  # log2(number of unique values)
    
    # Calculate normalized entropy
    return H / max_entropy if max_entropy > 0 else 0


def Short_Path_DSD_Matrix(Gnx, TFlist, MaxLen = 5):
    NodesG = Gnx.nodes
    
    N = len(TFlist)
    Smat = np.zeros((N,N))
    
    for i in range(N):
        for j in range(i+1, N):
            if TFlist[i] in NodesG and TFlist[j] in NodesG:
                Smat[i,j] = Gnx.edges[TFlist[i], TFlist[j]]['weight']
                Smat[j,i] = Smat[i,j]   
                #print(Smat[i,j])
            else:
                #print(TFlist[i], TFlist[j])
                Smat[i,j] = MaxLen
                Smat[j,i] = Smat[i,j]
                
    return Smat

def Extract_Solution(u_output, z_output, group_info, k_input, h_input):
    zsort_h = np.argsort(-z_output.flatten())[0:h_input]
    #print("Selected group index:", zsort_h)
    
    Idt_ = list()
    for ht in zsort_h:
        Idt_.extend(group_info[ht])
    Idt_ = np.array(Idt_)
    #print(Idt_)
        
    u_select = u_output.flatten()[Idt_]
    Idt_u = np.argsort(-u_select.flatten())[0:k_input]
    
    #print(u_select[Idt_u])
    
    final_idt = Idt_[Idt_u]
    
    return final_idt

def Extract_Solution_v2(u_output,  k_input):
        
    u_select = u_output.flatten()
    Idt_u = np.argsort(-u_select.flatten())[0:k_input]
    
    return Idt_u

def parse_region(region):
    """Parse a genomic region in the format 'chr:start-end'."""
    chrom, coords = region.split(":")
    start, end = map(int, coords.split("-"))
    return chrom, start, end

def compute_distance(region1, region2):
    """Compute the distance between two genomic regions."""
    chrom1, start1, end1 = region1
    chrom2, start2, end2 = region2
    
    if chrom1 != chrom2:
        return float("inf")  # Regions on different chromosomes are infinitely far apart
    
    # Calculate distance
    if end1 < start2:
        return start2 - end1  # Region1 is completely before Region2
    elif end2 < start1:
        return start1 - end2  # Region2 is completely before Region1
    else:
        return 0  # Overlapping regions

def find_closest_region(query, regions):
    """Find the closest region to the query region."""
    query_parsed = parse_region(query)
    regions_parsed = [parse_region(r) for r in regions]
    
    closest_region = None
    min_distance = float("inf")
    
    for region in regions_parsed:
        dist = compute_distance(query_parsed, region)
        if dist < min_distance:
            min_distance = dist
            closest_region = region
    
    return f"{closest_region[0]}:{closest_region[1]}-{closest_region[2]}", min_distance

def jaccard_index(arr1, arr2):
    """
    Compute the Jaccard Index between two binary arrays.

    Parameters:
        arr1 (array-like): First binary array.
        arr2 (array-like): Second binary array.

    Returns:
        float: Jaccard Index.
    """
    # Ensure input is a NumPy array
    arr1 = np.array(arr1)
    arr2 = np.array(arr2)
    
    # Calculate intersection and union
    intersection = np.sum((arr1 & arr2) == 1)
    union = np.sum((arr1 | arr2) == 1)
    
    # Handle edge case: if union is 0, return 1.0 (completely similar)
    if union == 0:
        return 1.0
    
    return intersection / union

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
            print("lambda = ", lamb, end=': ')
            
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
        