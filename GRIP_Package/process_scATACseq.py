import pandas as pd
import subprocess
import os
from scipy.io import mmread
import gzip
from datetime import datetime
import anndata as ad
from copy import deepcopy
import numpy as np
import itertools
import scanpy as sc
import muon as mu
import re
from Bio import SeqIO
import json
import os
import sys
from pathlib import Path

curpath=Path.cwd()
parent_path = curpath.parent
confpath=parent_path / 'config.json'
with open(confpath) as json_data_file:
    data = json.load(json_data_file)
print(data,flush=True)
print(data[0]['FIMO_Path'],flush=True)

sys.path.insert(1, data[0]['FIMO_Path'])

def Create_ATAC_OpenRegions_DF(ATAC_DF):
    # Get open region list
    OpReg = ATAC_DF.index.tolist()
    
    split_data = [[s] + re.split('[:\-]', s) for s in OpReg]
    
    # create pandas dataframe
    df = pd.DataFrame(split_data, columns=["ATAC_ID", "chromosome", "start", "end"])
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
        
    return df

def Create_Gene_Interval_DF(RNA_DF):
    # get gene interval
    Gene_Int = RNA_DF['interval'].tolist()
    
    # get gene symbol
    Gene_Sym = RNA_DF.index.tolist()
    
    split_data = [[t] + re.split('[:\-]', s) for t, s in zip(Gene_Sym, Gene_Int)]
    
     # create pandas dataframe
    df = pd.DataFrame(split_data, columns=["Gene", "chromosome", "start", "end"]).dropna()
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
    
    return df

def Overlap_Regions(GeneInt_DF_Row, OpenReg_DF, Range):
    # Gene interval
    gene_chr = GeneInt_DF_Row['chromosome'] # this is a string example: "chr1"
    gene_start = int(GeneInt_DF_Row['start'])
    gene_end = int(GeneInt_DF_Row['end'])

    # Open chromatin regions (OCRs) as a DataFrame
    ocr_df = OpenReg_DF

    # Compute search range
    upstream_start = gene_start - Range
    upstream_end = gene_start
    downstream_start = gene_end
    downstream_end = gene_end + Range

    # Filter OCRs within the range
    filtered_ocr = ocr_df[
        (ocr_df["chromosome"] == gene_chr) &
        (
        ((ocr_df["start"] >= upstream_start) & (ocr_df["start"] <= downstream_end)) |
        ((ocr_df["end"] >= upstream_start) & (ocr_df["end"] <= downstream_end))
        )
    ]
    
    # combine all open regions
    Comb_OpenReg = filtered_ocr['ATAC_ID'].tolist()

    return Comb_OpenReg

def Overlap_Regions_PCHiC(GeneInt_DF_Row, OpenReg_DF, Range):
    # Gene interval
    gene_chr = GeneInt_DF_Row['oeChr'] # this is a string example: "chr1"
    gene_start = int(GeneInt_DF_Row['oeStart'])
    gene_end = int(GeneInt_DF_Row['oeEnd'])

    # Open chromatin regions (OCRs) as a DataFrame
    ocr_df = OpenReg_DF

    # Compute search range
    upstream_start = gene_start - Range
    upstream_end = gene_start
    downstream_start = gene_end
    downstream_end = gene_end + Range

    # Filter OCRs within the range
    filtered_ocr = ocr_df[
        (ocr_df["chromosome"] == gene_chr) &
        (
        ((ocr_df["start"] >= upstream_start) & (ocr_df["start"] <= downstream_end)) |
        ((ocr_df["end"] >= upstream_start) & (ocr_df["end"] <= downstream_end))
        )
    ]
    
    # combine all open regions
    Comb_OpenReg = filtered_ocr['ATAC_ID'].tolist()

    return Comb_OpenReg

def Identify_OPReg_Around_Gene(OPReg_DF, GeneInt_DF, Range = 250000):
    
    # New Column Name
    Name = "OpenRegion_Within_"+str(Range)
    
    GeneInt_DF[Name] = GeneInt_DF.apply(Overlap_Regions, axis=1, OpenReg_DF = OPReg_DF, Range = Range)
    
    return GeneInt_DF
    
def OpenRegion_To_FASTA(OpReg_DF, Ref_Genome, OP_Bedfile, output_fasta):
    df = OpReg_DF.reindex(columns=["chromosome", "start", "end", "ATAC_ID"])
    df.to_csv(OP_Bedfile, index=False, sep='\t', header=False)
    
    subprocess.run(['bedtools', 'getfasta', '-fi', Ref_Genome, '-bed', OP_Bedfile, '-fo', output_fasta])
    
def Convert_FASTA_To_Uppercase(input_fasta, output_fasta):
    with open(output_fasta, 'w') as output_file:
        for record in SeqIO.parse(input_fasta, "fasta"):
            record.seq = record.seq.upper()
            SeqIO.write(record, output_file, "fasta")
            
            

def Motif_Matching_FIMO(TF_Motif_File, OpenRegion_Fasta_File, OutputDir):
    #os.environ['PATH'] += f":/Users/yijwang-admin/meme/bin:/Users/yijwang-admin/libexec/meme-5.5.7"
    os.makedirs(OutputDir, exist_ok=True)
    subprocess.run(['fimo', '--verbosity', '0', '--oc', OutputDir, TF_Motif_File, OpenRegion_Fasta_File])

def save_bed(df, output_path):
    df.to_csv(output_path, sep='\t', index=False, header=False)

def run_bedtools_intersect(bed_a, bed_b, output_bed, params=['-wao']):
    with open(output_bed, 'w') as output_file:
        subprocess.run(['bedtools', 'intersect', '-a', bed_a, '-b', bed_b] + params, stdout=output_file)
        
def TF_Matching_CISBP(TF_Motif_CIS_BP_OutDir, OpenRegion_DF, Qvalue_threshold=0.05):
    # OpenRegion_DF reorder
    OpenRegion_DF = OpenRegion_DF[['chromosome', 'start', 'end', 'ATAC_ID']]
    
    # read in motif matching result
    Fname = TF_Motif_CIS_BP_OutDir + '/fimo.tsv'
    TF_Matching_DF = pd.read_csv(Fname, sep = '\t').dropna() 
    
    # 
    TF_Matching_DF['start'] = TF_Matching_DF['start'].astype(int)
    TF_Matching_DF['stop'] = TF_Matching_DF['stop'].astype(int)
    
    # fetch part of the motif matching results
    TF_Matching_DF_Simple = TF_Matching_DF[['motif_alt_id', 'sequence_name', 'start', 'stop', 'p-value', 'q-value']]
    TF_Matching_DF_Simple_Filtered = TF_Matching_DF_Simple[TF_Matching_DF_Simple['q-value']<=Qvalue_threshold]
    
    # rename columns and prepare for bed file
    TF_Matching_DF_Simple_Filtered = TF_Matching_DF_Simple_Filtered.rename(columns={'motif_alt_id': "TF", "sequence_name": "chromosome", "stop": "end"})
    TF_Matching_DF_Simple_Filtered_bed = TF_Matching_DF_Simple_Filtered[["chromosome", "start","end"]]
    
    # save bed files to use bed tools
    save_bed(TF_Matching_DF_Simple_Filtered_bed, "TF_Matching_CISDB_Result.bed")
    save_bed(OpenRegion_DF, "scATAC-seq_OpenRegions.bed")
    run_bedtools_intersect("TF_Matching_CISDB_Result.bed", "scATAC-seq_OpenRegions.bed", "TF_Matching_CISDB_scATAC_OpenRegion.bed")
    
    # read in bed result
    CISDB_scATAC_OpenReg_DF = pd.read_csv("TF_Matching_CISDB_scATAC_OpenRegion.bed", sep = '\t', header=None)
    CISDB_scATAC_OpenReg_DF_Simple = CISDB_scATAC_OpenReg_DF[[0, 1, 2, 6]]
    CISDB_scATAC_OpenReg_DF_Simple.rename(columns={0: 'chromosome', 1: 'start', 2: 'end', 6: 'ATAC_seq_OpenReg'}, inplace=True)
    
    # Merge based on open regions in scATAC-seq
    TF_Match_CISBP_DF = pd.merge(TF_Matching_DF_Simple_Filtered, CISDB_scATAC_OpenReg_DF_Simple, on=['chromosome', 'start', 'end'], how='inner')
    
    return TF_Match_CISBP_DF

def TF_Matching_HOCOMOCO(TF_Motif_HOCOMOCO_OutDir, OpenRegion_DF, Qvalue_threshold=0.05):
    # OpenRegion_DF reorder
    OpenRegion_DF = OpenRegion_DF[['chromosome', 'start', 'end', 'ATAC_ID']]
    
    # read in motif matching result
    Fname = TF_Motif_HOCOMOCO_OutDir + '/fimo.tsv'
    TF_Matching_DF = pd.read_csv(Fname, sep = '\t') 
    
    # 
    TF_Matching_DF['motif_alt_id'] = TF_Matching_DF['motif_id'].str.split("_").str[0]
    TF_Matching_DF = TF_Matching_DF.dropna()
    
    # 
    TF_Matching_DF['start'] = TF_Matching_DF['start'].astype(int)
    TF_Matching_DF['stop'] = TF_Matching_DF['stop'].astype(int)
     
    
    # fetch part of the motif matching results
    TF_Matching_DF_Simple = TF_Matching_DF[['motif_alt_id', 'sequence_name', 'start', 'stop', 'p-value', 'q-value']]
    TF_Matching_DF_Simple_Filtered = TF_Matching_DF_Simple[TF_Matching_DF_Simple['q-value']<=Qvalue_threshold]
    
    # rename columns and prepare for bed file
    TF_Matching_DF_Simple_Filtered = TF_Matching_DF_Simple_Filtered.rename(columns={'motif_alt_id': "TF", "sequence_name": "chromosome", "stop": "end"})
    TF_Matching_DF_Simple_Filtered_bed = TF_Matching_DF_Simple_Filtered[["chromosome", "start","end"]]
    #print(TF_Matching_DF_Simple_Filtered_bed)
    
    # save bed files to use bed tools
    save_bed(TF_Matching_DF_Simple_Filtered_bed, "TF_Matching_HOCOMOCO_Result.bed")
    save_bed(OpenRegion_DF, "scATAC-seq_OpenRegions.bed")
    run_bedtools_intersect("TF_Matching_HOCOMOCO_Result.bed", "scATAC-seq_OpenRegions.bed", "TF_Matching_HOCOMOCO_scATAC_OpenRegion.bed")
    
    # read in bed result
    HOCOMOCO_scATAC_OpenReg_DF = pd.read_csv("TF_Matching_HOCOMOCO_scATAC_OpenRegion.bed", sep = '\t', header=None)
    HOCOMOCO_scATAC_OpenReg_DF_Simple = HOCOMOCO_scATAC_OpenReg_DF[[0, 1, 2, 6]]
    HOCOMOCO_scATAC_OpenReg_DF_Simple.rename(columns={0: 'chromosome', 1: 'start', 2: 'end', 6: 'ATAC_seq_OpenReg'}, inplace=True)
    
    # Merge based on open regions in scATAC-seq
    TF_Match_HOCOMOCO_DF = pd.merge(TF_Matching_DF_Simple_Filtered, HOCOMOCO_scATAC_OpenReg_DF_Simple, on=['chromosome', 'start', 'end'], how='inner')
    
    return TF_Match_HOCOMOCO_DF

def TF_Matching_JASPAR(TF_Motif_JASPAR_OutDir, OpenRegion_DF, Qvalue_threshold=0.05):
    # OpenRegion_DF reorder
    OpenRegion_DF = OpenRegion_DF[['chromosome', 'start', 'end', 'ATAC_ID']]
    
    # read in motif matching result
    Fname = TF_Motif_JASPAR_OutDir + '/fimo.tsv'
    TF_Matching_DF = pd.read_csv(Fname, sep = '\t') 
    
    # 
    TF_Matching_DF['motif_alt_id'] = TF_Matching_DF['motif_alt_id'].str.split(".").str[-1]
    TF_Matching_DF = TF_Matching_DF.dropna()
    
    # 
    TF_Matching_DF['start'] = TF_Matching_DF['start'].astype(int)
    TF_Matching_DF['stop'] = TF_Matching_DF['stop'].astype(int)
     
    
    # fetch part of the motif matching results
    TF_Matching_DF_Simple = TF_Matching_DF[['motif_alt_id', 'sequence_name', 'start', 'stop', 'p-value', 'q-value']]
    TF_Matching_DF_Simple_Filtered = TF_Matching_DF_Simple[TF_Matching_DF_Simple['q-value']<=Qvalue_threshold]
    
    # rename columns and prepare for bed file
    TF_Matching_DF_Simple_Filtered = TF_Matching_DF_Simple_Filtered.rename(columns={'motif_alt_id': "TF", "sequence_name": "chromosome", "stop": "end"})
    TF_Matching_DF_Simple_Filtered_bed = TF_Matching_DF_Simple_Filtered[["chromosome", "start","end"]]
    #print(TF_Matching_DF_Simple_Filtered_bed)
    
    # save bed files to use bed tools
    save_bed(TF_Matching_DF_Simple_Filtered_bed, "TF_Matching_JASPAR_Result.bed")
    save_bed(OpenRegion_DF, "scATAC-seq_OpenRegions.bed")
    run_bedtools_intersect("TF_Matching_JASPAR_Result.bed", "scATAC-seq_OpenRegions.bed", "TF_Matching_JASPAR_scATAC_OpenRegion.bed")
    
    # read in bed result
    JASPAR_scATAC_OpenReg_DF = pd.read_csv("TF_Matching_JASPAR_scATAC_OpenRegion.bed", sep = '\t', header=None)
    JASPAR_scATAC_OpenReg_DF_Simple = JASPAR_scATAC_OpenReg_DF[[0, 1, 2, 6]]
    JASPAR_scATAC_OpenReg_DF_Simple.rename(columns={0: 'chromosome', 1: 'start', 2: 'end', 6: 'ATAC_seq_OpenReg'}, inplace=True)
    
    # Merge based on open regions in scATAC-seq
    TF_Match_JASPAR_DF = pd.merge(TF_Matching_DF_Simple_Filtered, JASPAR_scATAC_OpenReg_DF_Simple, on=['chromosome', 'start', 'end'], how='inner')
    
    return TF_Match_JASPAR_DF


def Get_TFs_for_TG(TG, OpenRegions_Around_TG_DF, TFs_Binding_OpenRegions_DF, Pvalue):
    # get all the open regions around the target gene (TG)
    open_regions = OpenRegions_Around_TG_DF.loc[OpenRegions_Around_TG_DF["Gene"] == TG]["OpenRegion_Within_250000"].tolist()[0]
    print(open_regions)
    
    # get all TFs bind to a list of open regions
    TF_Candidates = list()
    for op_reg in open_regions:
        filtered_tfs = TFs_Binding_OpenRegions_DF[(TFs_Binding_OpenRegions_DF["ATAC_seq_OpenReg"] == op_reg) & (TFs_Binding_OpenRegions_DF["p-value"] < Pvalue)]["TF"].tolist()
        TF_Candidates.extend(list(set(filtered_tfs)))

    TF_Candidates = list(set(TF_Candidates))
    
    return TF_Candidates