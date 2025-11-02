Title: Physics-Informed Matrix Factorization Operator

This is an example of Physics-Informed Matrix Factorization (PiMF) being used for classification and clustering tasks respectively in the "Experimental Validation" section of this paper. PiMF is written in the MATLAB programming language. To use, please download the PiMF folder and follow the instructions provided in the README.doc. 

PiMF for clustering 

Files:

PiMF_clustering. m - The main function.

main_clustering. m - Running the file, providing examples to show how to run the code on the BBC and MSRC datasets.

BBC.mat and MSRC.mat - Datasets.

snmf.m - The code of NMF is used for data preprocessing.

soft.m - The soft threshold operator is used to solve the l1-norm.

constructW.m - Compute adjacent matrix W.

ClusteringMeasure_new.m - Evaluation metrics  of clustering results: Accuracy and NMI

Example:
Follow the steps below to run "main_clustering.m"（also contained in the " main_clustering.  m" file）.   Here use BBC dataset as an example.

clear all;
clc;
%% BBC dataset
load('BBC.mat')
Data = data;
Label = truelabel{1};
m = length(Data);
n = size(Data{1},2);
%% Data preprocessing
xW = zeros(n,n);
k = max(Label);
 
for l = 1:m
 
    V = double(Data{l});
    [s,t] = find(sum(V')==0);
    V(t,:) = [];
 
for i=1:size(V,2)
    temp=V(:,i);
    temp=(temp-min(temp))/(max(temp)-min(temp)+eps);
    V(:,i)=temp;
end
 
    [XB,XF] = snmf(V+eps,2*k,100);
    options = [];
    option.Metric = 'Cosine';
    options.NeighborMode = 'KNN';%KNN
    options.k =5;%5 nearest neighbors
    options.WeightMode = 'Cosine';%Weights are 0 or 1, it can eplace with 'HeatKernel', 'Euclidean' 
    W{l} = constructW(XF',options);
    xW = xW+full(W{l});
 
end  
A = xW/m;
 
%% running PiMF-clu
lambda1 = 5; lambda2 =  0.1; gamma = 1;
[B,F]=PiMF_clustering(A,k,lambda1,lambda2,gamma);
% PiMF-clu divides the clusters by assigning the maximum coefficient of F.
for e=1:size(F,1)
        v=F(e,:);
        ma=max(v);
        [s,t]=find(v==ma);
        prel(e)=t(1);
 end
result = ClusteringMeasure_new(Label,prel)% Evaluation metrics: Accuracy and NMI
 
 

PiMF for classification

Files:

PiMF_classification. m - The main function.

main_classification. m - Running the file, providing examples to show how to run the code on the ORL image dataset.

ORLdata.mat - Dataset.

snmf.m - The code of NMF is used for data preprocessing.

sr.m - Construction of the nearest neighbor relationship.

classify_SRC.m - The feature F obtained by PiMF-cla is classified using the sparse representation-based classification(SRC).

l1_ls.m - The calling function of SRC.

Run the file "main_clustering" to obtain the results of PiMF for classification (taking the ORL dataset as an example)
