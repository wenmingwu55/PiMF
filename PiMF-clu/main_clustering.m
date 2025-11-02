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

%% ORL dataset
% load('MSRC.mat')%Loading data
% Data = X;
% Label = Y;
% m = length(Data);
% n = size(Data{1},2);
% %% Data preprocessing
% xW = zeros(n,n);
% k = max(Label);
% for l = 1:m
% V = double(Data{l});
% % [s,t] = find(sum(V')==0);
% % V(t,:) = [];
% for i=1:size(V,2)
%     temp=V(:,i);
%     temp=(temp-min(temp))/(max(temp)-min(temp)+eps);
%     V(:,i)=temp;
% end
%     [XB,XF] = snmf(V+eps,2*k,100);
%     options = [];
%     option.Metric = 'Cosine';
%     options.NeighborMode = 'KNN';%KNN
%     options.k =5;%5 nearest neighbors
%     options.WeightMode = 'Cosine';%Weights are 0 or 1, it can eplace with 'HeatKernel', 'Euclidean' 
%     W{l} = constructW(XF',options);
%     xW = xW+full(W{l});
% end  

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


