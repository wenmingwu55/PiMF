clear all;
clc;
load('ORLdata.mat')% Loading data

X=features; 

%%  Normalization
for i=1:size(X,2)
    temp=X(:,i);
    temp=(temp-min(temp))/(max(temp)-min(temp));
    X(:,i)=temp;
end
k = 500;%The dimension of matrix factorization for dimension reduction
lambda1 = 1; lambda2 = 50;
% regularization parameters.lambda1 and lambda2 control the weight of data 
% reconstruction loss of mathematical decomposition and physics-informed energy objective functions, respectively.

%% Ten-fold cross-verification
gt = Label;
indices = crossvalind('Kfold',gt,10);
Accuracy=[];
Err=[];
Prelabel=[];
%%The i-th fold is used for testing, and the rest for training
for i = 1:10
    test = (indices == i); train = ~test;
    xX_label = gt( train)';%Train labels
    xY_label = gt(test)';%Test labels
    xX = X(:,train);%Train data
    xY = X(:,test);%Test data
    tic
    [B,F]=PiMF_classification(xX,xX_label,xY, xY_label,k,lambda1,lambda2);%Runing PiMF-cla
    time =toc
    %The feature F obtained by PiMF-cla is classified using the sparse
    %representation-based classification(SRC)
    tr = F(1:size(xX,2),:)';
    te = F(size(xX,2)+1:size(X,2),:)';
    lambda = 1e-2;
    [pre_label{i}, accuracy(i)] = classify_SRC(tr, xX_label, te, xY_label, lambda);
end 
%% The average accuracy and standard deviation of ten-fold cross-validation
    acc_mean = mean(accuracy)
    acc_std = std(accuracy)
    