function  [B,F]=PiMF_classification(xX,xX_label,xY, xY_label,k,lambda1,lambda2)
%输入参数：
%         xX——training dataste, d*n1 data, d is the number of features, n1 is the number of
%         training samples
%         xX_label——training label
%         xY——testing dataste, d*n2 data, n2 is the number of
%         testing samples
%         xY_label——testing label
%         k—— the number of dimensionality reduction
%         lambda1,lambda1,gamma——parameters；
%         maxIter——Maximum number of iterations；

%输出参数：
%         B—— Basis matrix
%         F  —— Feature matrix
    train = xX;
    test = xY;
    train_label = xX_label;
    test_label = xY_label;
    X = [train,test];%%Merge the training data and test data into the input data X
    [m,n]=size(X);
    %% ------Setting and Initialization-----------
	[U,V,D]=svds(X,k);%%B and F are initialized using SVD
    B=abs(U*sqrt(V));
    F=abs(sqrt(V)*D')';
    % Construction of the nearest neighbor relationship
    [Z] = sr(F');
    [bB,fF] = snmf(Z,k,100);
    fF = fF';
    %% Laplacian operator
    L=zeros(n,n);
    for i = 1:n
        L(i,i) = -2;
        if i == 1
            L(i,i+1)=1;
        else if i == n
                L(i,i-1)=1;
            else L(i,i-1)=1;L(i,i+1)=1;
            end
        end
    end
	I = eye(n,n);
    ki = ones(size(F,2),1);
    maxIter = 200;  
    tol1=1e-2;tol2=1e-100;
    
    iter = 0; 
    converged = 0;
    %% ====Optimization====
while ~converged  && iter < maxIter   
    iter = iter + 1;
    %%%%%%%%%-----------Optimization:B-----------
     B = B.*((X*F)./(B*F'*F+eps));
     B =max(B,0);
     %%%%%%%%%-----------Optimization:F-----------
         % Construction of the nearest neighbor relationship
     lll = 1:size(train,2);
    for i=1:size(train,2)
        Z(i,i)=0;
        z = Z(i,1:size(train,2));
        [s,t] = sort(abs(z),'descend');
        lt1 = train_label(i);
        [s1,t1] = find(train_label(t)'==lt1);
         A(i,:) = mean(fF(t(t1(1:2)),:),1);
    end
    for i = size(train,2)+1:n
        Z(i,i)=0;
        z = Z(i,:);
        [s,t] = sort(abs(z),'descend');
         A(i,:) = mean(fF(t(1:2),:),1);
    end
    ffF=[];
    for i = 1:length(ki)
        ffF(:,i) = (L-I*ki(i))^2*F(:,i);
    end
    F = F.*((X'*B+lambda2*A)./(F*B'*B+lambda1*ffF+lambda2*F));
    F =max(F,0);
    delta = 1e-3;
    %%%%%%%%%-----------Optimization:ki^{2}_K-----------
     for j=1:length(ki)
         ki(j) = ki(j)-delta*lambda1*(-F(:,j)'*L*F(:,j)+ki(j)*F(:,j)'*F(:,j));
         ki(j) = abs(ki(j));
     end

    for i = 1:length(ki)
        ff(:,i) = norm(L*F(:,i)-ki(i)*F(:,i),'fro');
    end
    errorr(iter) = norm(X-B*F','fro')+sum(ff);
    if errorr(iter) < tol1
        converged = 1;
    end  

end

end
