function  [B,F]=PiMF_clustering(X,k,lambda1,lambda2,gamma)
%输入参数：
%         X——d*n data, d is the number of features, n is the number of
%         samples
%         k—— the number of dimensionality reduction
%         lambda1,lambda1,gamma——parameters；
%         maxIter——Maximum number of iterations；
%输出参数：
%         B—— Basis matrix
%         F  —— Feature matrix

    %% ------Setting and Initialization-----------
    [m,n]=size(X);
    [B,F] = snmf(X,k,100);%%B and F are initialized using NMF
    F = F';
    w = zeros(k,1);
    b = w;
    t = zeros(k,1);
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
    ki = ones(k,1);
    maxIter = 200;  
    tol1=1e-2;tol2=1e-100;
    delta = 1.618;
    eta = 1e-3;%Step size of gradient descent
    iter = 0; 
    converged = 0;
    [y,~]=kmeans(F,k,'Replicates',10);%pseudo-label

%% ====Optimization====
    while ~converged  && iter < maxIter   
    iter = iter + 1;
    %%%%%%%%%-----------Optimization:B-----------
     B = B.*((X*F)./(B*F'*F+eps));
     B = max(B,0);

     %%%%%%%%%-----------Optimization:F-----------
     fF=[];
    for i = 1:k
        fF(:,i) = (L-I*ki(i))^2*F(:,i);
    end
     F = F-eta*(-X'*B+F*B'*B+lambda1*fF+lambda2*F*w*w'-lambda2*y*w');
     F = max(F,0);
     
     %%%%%%%%%-----------Optimization:w-----------
    w = w-eta*(-lambda2*F'*y+lambda2*F'*F*w+delta*w-delta*b+t);
    b = soft(w+t/delta,gamma/delta);
    t = t+delta*(w-b);
%%%%%%%%%-----------Optimization:ki^{2}_K-----------
     for j=1:k
         ki(j) = ki(j)-eta*(-F(:,j)'*L*F(:,j)+ki(j)*F(:,j)'*F(:,j));
         ki(j) = max(ki(j),0);
     end
    for i = 1:k
        ff(:,i) = norm(L*F(:,i)-ki(i)^2*F(:,i),'fro');
    end
    temp1 = norm(X-B*F','fro')+sum(ff)+norm(y-F*w,'fro');
    if temp1 < tol1
        converged = 1;
    end  
    % disp([' 迭代次数 ' num2str(iter) ' temp1 '  num2str(temp1) ]);
%         [clusternum, laKMM] = struG2la(W);
   errorr(iter) = temp1;

end

end