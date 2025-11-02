function [AA] = sr(X)

%% ----------- \|X-XAA\|_{F}^{2}+kappa\|\|_{F}^{2} -------------------
Dic = X;
kappa=1000;
    B=Dic;
   AA = inv(B'*B+kappa*eye(size(B,2)))*B'* B;%CRC中求解系数矩阵 

end