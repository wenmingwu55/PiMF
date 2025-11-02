function [W,H,A] = snmf(V,k,maxiter)
	[U,vV,D]=svds(V,k);
	[~,n]=size(V);
    %normalization on it 
    W=abs(U*sqrt(vV));
    H=abs(sqrt(vV)*D');
   error=[];
for iter=1:maxiter
    
    W=W.*((V*H')./(W*H*H')+eps);
    H=H.*((W'*V)./(W'*W*H)+eps);
    % for i=1:size(H,2)
    %     temp=H(:,i);
    %     temp=(temp-min(temp))/(max(temp)-min(temp));%归一化原始矩阵V
    %     H(:,i)=temp;
    % end
   
%   for i=1:n
%     H(:,i)= H(:,i)./sum(H(:,i));
% %     H(:,i)=mapminmax(H(:,i), 0, 1);
%   end
%  W=mapminmax(W, 0, 1);
%  H=mapminmax(H, 0, 1);

% H=H./sum(sum(H));
% W=max(W,0);
% H=max(H,0); %将负数赋为0
% error(iter)=norm(V-W*H,'fro');
end
W;
H;
