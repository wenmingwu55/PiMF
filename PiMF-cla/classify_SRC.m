function [pre_label, accuracy,err] = classify_SRC(Y, Y_label, X, X_label, lambda)
% ²Î¿¼ÎÄÏ×"Robust Face Recognition via Sparse Representation---TPAMI(2009)"

%% step 1
train_data = Y;
train_label = Y_label;
test_data = X;
test_label = X_label(:);
Dic = train_data;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% step 2 ºÍ step 3
flag = sqrt(sum(Dic.^2,1));
Dic = Dic./repmat(flag,size(Dic,1),1); % Dictionary atomic normalization
class_num = max(train_label);
train_num = size(train_data, 2);
test_num = size(test_data, 2);
A = zeros(train_num, test_num);
% ---------- Solve A using the l1_ls algorithm --------------
maxIteration = 200; % Maximum number of iterations
tolerance = 1e-6; % Error
for i = 1:test_num
    xi = test_data(:, i);
  [A(:, i), ~] = l1_ls(Dic, xi, lambda);
end
err = zeros(class_num, size(X, 2));
for i = 1:class_num       
    index = find(train_label == i); 
    Dic_i = Dic(:, index);
    A_i =A(index, :);
    app_X = Dic_i * A_i;
    err(i,:) = sum((test_data - app_X).^2, 1); % The error when approximating with the i-th dictionary
end

% --------------------------
[~, pre_label] = min(err, [], 1);

pre_label = pre_label(:);
count = sum(pre_label == test_label);
accuracy = count/test_num;
