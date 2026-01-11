%% Baseline Feature Selection Comparison (mRMR, LASSO, RFE, FCBF)
% Author: M.H. Safarpour

clc; clear; close all;

baseDir = 'C:\Users\Administrator\Desktop\Datasets\';
datasets = {'crx', 'australian', 'heart', 'ionospher', 'wpbc', 'wdbc'};
classifiers = {'SVM', 'RF', 'kNN'};

results_dir = 'baseline_comparison';
if ~exist(results_dir, 'dir'), mkdir(results_dir); end

% Number of selected features from your Table 3
simgroup_n_selected = containers.Map(...
    {'crx','australian','heart','ionospher','wpbc','wdbc'}, ...
    {1, 2, 4, 2, 4, 1});

% Preallocate results table
T = table('Size', [numel(datasets)*numel(classifiers)*6, 4], ...
    'VariableTypes', {'cell','cell','cell','double'}, ...
    'VariableNames', {'Dataset','Classifier','Method','F1'});

row = 1;

for d = 1:length(datasets)
    ds = datasets{d};
    fprintf('Processing %s...\n', ds);
    
    % Load data
    X = load(fullfile(baseDir, [ds, 'Sampels.mat'])).X;
    Y = load(fullfile(baseDir, [ds, 'Label.mat'])).X;
    Y = Y(:);
    
    % Normalize to [0,1]
    X = (X - min(X,[],1)) ./ (max(X,[],1) - min(X,[],1) + eps);
    
    % Target number of features
    k_target = simgroup_n_selected(ds);
    
    rng(42);
    cv = cvpartition(Y, 'KFold', 5);
    
    for k = 1:cv.NumTestSets
        tr = training(cv,k); te = test(cv,k);
        X_tr = X(tr,:); X_te = X(te,:);
        Y_tr = Y(tr);   Y_te = Y(te);
        
        % --- 1. Original ---
        for c = 1:length(classifiers)
            F1 = evaluate_classifier(X_tr, X_te, Y_tr, Y_te, classifiers{c});
            T(row, :) = {ds, classifiers{c}, 'Original', F1};
            row = row + 1;
        end
        
        % --- 2. SimGroup-FS ---
        selected_sim = SimGroupFS(X_tr, Y_tr, 'classification', 'cosine', 'spearman', 0.2);
        if length(selected_sim) > k_target
            selected_sim = selected_sim(1:k_target);
        end
        X_tr_sim = X_tr(:, selected_sim);
        X_te_sim = X_te(:, selected_sim);
        for c = 1:length(classifiers)
            F1 = evaluate_classifier(X_tr_sim, X_te_sim, Y_tr, Y_te, classifiers{c});
            T(row, :) = {ds, classifiers{c}, 'SimGroup', F1};
            row = row + 1;
        end
        
        % --- 3. mRMR ---
        try
            [~, scores_mrmr] = fscmrmr(X_tr, Y_tr);
            [~, idx_mrmr] = sort(scores_mrmr, 'descend');
            selected_mrmr = idx_mrmr(1:min(k_target, length(idx_mrmr)));
            X_tr_mrmr = X_tr(:, selected_mrmr);
            X_te_mrmr = X_te(:, selected_mrmr);
            for c = 1:length(classifiers)
                F1 = evaluate_classifier(X_tr_mrmr, X_te_mrmr, Y_tr, Y_te, classifiers{c});
                T(row, :) = {ds, classifiers{c}, 'mRMR', F1};
                row = row + 1;
            end
        catch
            for c = 1:length(classifiers)
                T(row, :) = {ds, classifiers{c}, 'mRMR', NaN};
                row = row + 1;
            end
        end
        
        % --- 4. LASSO ---
        try
            B = lassoglm(X_tr, Y_tr, 'binomial'); % all datasets are binary
            coef = B(:, end);
            if nnz(coef) == 0
                for i = size(B,2):-1:1
                    if nnz(B(:,i)) >= 1
                        coef = B(:,i);
                        break;
                    end
                end
            end
            [~, idx_lasso] = sort(abs(coef), 'descend');
            selected_lasso = idx_lasso(1:min(k_target, length(idx_lasso)));
            X_tr_lasso = X_tr(:, selected_lasso);
            X_te_lasso = X_te(:, selected_lasso);
            for c = 1:length(classifiers)
                F1 = evaluate_classifier(X_tr_lasso, X_te_lasso, Y_tr, Y_te, classifiers{c});
                T(row, :) = {ds, classifiers{c}, 'LASSO', F1};
                row = row + 1;
            end
        catch
            for c = 1:length(classifiers)
                T(row, :) = {ds, classifiers{c}, 'LASSO', NaN};
                row = row + 1;
            end
        end
        
        % --- 5. RFE ---
        try
            fun = @(Xtrain, ytrain, Xtest, ytest) ...
                mean(~strcmp(predict(fitcsvm(Xtrain, ytrain, 'KernelFunction', 'linear'), Xtest), ytest));
            selected_rfe = sequentialfs(fun, X_tr, Y_tr, 'cv', cv, 'NumFeatures', k_target);
            X_tr_rfe = X_tr(:, selected_rfe);
            X_te_rfe = X_te(:, selected_rfe);
            for c = 1:length(classifiers)
                F1 = evaluate_classifier(X_tr_rfe, X_te_rfe, Y_tr, Y_te, classifiers{c});
                T(row, :) = {ds, classifiers{c}, 'RFE', F1};
                row = row + 1;
            end
        catch
            for c = 1:length(classifiers)
                T(row, :) = {ds, classifiers{c}, 'RFE', NaN};
                row = row + 1;
            end
        end
        
        % --- 6. FCBF ---
        try
            rel = abs(corr(X_tr, Y_tr));
            red = abs(corr(X_tr));
            selected_fcbf = [];
            [~, idx_rel] = sort(rel, 'descend');
            for i = 1:length(idx_rel)
                feat = idx_rel(i);
                redundant = false;
                for j = 1:length(selected_fcbf)
                    if red(feat, selected_fcbf(j)) > rel(feat)
                        redundant = true;
                        break;
                    end
                end
                if ~redundant
                    selected_fcbf(end+1) = feat;
                end
                if length(selected_fcbf) >= k_target
                    break;
                end
            end
            if length(selected_fcbf) < k_target
                remaining = setdiff(1:size(X,2), selected_fcbf);
                if ~isempty(remaining)
                    [~, idx_pad] = sort(rel(remaining), 'descend');
                    n_pad = min(k_target - length(selected_fcbf), length(remaining));
                    selected_fcbf = [selected_fcbf, remaining(idx_pad(1:n_pad))];
                end
            end
            X_tr_fcbf = X_tr(:, selected_fcbf);
            X_te_fcbf = X_te(:, selected_fcbf);
            for c = 1:length(classifiers)
                F1 = evaluate_classifier(X_tr_fcbf, X_te_fcbf, Y_tr, Y_te, classifiers{c});
                T(row, :) = {ds, classifiers{c}, 'FCBF', F1};
                row = row + 1;
            end
        catch
            for c = 1:length(classifiers)
                T(row, :) = {ds, classifiers{c}, 'FCBF', NaN};
                row = row + 1;
            end
        end
    end
end

% Save results
writetable(T, fullfile(results_dir, 'baseline_results.csv'));
fprintf('✅ Baseline comparison completed.\n');
fprintf('Results saved in: %s\n', results_dir);

%% Helper function
function F1 = evaluate_classifier(X_tr, X_te, Y_tr, Y_te, clf_name)
    switch clf_name
        case 'SVM'
            mdl = fitcsvm(X_tr, Y_tr, 'KernelFunction', 'rbf', 'Standardize', false);
            Y_pred = predict(mdl, X_te);
        case 'RF'
            mdl = TreeBagger(100, X_tr, Y_tr, 'Method', 'classification');
            [~, scores] = predict(mdl, X_te);
            [~, Y_pred] = max(scores, [], 2);
        case 'kNN'
            mdl = fitcknn(X_tr, Y_tr, 'NumNeighbors', 5);
            Y_pred = predict(mdl, X_te);
    end
    
    C = confusionmat(Y_te, Y_pred);
    if size(C,1) == 2
        prec = C(2,2) / (C(1,2) + C(2,2) + eps);
        rec = C(2,2) / (C(2,1) + C(2,2) + eps);
    else
        precisions = zeros(size(C,1),1);
        recalls = zeros(size(C,1),1);
        for i = 1:size(C,1)
            precisions(i) = C(i,i) / (sum(C(:,i)) + eps);
            recalls(i) = C(i,i) / (sum(C(i,:)) + eps);
        end
        prec = mean(precisions);
        rec = mean(recalls);
    end
    F1 = 2 * prec * rec / (prec + rec + eps);
end