%% Sensitivity Analysis for SimGroup-FS (Corrected & Complete + Plots)
% Author: Mohammad Hossein Safarpour
% (epsilon sensitivity)

clc; clear; close all;

% ------------------- Settings -------------------
baseDir = 'C:\Users\Administrator\Desktop\Datasets\';
datasets = {'crx', 'australian', 'heart', 'ionospher', 'wpbc', 'wdbc'};
epsilons = 0.05:0.05:0.5;  % As suggested by reviewers
classifiers = {'SVM', 'RF', 'kNN'};

results_dir = 'sensitivity_results';
if ~exist(results_dir, 'dir'), mkdir(results_dir); end

% ------------------- Main Loop -------------------
for d_idx = 1:length(datasets)
    dataset = datasets{d_idx};
    fprintf('Running sensitivity analysis for: %s\n', dataset);
    
    % Load data (exactly as per your pattern)
    X_file = fullfile(baseDir, [dataset, 'Sampels.mat']);  % Note spelling: "Sampels"
    y_file = fullfile(baseDir, [dataset, 'Label.mat']);
    
    if ~isfile(X_file) || ~isfile(y_file)
        warning('Data files missing for %s. Skipping.', dataset);
        continue;
    end
    
    X = load(X_file).X;
    Y = load(y_file).X;
    Y = Y(:);
    
    % Normalize features to [0,1]
    X = (X - min(X, [], 1)) ./ (max(X, [], 1) - min(X, [], 1) + eps);
    
    % Preallocate
    n_eps = length(epsilons);
    n_clf = length(classifiers);
    n_selected_mean = zeros(n_eps, 1);
    n_selected_std = zeros(n_eps, 1);
    F1_mean = zeros(n_eps, n_clf);
    F1_std = zeros(n_eps, n_clf);
    
    rng(42); % Reproducibility
    cv = cvpartition(Y, 'KFold', 5);
    
    for e_idx = 1:n_eps
        eps_val = epsilons(e_idx);
        n_sel_folds = [];
        F1_folds = cell(n_clf, 1);
        for c = 1:n_clf, F1_folds{c} = []; end
        
        for k = 1:cv.NumTestSets
            tr = training(cv, k);
            te = test(cv, k);
            X_tr = X(tr, :); X_te = X(te, :);
            Y_tr = Y(tr);   Y_te = Y(te);
            
            % ✅ CORRECT CALL TO SimGroupFS
            selected = SimGroupFS(X_tr, Y_tr, 'classification', 'cosine', 'spearman', eps_val);
            if isempty(selected), selected = 1:size(X,2); end
            
            n_sel_folds(end+1) = length(selected);
            X_tr_sel = X_tr(:, selected);
            X_te_sel = X_te(:, selected);
            
            % Classifiers
            for c = 1:n_clf
                switch classifiers{c}
                    case 'SVM'
                        mdl = fitcsvm(X_tr_sel, Y_tr, 'KernelFunction', 'rbf', ...
                            'Standardize', false, 'ClassNames', unique(Y));
                        Y_pred = predict(mdl, X_te_sel);
                    case 'RF'
                        mdl = TreeBagger(100, X_tr_sel, Y_tr, 'Method', 'classification');
                        [~, scores] = predict(mdl, X_te_sel);
                        [~, Y_pred] = max(scores, [], 2);
                    case 'kNN'
                        mdl = fitcknn(X_tr_sel, Y_tr, 'NumNeighbors', 5);
                        Y_pred = predict(mdl, X_te_sel);
                end
                
                F1 = computeF1(Y_te, Y_pred);
                F1_folds{c}(end+1) = F1;
            end
        end
        
        n_selected_mean(e_idx) = mean(n_sel_folds);
        n_selected_std(e_idx) = std(n_sel_folds);
        for c = 1:n_clf
            F1_mean(e_idx, c) = mean(F1_folds{c});
            F1_std(e_idx, c) = std(F1_folds{c});
        end
    end
    
    % Save CSV for this dataset
    T = table(epsilons', n_selected_mean, n_selected_std, ...
        F1_mean(:,1), F1_std(:,1), ...
        F1_mean(:,2), F1_std(:,2), ...
        F1_mean(:,3), F1_std(:,3), ...
        'VariableNames', {'epsilon', 'n_selected_mean', 'n_selected_std', ...
        'SVM_F1_mean', 'SVM_F1_std', ...
        'RF_F1_mean', 'RF_F1_std', ...
        'kNN_F1_mean', 'kNN_F1_std'});
    
    writetable(T, fullfile(results_dir, [dataset, '_sensitivity.csv']));
end

save(fullfile(results_dir, 'all_sensitivity_results.mat'), 'datasets', 'epsilons');

fprintf('\n✅ Sensitivity analysis completed successfully.\n');
fprintf('Results saved in folder: %s\n', results_dir);

% ------------------- PLOT SENSITIVITY FIGURES (as requested by reviewers) -------------------
% Load all CSV files
data = struct();
for i = 1:length(datasets)
    ds = datasets{i};
    file = fullfile(results_dir, [ds, '_sensitivity.csv']);
    if isfile(file)
        data.(ds) = readtable(file);
    end
end

% Figure 1: (a) Number of selected features vs epsilon, (b) SVM F1 vs epsilon for wdbc/wpbc
fig = figure('Position', [100, 100, 1200, 500]);
set(fig, 'PaperPositionMode', 'auto');

% --- Subplot (a): n_selected_mean ---
subplot(1,2,1);
hold on; box on;
colors = lines(length(datasets));
for i = 1:length(datasets)
    ds = datasets{i};
    if isfield(data, ds)
        plot(data.(ds).epsilon, data.(ds).n_selected_mean, '-o', 'Color', colors(i,:), 'DisplayName', ds);
    end
end
xlabel('$\epsilon$', 'Interpreter', 'latex', 'FontSize', 12);
ylabel('Mean Number of Selected Features', 'FontSize', 12);
title('(a) Compression vs $\epsilon$', 'Interpreter', 'latex');
legend('Location', 'northwest');
grid on;

% --- Subplot (b): SVM F1 for wdbc and wpbc ---
subplot(1,2,2);
hold on; box on;
if isfield(data, 'wdbc')
    plot(data.wdbc.epsilon, data.wdbc.SVM_F1_mean, '-s', 'Color', [0.8500, 0.3250, 0.0980], 'LineWidth', 1.5, 'DisplayName', 'wdbc (SVM)');
end
if isfield(data, 'wpbc')
    plot(data.wpbc.epsilon, data.wpbc.SVM_F1_mean, '-d', 'Color', [0.4940, 0.1840, 0.5560], 'LineWidth', 1.5, 'DisplayName', 'wpbc (SVM)');
end
xlabel('$\epsilon$', 'Interpreter', 'latex', 'FontSize', 12);
ylabel('SVM F1-Score (Mean)', 'FontSize', 12);
title('(b) Performance vs $\epsilon$', 'Interpreter', 'latex');
legend('Location', 'best');
grid on;

% Save figure
saveas(fig, fullfile(results_dir, 'fig_sensitivity.png'));
saveas(fig, fullfile(results_dir, 'fig_sensitivity.pdf'));

fprintf('✅ Sensitivity figure saved as PNG and PDF in: %s\n', results_dir);

% ------------------- Helper: F1-score -------------------
function f1 = computeF1(y_true, y_pred)
    C = confusionmat(y_true, y_pred);
    if size(C,1) == 2
        prec = C(2,2) / (C(1,2) + C(2,2) + eps);
        rec = C(2,2) / (C(2,1) + C(2,2) + eps);
        f1 = 2 * prec * rec / (prec + rec + eps);
    else
        precisions = zeros(size(C,1),1);
        recalls = zeros(size(C,1),1);
        for i = 1:size(C,1)
            precisions(i) = C(i,i) / (sum(C(:,i)) + eps);
            recalls(i) = C(i,i) / (sum(C(i,:)) + eps);
        end
        f1 = mean(2 * precisions .* recalls ./ (precisions + recalls + eps));
    end
end