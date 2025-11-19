clc; clear; close all;

%% ====================== Load Datasets =========================
baseDir = 'C:\Users\Administrator\Desktop\Datasets\';

dataset_names = {'crx','australian','heart','ionosphere','wpbc','wdbc'};
Xs = {...
    load(fullfile(baseDir,'crxSampels.mat')).X, ...
    load(fullfile(baseDir,'australianSampels.mat')).X, ...
    load(fullfile(baseDir,'heartSampels.mat')).X, ...
    load(fullfile(baseDir,'ionospherSampels.mat')).X, ...
    load(fullfile(baseDir,'wpbcSampels.mat')).X, ...
    load(fullfile(baseDir,'wdbcSampels.mat')).X };
ys = {...
    load(fullfile(baseDir,'crxLabel.mat')).X, ...
    load(fullfile(baseDir,'australianLabel.mat')).X, ...
    load(fullfile(baseDir,'heartLabel.mat')).X, ...
    load(fullfile(baseDir,'ionospherLabel.mat')).X, ...
    load(fullfile(baseDir,'wpbcLabel.mat')).X, ...
    load(fullfile(baseDir,'wdbcLabel.mat')).X };

ss = { [9], [8,14], [3,6,9,12], [2,5], [1,2,26,33,34], [23] };

classifiers = {'SVM','RandomForest','kNN'};
K = 5; % k-fold
num_datasets = length(Xs);
num_classifiers = length(classifiers);

% Prepare results table
T = table('Size',[num_datasets*num_classifiers*2,7], ...
    'VariableTypes',{'categorical','categorical','categorical','double','double','double','double'}, ...
    'VariableNames',{'Dataset','Type','Classifier','Accuracy','Precision','Recall','F1'});

row = 1;

%% ====================== Main Loop =========================
for d = 1:num_datasets
    X_orig = Xs{d};
    y = ys{d}(:);
    s_sel = ss{d};
    ds_name = dataset_names{d};
    
    % Check binary
    if length(unique(y)) ~= 2
        error(['Dataset ', ds_name, ' must be binary.']);
    end
    
    % Feature sets
    X_list = {X_orig, X_orig(:,s_sel)};
    type_strs = {'Original','Selected'};
    
    for type_idx = 1:2
        X_curr = X_list{type_idx};
        type_str = type_strs{type_idx};
        
        cv = cvpartition(y,'KFold',K);
        
        for c = 1:num_classifiers
            all_labels = [];
            all_scores = [];
            accs=zeros(K,1); precs=zeros(K,1); recalls=zeros(K,1); f1s=zeros(K,1);
            
            for k = 1:K
                trainIdx = training(cv,k);
                testIdx = test(cv,k);
                
                X_train = X_curr(trainIdx,:); y_train = y(trainIdx);
                X_test = X_curr(testIdx,:); y_test = y(testIdx);
                
                switch classifiers{c}
                    case 'SVM'
                        mdl = fitcsvm(X_train,y_train,'KernelFunction','rbf','Standardize',true);
                        % Use raw scores for ROC
                        [label,score] = predict(mdl,X_test);
                        score_pos = score(:,2);
                    case 'RandomForest'
                        mdl = TreeBagger(50,X_train,y_train,'Method','classification');
                        [label_cell,scores] = predict(mdl,X_test);
                        label = str2double(label_cell);
                        score_pos = scores(:,2);
                    case 'kNN'
                        mdl = fitcknn(X_train,y_train,'NumNeighbors',5,'Standardize',true,'Distance','euclidean');
                        [label,score] = predict(mdl,X_test);
                        score_pos = score(:,2);
                end
                
                % Confusion matrix metrics
                y_test_cat = categorical(y_test);
                label_cat = categorical(label);
                all_classes = unique([y_test_cat(:); label_cat(:)]);
                y_test_cat = categorical(y_test_cat, all_classes);
                label_cat = categorical(label_cat, all_classes);
                cm = confusionmat(y_test_cat,label_cat);
                
                accs(k) = sum(diag(cm))/sum(cm(:));
                precs(k) = cm(2,2)/(cm(2,2)+cm(1,2)+eps);
                recalls(k) = cm(2,2)/(cm(2,2)+cm(2,1)+eps);
                f1s(k) = 2*(precs(k)*recalls(k))/(precs(k)+recalls(k)+eps);
                
                % Save labels and scores for ROC
                all_labels = [all_labels; y_test];
                all_scores = [all_scores; score_pos];
            end
            
            % Save average metrics
            T.Dataset(row) = categorical({ds_name});
            T.Type(row) = categorical({type_str});
            T.Classifier(row) = categorical({classifiers{c}});
            T.Accuracy(row) = mean(accs);
            T.Precision(row) = mean(precs);
            T.Recall(row) = mean(recalls);
            T.F1(row) = mean(f1s);
            row = row+1;
            
            % ROC curve
            class_names = unique(y); 
            pos_class = class_names(2); % Positive class
            if length(unique(all_labels))<2
                warning(['Dataset ' ds_name ', classifier ' classifiers{c} ', ' type_str ' does not contain both classes in ROC. Skipping ROC.']);
            else
                [fpr,tpr,~,auc] = perfcurve(all_labels, all_scores, pos_class);
                figure(d); hold on;
                if type_idx==1
                    plot(fpr,tpr,'LineWidth',1.5,'DisplayName',[classifiers{c} ' (Original)']);
                else
                    plot(fpr,tpr,'--','LineWidth',1.5,'DisplayName',[classifiers{c} ' (Selected)']);
                end
                xlabel('False Positive Rate'); ylabel('True Positive Rate');
                title(['ROC - Dataset: ' ds_name]);
                legend('show'); grid on;
            end
        end
    end
    % Save ROC figure
    saveas(figure(d),fullfile(baseDir,['ROC_' ds_name '.png']));
end

disp(T);

%% ====================== Bar Plots for Accuracy and F1 =========================
metrics = {'Accuracy','F1'};
for m = 1:2
    figure; hold on;
    metric_name = metrics{m};
    bar_data = zeros(num_datasets,num_classifiers*2);
    for d = 1:num_datasets
        for c = 1:num_classifiers
            idx_orig = find(T.Dataset==categorical({dataset_names{d}}) & ...
                            T.Type==categorical({'Original'}) & ...
                            T.Classifier==categorical({classifiers{c}}));
            idx_sel  = find(T.Dataset==categorical({dataset_names{d}}) & ...
                            T.Type==categorical({'Selected'}) & ...
                            T.Classifier==categorical({classifiers{c}}));
            bar_data(d,(c-1)*2+1) = T.(metric_name)(idx_orig);
            bar_data(d,(c-1)*2+2) = T.(metric_name)(idx_sel);
        end
    end
    b = bar(bar_data);
    set(gca,'XTickLabel',dataset_names); xtickangle(45);
    ylabel(metric_name); ylim([0 1]);
    legend_str = {};
    for c=1:num_classifiers
        legend_str{end+1} = [classifiers{c} ' Original'];
        legend_str{end+1} = [classifiers{c} ' Selected'];
    end
    legend(legend_str,'Location','best');
    title([metric_name ' Comparison across Datasets']);
    grid on;
    saveas(gcf,fullfile(baseDir,[metric_name '_BarPlot.png']));
end
