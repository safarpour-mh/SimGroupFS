function [Fsel_idx, groups, epsilon] = SimGroupFS(X, Y, task, sim_metric, rel_metric, epsilon_input)
%SIMGROUPFS SimGroup-FS: Feature selection via similarity-induced grouping
% Inputs:
%   X            : n x m data matrix (n samples, m features)
%   Y            : n x 1 target vector
%   task         : 'classification' or 'regression'
%   sim_metric   : 'cosine' or 'correlation' (default: 'cosine')
%   rel_metric   : 'MI', 'Fstat', 'corr' (default: 'MI')
%   epsilon_input: similarity threshold (if empty, auto-set to median)

if nargin < 4 || isempty(sim_metric), sim_metric = 'cosine'; end
if nargin < 5 || isempty(rel_metric), rel_metric = 'MI'; end
if nargin < 6 || isempty(epsilon_input), epsilon_auto = true; else epsilon_auto = false; end

[n, m] = size(X);

% Step 1: Similarity matrix
if strcmp(sim_metric, 'cosine')
    % Normalize features to unit vectors for cosine similarity
    X_norm = X ./ (sqrt(sum(X.^2,1)) + eps);
    Sim = X_norm' * X_norm;
    D = 1 - Sim;
elseif strcmp(sim_metric, 'correlation')
    R = corrcoef(X') + eps*eye(m); % avoid NaN
    Sim = abs(R);
    D = 1 - Sim;
else
    error('Unsupported similarity metric');
end

% Step 2: Set epsilon
if epsilon_auto
    triu_vals = D(triu(true(m),1));
    epsilon = median(triu_vals);
else
    epsilon = epsilon_input;
end

% Step 3: Build graph
G = graph(D <= epsilon);

% Step 4: Extract connected components
groups = conncomp(G); % group ID for each feature

% Step 5: Compute relevance scores using built-in functions
switch rel_metric
    case 'MI'
        if strcmp(task, 'classification')
            % Use built-in mutual info function for classification
            [~, rel] = fscmrmr(X, Y); % This computes relevance via mutual info
        else
            error('MI for regression not implemented here');
        end
    case 'Fstat'
        if strcmp(task, 'classification')
            % Use built-in F-statistic for classification
            rel = fscfdr(X, Y, 'SubsetSize', m); % This returns F-stat scores
            % fscfdr returns p-values, so we convert them to scores
            rel = -log10(rel + eps); % Convert p-value to score (higher = more significant)
        else
            % Use built-in F-statistic for regression
            rel = fscrftest(X, Y);
        end
    case 'corr'
        % Compute absolute correlation with target
        rel = abs(arrayfun(@(i) corr(X(:,i), Y), 1:m));
        rel(isnan(rel)) = 0; % Handle NaN values
    otherwise
        error('Unsupported relevance metric');
end

% Step 6: Select best representative per group
Fsel_idx = [];
numGroups = max(groups);
for k = 1:numGroups
    idx = find(groups == k);
    [~, best] = max(rel(idx));
    Fsel_idx = [Fsel_idx; idx(best)];
end

end