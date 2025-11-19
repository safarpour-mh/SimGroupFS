
% Load dataset (example: Ionosphere from UCI)
% You need to download the data file manually or use a loader script
% Assume X is your feature matrix (n x m) and Y is your label vector (n x 1)
% Y should be categorical for classification or numeric for regression

clc;
clear;
close all;

    baseDir = 'C:\Users\Administrator\Desktop\Datasets\';

   X = load(fullfile(baseDir, 'wdbcSampels.mat')).X;
    Y = load(fullfile(baseDir, 'wdbcLabel.mat')).X;







% Define parameters
task = 'classification';
sim_metric = 'cosine';
rel_metric = 'MI'; % or 'Fstat', 'corr'
%epsilon_input = []; % Auto-set
epsilon_input = 0.8; % Auto-set


% Run SimGroupFS
[Fsel_idx, groups, epsilon] = SimGroupFS(X, Y, task, sim_metric, rel_metric, epsilon_input);

% Display results
fprintf('Selected %d features out of %d.\n', length(Fsel_idx), size(X,2));
fprintf('Epsilon (threshold) was auto-set to: %.4f\n', epsilon);
fprintf('Feature indices selected: \n'); disp(Fsel_idx');





















