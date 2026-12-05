% RUN_ALL  von Frey 120-trial analysis: unit type (SA1/SA2/DA/AT) and force (25/65/100 g) classification.
% Input : classification_data.xlsx (this folder). No toolbox needed (own linear SVM, libsvm algorithm).
% Output: output/matlab_results.xlsx and output/fig1_b..e.png, fig2_a, fig2_c..e.png
%
% Files: run_all.m (this script), vf_analysis.m (steps 1-3), vf_figures.m (figure panels), vf_lib.m (utilities, SVM)
%   STEP 1  step1_trials     spikes -> blocks (gap >= 0.35 s, >= 8 spikes) -> 120 trials -> force features
%   STEP 2  step2_unit_type  unit type, Method 3 of SA2_blue_test_SVM_9axons_120.m (9 reference axons)
%   STEP 3  step3_force      force classification, Methods 1-3, LOO (C = 1) and nested LOO
%   FIGS    fig1_panels, fig2_panels
% The nested part of STEP 3 trains ~36,000 small SVMs (a few minutes). Set RUN_NESTED = false to skip it.
clear; close all;
RUN_NESTED = true;
here = fileparts(mfilename('fullpath')); addpath(here);
L = vf_lib(); A = vf_analysis(); Fg = vf_figures();
xlsx = fullfile(here, 'classification_data.xlsx'); out = fullfile(here, 'output'); if ~exist(out, 'dir'), mkdir(out); end

T  = A.step1_trials(xlsx);
U  = A.step2_unit_type(xlsx, T);
Fo = A.step3_force(xlsx, T, RUN_NESTED);

% ---- compare with the Python results stored in the workbook ----
P = L.read_sheet(xlsx, 'python_reference'); nm = {'peak', 'mdpt', 'best'};
fprintf('\nCheck against Python (sheet python_reference):\n');
fprintf('  unit type identical: %d/120\n', sum(strcmp(U.classes(U.pred)', P.unit_method3)));
for k = 1:3
    fprintf('  %-48s LOO identical %d/120', Fo.names{k}, sum(Fo.loo(:, k) == P.(['loo_' nm{k}])));
    if RUN_NESTED, fprintf(', nested identical %d/120', sum(Fo.nested(:, k) == P.(['nested_' nm{k}]))); end
    fprintf('\n');
end

% ---- results workbook ----
FN = {'25g', '65g', '100g'}; R = table(T.condition, T.block, T.excel_trial, T.start_s, T.end_s, T.duration_s, T.n_spikes, ...
    T.mean_ifr, T.peak_ifr, T.peak_t_s, 'VariableNames', {'condition', 'block', 'excel_trial', 'start_s', 'end_s', ...
    'duration_s', 'n_spikes', 'mean_ifr', 'peak_ifr_sigma25ms', 'peak_time_s'});
for j = 1:20, R.(sprintf('curve%02d', j)) = T.curve(:, j); end
R.unit_method3 = U.classes(U.pred)'; R.sa2_margin = U.margin;
for k = 1:3
    R.(['loo_' nm{k}]) = FN(Fo.loo(:, k))'; R.(['margin_' nm{k}]) = Fo.margin(:, k);
    if RUN_NESTED, R.(['nested_' nm{k}]) = FN(Fo.nested(:, k))'; end
end
writetable(R, fullfile(out, 'matlab_results.xlsx'), 'Sheet', 'trials');
nl = sum(Fo.loo == T.y, 1)'; if RUN_NESTED, nn = sum(Fo.nested == T.y, 1)'; else, nn = nan(3, 1); end
writetable(table(Fo.names', nl, nn, 'VariableNames', {'model', 'loo_correct_of_120', 'nested_correct_of_120'}), ...
    fullfile(out, 'matlab_results.xlsx'), 'Sheet', 'force_summary');
writetable(table(U.classes', accumarray(U.pred, 1, [4 1]), 'VariableNames', {'type', 'n_trials'}), ...
    fullfile(out, 'matlab_results.xlsx'), 'Sheet', 'unit_summary');

% ---- figures ----
Fg.fig1_panels(T, U, out);
Fg.fig2_panels(T, Fo, out);
fprintf('\nDone. Results and figures in %s\n', out);
