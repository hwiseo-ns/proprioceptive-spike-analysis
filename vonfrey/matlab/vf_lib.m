function L = vf_lib()
% VF_LIB  Shared utilities for the von Frey analysis. Usage: L = vf_lib(); L.gauss(x, sigma), ...
%   read_sheet  read one sheet of classification_data.xlsx into a struct of columns
%   gauss       Gaussian smoothing (same as scipy.ndimage.gaussian_filter1d)
%   ifr_step    1/ISI step-function firing rate on a 1 ms grid
%   curve       N-point IFR curve per trial
%   ovo_train / ovo_predict / svm_binary   linear SVM, one-vs-one (libsvm algorithm, no toolbox)
%   scale_fit   z-scoring fitted on training rows
%   unit_feats  unit-type features (peak time, LV, mean FR, last-5 FR, time-bin FR)
L = struct('read_sheet', @read_sheet, 'gauss', @gauss, 'ifr_step', @ifr_step, 'curve', @curve, ...
    'svm_binary', @svm_binary, 'ovo_train', @ovo_train, 'ovo_predict', @ovo_predict, ...
    'scale_fit', @scale_fit, 'unit_feats', @unit_feats);
end

%% ----------------------------------------------------------------------
function S = read_sheet(xlsx, sheet)
% Read one sheet of classification_data.xlsx into a scalar struct of columns.
% MATLAB: readtable. Octave (no readtable): reads <sheet>.csv next to the xlsx (test only).
if exist('readtable', 'file') == 2 || exist('readtable', 'builtin')
    T = readtable(xlsx, 'Sheet', sheet, 'VariableNamingRule', 'preserve');
    S = struct();
    v = T.Properties.VariableNames;
    for k = 1:numel(v), S.(matlab.lang.makeValidName(v{k})) = T.(v{k}); end
else
    S = vf_read_csv(fullfile(fileparts(xlsx), 'csv', [sheet '.csv']));
end
end

function S = vf_read_csv(f)
fid = fopen(f, 'r'); hdr = strsplit(strtrim(fgetl(fid)), ','); C = {};
while true
    l = fgetl(fid); if ~ischar(l), break; end
    C(end+1, :) = strsplit(l, ','); %#ok<AGROW>
end
fclose(fid); S = struct();
for k = 1:numel(hdr)
    col = C(:, k); num = str2double(col);
    if all(~isnan(num) | strcmp(col, '') | strcmpi(col, 'nan')), S.(hdr{k}) = num; else, S.(hdr{k}) = col; end
end
end

%% ----------------------------------------------------------------------
function y = gauss(x, sigma)
% Gaussian smoothing identical to scipy.ndimage.gaussian_filter1d (mode 'reflect', truncate 4).
x = x(:)'; n = numel(x); r = floor(4 * sigma + 0.5);
k = exp(-0.5 * ((-r:r) / sigma) .^ 2); k = k / sum(k);
idx = (1 - r):(n + r); p = mod(idx - 1, 2 * n);        % reflect: d c b a | a b c d | d c b a
idx = p + 1; m = p >= n; idx(m) = 2 * n - p(m);
y = conv(x(idx), k, 'valid');
end

%% ----------------------------------------------------------------------
function [g, r] = ifr_step(ts, a, b, dt)
% Instantaneous firing rate (1/ISI step function) on a dt grid from a to b (bin centres).
if nargin < 4, dt = 0.001; end
n = ceil((b - a) / dt - 1e-9); g = a + dt / 2 + (0:n - 1) * dt; r = zeros(1, n);
ts = ts(:)'; isi = diff(ts);
c = sum(ts(:) <= g, 1);                   % number of spikes up to each grid point
ok = c >= 1 & c <= numel(ts) - 1; r(ok) = 1 ./ isi(c(ok));
end

%% ----------------------------------------------------------------------
function C = curve(T, pad, sf, N, tr)
% N-point IFR curve per trial. pad>0: window = capped block +-0.2 s (T.win_start/win_end); pad=0: first..last spike.
% Smoothing sigma = sf * window length; tr = 'raw' | 'log' (log(1+x)) | 'shape' (divided by own max).
C = zeros(numel(T.spikes), N);
for i = 1:numel(T.spikes)
    ts = T.spikes{i};
    if pad > 0, a = T.win_start(i); b = T.win_end(i); else, a = T.start_s(i); b = T.end_s(i); end
    [~, r] = ifr_step(ts, a, b);
    s = gauss(r, max(1, sf * (b - a) / 0.001));
    c = interp1(0:numel(s) - 1, s, linspace(0, numel(s) - 1, N));
    switch tr
        case 'log', c = log1p(c);
        case 'shape', c = c / max(c);
    end
    C(i, :) = c;
end
end

%% ----------------------------------------------------------------------
function [w, b] = svm_binary(X, y, C)
% Linear C-SVM, y in {+1,-1}. SMO with the libsvm working-set selection (WSS2), tol 1e-3,
% bias as in libsvm (mean over free SVs). Decision = X*w + b. No toolbox needed.
n = size(X, 1); y = y(:); K = X * X'; QD = diag(K); a = zeros(n, 1); G = -ones(n, 1);
tau = 1e-12; eps = 1e-3;
for it = 1:max(10000000, 100 * n)
    up = (y == 1 & a < C) | (y == -1 & a > 0);    % I_up
    lo = (y == 1 & a > 0) | (y == -1 & a < C);    % I_low
    v = -y .* G; vu = v; vu(~up) = -Inf;
    Gmax = max(vu); i = find(vu == Gmax, 1, 'last');
    vl = v; vl(~lo) = Inf; Gmax2 = -min(vl);
    gd = Gmax - v; qd = QD(i) + QD - 2 * K(:, i); qd(qd <= 0) = tau;
    obj = -(gd .^ 2) ./ qd; obj(~lo | gd <= 0) = Inf;
    if Gmax + Gmax2 < eps || all(isinf(obj)), break; end
    om = min(obj); j = find(obj == om, 1, 'last');
    Qi = y(i) * y .* K(:, i); Qj = y(j) * y .* K(:, j);
    ai = a(i); aj = a(j);
    if y(i) ~= y(j)
        q = QD(i) + QD(j) + 2 * Qi(j); if q <= 0, q = tau; end
        d = (-G(i) - G(j)) / q; df = a(i) - a(j); a(i) = a(i) + d; a(j) = a(j) + d;
        if df > 0, if a(j) < 0, a(j) = 0; a(i) = df; end
        else, if a(i) < 0, a(i) = 0; a(j) = -df; end, end
        if df > 0, if a(i) > C, a(i) = C; a(j) = C - df; end
        else, if a(j) > C, a(j) = C; a(i) = C + df; end, end
    else
        q = QD(i) + QD(j) - 2 * Qi(j); if q <= 0, q = tau; end
        d = (G(i) - G(j)) / q; s = a(i) + a(j); a(i) = a(i) - d; a(j) = a(j) + d;
        if s > C, if a(i) > C, a(i) = C; a(j) = s - C; end
        else, if a(j) < 0, a(j) = 0; a(i) = s; end, end
        if s > C, if a(j) > C, a(j) = C; a(i) = s - C; end
        else, if a(i) < 0, a(i) = 0; a(j) = s; end, end
    end
    G = G + Qi * (a(i) - ai) + Qj * (a(j) - aj);
end
yG = y .* G; fr = a > 0 & a < C;
if any(fr)
    rho = mean(yG(fr));
else
    ub = min([yG((a >= C & y == -1) | (a <= 0 & y == 1)); Inf]);
    lb = max([yG((a >= C & y == 1) | (a <= 0 & y == -1)); -Inf]);
    rho = (ub + lb) / 2;
end
w = X' * (a .* y); b = -rho;
end

%% ----------------------------------------------------------------------
function M = ovo_train(X, y, C)
% One-vs-one linear SVM (same scheme as libsvm / sklearn SVC). y = class index 1..K.
K = max(y); M.K = K; M.pairs = nchoosek(1:K, 2); M.W = []; M.b = [];
for p = 1:size(M.pairs, 1)
    i = M.pairs(p, 1); j = M.pairs(p, 2); m = y == i | y == j;
    [w, b] = svm_binary(X(m, :), 2 * (y(m) == i) - 1, C);   % +1 = first class of the pair
    M.W(:, p) = w; M.b(p) = b;
end
end

%% ----------------------------------------------------------------------
function [pred, D] = ovo_predict(M, X)
% D(:,p) > 0 votes for M.pairs(p,1). Ties go to the lower class index (libsvm rule).
D = X * M.W + M.b; votes = zeros(size(X, 1), M.K);
for p = 1:size(M.pairs, 1)
    pos = D(:, p) > 0;
    votes(pos, M.pairs(p, 1)) = votes(pos, M.pairs(p, 1)) + 1;
    votes(~pos, M.pairs(p, 2)) = votes(~pos, M.pairs(p, 2)) + 1;
end
[~, pred] = max(votes, [], 2);
end

%% ----------------------------------------------------------------------
function f = scale_fit(X, nc, w)
% Columns 1..nc = IFR curve block: one shared mean/SD. Remaining columns = scalars: own mean/SD, times w.
% Fitted on training rows only; SD with 1/N (population), SD < 1e-12 -> 1.
if nc > 0, B = X(:, 1:nc); cm = mean(B(:)); cs = std(B(:), 1); else, cm = 0; cs = 1; end
S = X(:, nc + 1:end); dm = mean(S, 1); ds = std(S, 1, 1); ds(ds < 1e-12) = 1;
f = @(Z) [(Z(:, 1:nc) - cm) / cs, w * (Z(:, nc + 1:end) - dm) ./ ds];
end

%% ----------------------------------------------------------------------
function [F, nb, bf] = unit_feats(t, f)
% Unit-type features (port of SA2_blue_test_SVM_9axons_120.m).
% F = [peak time, LV, mean FR, last-5 FR]; bf = adaptive 1/6 time-bin FR (NaN where not observed); nb = observed bins.
t = t(:)'; f = f(:)'; NB = 6;
xx = linspace(t(1), t(end), 200); yy = interp1(t, f, xx); [~, k] = max(yy); pk = xx(k);
mf = trapz(t, f) / (t(end) - t(1)); l5 = mean(f(end - 4:end)); isi = diff(t);
if numel(isi) >= 2
    lv = 3 * mean(((isi(1:end - 1) - isi(2:end)) ./ (isi(1:end - 1) + isi(2:end))) .^ 2);
else
    lv = NaN;
end
nb = 0; bf = nan(1, NB); e = (0:NB) / NB;
for b = 1:NB
    L = e(b); R = e(b + 1);
    if t(end) + 1e-8 < R || t(1) >= R - 1e-8, break; end
    a = max(L, t(1)); tq = [a, t(t > a & t < R), R];
    fq = interp1(t, f, min(max(tq, t(1)), t(end)));          % clamp like numpy.interp
    bf(b) = trapz(tq, fq) / (R - a); nb = b;
end
F = [pk, lv, mf, l5];
end
