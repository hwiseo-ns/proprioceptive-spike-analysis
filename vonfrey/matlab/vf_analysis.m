function A = vf_analysis()
% VF_ANALYSIS  Analysis steps. Usage: A = vf_analysis(); T = A.step1_trials(xlsx); ...
%   step1_trials     spikes -> von Frey blocks -> the 120 analysed trials -> force features
%   step2_unit_type  unit type (SA1/SA2/DA/AT), Method 3 of SA2_blue_test_SVM_9axons_120.m
%   step3_force      force classification (25/65/100 g), Methods 1-3, LOO and nested LOO
A = struct('step1_trials', @step1_trials, 'step2_unit_type', @step2_unit_type, 'step3_force', @step3_force);
end

%% ----------------------------------------------------------------------
function T = step1_trials(xlsx)
% STEP 1. Spike times -> von Frey blocks -> the 120 analysed trials -> force features.
%  block   : spikes split at gaps >= 0.35 s, >= 8 spikes, start/end = first/last spike
%  trial   : block that holds exactly one Excel trial listed in sheet 'blue_trials'
%  window  : block +-0.2 s, padding capped at half the gap to the neighbouring block
%  features: mean IFR = mean(1/ISI); peak IFR = max of 1/ISI smoothed with sigma 25 ms (block +-0.2 s);
%            peak time = time of that max from block start; duration = last - first spike.
L = vf_lib();
GAP = 0.35; MINS = 8; PAD = 0.2; DT = 0.001; PKS = 0.025; COND = {'25g', '65g', '100g'};
S = L.read_sheet(xlsx, 'spikes'); Bl = L.read_sheet(xlsx, 'blue_trials');
T = struct('condition', {{}}, 'y', [], 'block', [], 'excel_trial', [], 'start_s', [], 'end_s', [], ...
    'duration_s', [], 'n_spikes', [], 'win_start', [], 'win_end', [], 'mean_ifr', [], 'peak_ifr', [], 'peak_t_s', []);
T.spikes = {};
for c = 1:3
    m = strcmp(S.condition, COND{c}); t = sort(S.t_s(m)); et_all = S.excel_trial(m);
    [~, o] = sort(S.t_s(m)); et_all = et_all(o);
    br = find(diff(t) >= GAP); s0 = [1; br + 1]; s1 = [br; numel(t)];
    keep = (s1 - s0 + 1) >= MINS; s0 = s0(keep); s1 = s1(keep); st = t(s0); en = t(s1);
    prv = [-Inf; en(1:end - 1)]; nxt = [st(2:end); Inf];
    blue = Bl.trial(strcmp(Bl.condition, COND{c}));
    for b = 1:numel(st)
        ets = unique(et_all(s0(b):s1(b))); ets = ets(ets > 0);
        if ~(numel(ets) == 1 && any(blue == ets)), continue; end
        ts = t(s0(b):s1(b))';
        [g2, r2] = L.ifr_step(ts, st(b) - PAD, en(b) + PAD, DT); s2 = L.gauss(r2, PKS / DT); [pk, k] = max(s2);
        T.condition{end + 1, 1} = COND{c}; T.y(end + 1, 1) = c; T.block(end + 1, 1) = b - 1; T.excel_trial(end + 1, 1) = ets;
        T.start_s(end + 1, 1) = st(b); T.end_s(end + 1, 1) = en(b); T.duration_s(end + 1, 1) = en(b) - st(b);
        T.n_spikes(end + 1, 1) = numel(ts);
        T.win_start(end + 1, 1) = st(b) - min(PAD, (st(b) - prv(b)) / 2); T.win_end(end + 1, 1) = en(b) + min(PAD, (nxt(b) - en(b)) / 2);
        T.mean_ifr(end + 1, 1) = mean(1 ./ diff(ts)); T.peak_ifr(end + 1, 1) = pk; T.peak_t_s(end + 1, 1) = g2(k) - st(b);
        T.spikes{end + 1, 1} = ts;
    end
end
T.curve = L.curve(T, 0.2, 0.05, 20, 'raw');      % Method 3 curve: 20 points, sigma 5 % of window, raw Hz
fprintf('STEP 1: %d trials (25g %d, 65g %d, 100g %d)\n', numel(T.y), sum(T.y == 1), sum(T.y == 2), sum(T.y == 3));
end

%% ----------------------------------------------------------------------
function U = step2_unit_type(xlsx, T)
% STEP 2. Unit type (SA1/SA2/DA/AT), Method 3 of SA2_blue_test_SVM_9axons_120.m.
% Training: reference axon trials (sheet 'unit_reference', segments with >= 5 points and increasing time).
% Test trial: t = (spike - first spike)/4 s for spikes 2..n, FR = (1/ISI)/max(1/ISI).
% Method 3 = [peak time, LV, mean FR, last-5 FR] + the first e time-bin FRs, where e = bins observed in the
% test trial (lowered until every class has training trials with that many bins). z-scored, linear SVM ovo, C = 1.
% SA2 decision margin = min(SA2-vs-SA1, SA2-vs-DA, SA2-vs-AT score toward SA2).
L = vf_lib();
CLS = {'SA1', 'SA2', 'DA', 'AT'}; R = L.read_sheet(xlsx, 'unit_reference');
ax = unique(R.axon, 'stable'); X = []; y = []; NBs = []; BF = []; U.ref = {};
for a = 1:numel(ax)
    ma = strcmp(R.axon, ax{a}); segs = unique(R.segment(ma));
    for s = segs'
        m = ma & R.segment == s; t = R.t_norm(m); f = R.fr_norm(m);
        if numel(t) < 5 || any(diff(t) <= 0), continue; end
        [F, nb, bf] = L.unit_feats(t, f); ci = find(strcmp(CLS, R.type(find(m, 1))));
        X(end + 1, :) = F; y(end + 1, 1) = ci; NBs(end + 1, 1) = nb; BF(end + 1, :) = bf; %#ok<AGROW>
        U.ref(end + 1, :) = {t, f, ci};
    end
end
n = numel(T.y); Xt = zeros(n, 4); nbt = zeros(n, 1); bft = nan(n, 6); U.test = cell(n, 2);
for i = 1:n
    s = T.spikes{i}; fr = 1 ./ diff(s); tt = (s(2:end) - s(1)) / 4; ff = fr / max(fr);
    [Xt(i, :), nbt(i), bft(i, :)] = L.unit_feats(tt, ff); U.test(i, :) = {tt, ff};
end
[pred, marg] = fitdec(X, y, Xt);
for k = unique(nbt(nbt >= 1))'
    pos = find(nbt == k); e = k;
    while e >= 1 && ~all(accumarray(y(NBs >= e), 1, [4 1]) >= 1), e = e - 1; end
    if e < 1, continue; end
    el = NBs >= e; [pred(pos), marg(pos)] = fitdec([X(el, :), BF(el, 1:e)], y(el), [Xt(pos, :), bft(pos, 1:e)]);
end
U.pred = pred; U.margin = marg; U.classes = CLS; U.n_train = accumarray(y, 1, [4 1])';
fprintf('STEP 2: training trials SA1 %d, SA2 %d, DA %d, AT %d | test: SA1 %d, SA2 %d, DA %d, AT %d\n', U.n_train, accumarray(pred, 1, [4 1]));
end

function [p, marg] = fitdec(Xtr, ytr, Xte)
L = vf_lib();
mu = mean(Xtr, 1); sd = std(Xtr, 1, 1); sd(sd < 1e-12) = 1;
M = L.ovo_train((Xtr - mu) ./ sd, ytr, 1); [p, D] = L.ovo_predict(M, (Xte - mu) ./ sd);
marg = min([-D(:, 1), D(:, 4), D(:, 5)], [], 2);   % pairs: 1 SA1-SA2, 4 SA2-DA, 5 SA2-AT
end

%% ----------------------------------------------------------------------
function Fo = step3_force(xlsx, T, run_nested)
% STEP 3. Force (25/65/100 g) classification, 3-class linear SVM (one-vs-one).
%  Method 1: log peak IFR
%  Method 2: log mean IFR + duration + log peak IFR + peak time
%  Method 3: 20-point IFR curve (z-scored as one block) + log mean IFR + duration, scalar weight sqrt(20)
% LOO   : train on 119 trials, test the held-out one, C = 1 (fixed).
% Nested: in each LOO split, C (Methods 1-2) or one of the 20 searched configurations (Method 3, sheet
%         'search_top20') is chosen by 5-fold CV inside the 119 training trials (folds: sheet 'nested_folds').
% Margin: smaller of the two pairwise scores toward the true force (LOO model); > 0 = both votes correct.
L = vf_lib();
if nargin < 3, run_nested = true; end
y = T.y; n = numel(y);
SC.mean = log1p(T.mean_ifr); SC.peak = log1p(T.peak_ifr); SC.dur = T.duration_s; SC.pt = T.peak_t_s;
Fd = L.read_sheet(xlsx, 'nested_folds'); FO = zeros(n);
for j = 1:n, FO(:, j) = Fd.(sprintf('t%03d', j)); end
Fo.names = {'Method 1: peak IFR', 'Method 2: mean + duration + peak + peak time', 'Method 3: IFR curve + mean + duration'};
Xs = {SC.peak, [SC.mean, SC.dur, SC.peak, SC.pt], [T.curve, SC.mean, SC.dur]}; ncs = [0 0 20]; ws = [1 1 sqrt(20)];
for k = 1:3
    [Fo.loo(:, k), Fo.margin(:, k)] = loo(Xs{k}, y, ncs(k), ws(k), 1);
    fprintf('STEP 3: %-48s LOO %d/120\n', Fo.names{k}, sum(Fo.loo(:, k) == y));
end
if ~run_nested, return; end
Cg = [0.01 0.1 1 10 100];
for k = 1:2
    cfg = num2cell(Cg); Fo.nested(:, k) = nested(@(c) Xs{k}, cfg, @(c) 0, @(c) 1, @(c) c, y, FO);
    fprintf('STEP 3: %-48s nested %d/120\n', Fo.names{k}, sum(Fo.nested(:, k) == y));
end
Sd = L.read_sheet(xlsx, 'search_top20'); cfg = cell(1, 20); cache = containers.Map();
for r = 1:20
    tr = Sd.transform{r}; key = sprintf('%g_%g_%d_%s', Sd.pad(r), Sd.sigma(r), Sd.N(r), tr);
    if ~isKey(cache, key), cache(key) = L.curve(T, Sd.pad(r), Sd.sigma(r), Sd.N(r), tr); end
    Xc = cache(key); sc = Sd.scalars{r};
    if ~strcmp(sc, 'none'), for s = strsplit(sc, '+'), Xc = [Xc, SC.(s{1})]; end, end %#ok<AGROW>
    cfg{r} = struct('X', Xc, 'nc', Sd.N(r), 'w', Sd.w(r), 'C', Sd.C(r));
end
Fo.nested(:, 3) = nested(@(c) c.X, cfg, @(c) c.nc, @(c) c.w, @(c) c.C, y, FO);
fprintf('STEP 3: %-48s nested %d/120 (over the 20 searched configurations)\n', Fo.names{3}, sum(Fo.nested(:, 3) == y));
end

function [p, mg] = loo(X, y, nc, w, C)
L = vf_lib();
n = numel(y); p = zeros(n, 1); mg = zeros(n, 1);
for i = 1:n
    tr = (1:n)' ~= i; f = L.scale_fit(X(tr, :), nc, w); M = L.ovo_train(f(X(tr, :)), y(tr), C);
    [p(i), D] = L.ovo_predict(M, f(X(i, :))); s = [];
    for q = 1:size(M.pairs, 1)
        if M.pairs(q, 1) == y(i), s(end + 1) = D(q); elseif M.pairs(q, 2) == y(i), s(end + 1) = -D(q); end %#ok<AGROW>
    end
    mg(i) = min(s);
end
end

function p = nested(getX, cfg, getnc, getw, getC, y, FO)
L = vf_lib();
n = numel(y); p = zeros(n, 1);
for i = 1:n
    tr = find((1:n)' ~= i); best = -1;
    for c = 1:numel(cfg)
        X = getX(cfg{c}); acc = 0;
        for fo = 1:5
            va = tr(FO(i, tr) == fo); fi = tr(FO(i, tr) ~= fo);
            f = L.scale_fit(X(fi, :), getnc(cfg{c}), getw(cfg{c})); M = L.ovo_train(f(X(fi, :)), y(fi), getC(cfg{c}));
            acc = acc + mean(L.ovo_predict(M, f(X(va, :))) == y(va));
        end
        if acc > best + 1e-12, best = acc; bc = c; end
    end
    X = getX(cfg{bc}); f = L.scale_fit(X(tr, :), getnc(cfg{bc}), getw(cfg{bc}));
    M = L.ovo_train(f(X(tr, :)), y(tr), getC(cfg{bc})); p(i) = L.ovo_predict(M, f(X(i, :)));
end
end
