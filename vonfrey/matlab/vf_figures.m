function F = vf_figures()
% VF_FIGURES  Figure panels. Usage: F = vf_figures(); F.fig1_panels(T, U, outdir); F.fig2_panels(T, Fo, outdir)
%   fig1_panels  Figure 1 b-e (unit type of the 120 trials)
%   fig2_panels  Figure 2 a, c-e (force: time-normalised IFR, LOO confusion matrices)
% Colours are fixed values and every figure/axes/text colour is set explicitly,
% so the saved PNGs look the same under the light or dark MATLAB theme.
F = struct('fig1_panels', @fig1_panels, 'fig2_panels', @fig2_panels);
end

%% ----------------------------------------------------------------------
function fig1_panels(T, U, outdir)
% Figure 1 b-e: unit type (Method 3) of the 120 trials. No titles / axis labels (added in the layout software).
st = style(); P = U.pred; frc = T.y; grp = {frc == 1, frc == 2, frc == 3, true(size(frc))};
% b  stacked share of predicted type, per force and all
[f, ax] = new_fig(9, 10); bot = zeros(1, 4); hb = cell(1, 4);
for c = 1:4
    v = cellfun(@(m) mean(P(m) == c) * 100, grp);
    for g = 1:4
        if v(g) > 0
            hb{c} = patch(ax, g + [-0.31 0.31 0.31 -0.31], bot(g) + [0 0 v(g) v(g)], st.unit(c, :), 'EdgeColor', 'w', 'LineWidth', 0.8);
        end
        if v(g) >= 6
            text(ax, g, bot(g) + v(g) / 2, sprintf('%.0f%%', v(g)), 'HorizontalAlignment', 'center', 'Color', 'w', 'FontWeight', 'bold', 'FontSize', 10);
        end
    end
    bot = bot + v;
end
set(ax, 'XLim', [0.4 4.6], 'YLim', [0 100], 'XTick', 1:4, 'XTickLabel', [st.forces, {'all'}]);
ok = ~cellfun(@isempty, hb);
lg = legend(ax, [hb{ok}], st.units(ok), 'Orientation', 'horizontal', 'Location', 'southoutside', 'Box', 'off'); set(lg, 'TextColor', 'k', 'Color', 'w');
save_png(f, fullfile(outdir, 'fig1_b.png'));
% c  force x predicted type, row %
M = zeros(4); for g = 1:4, M(g, :) = accumarray(P(grp{g}), 1, [4 1])'; end
[f, ax] = new_fig(10, 9); heat(ax, M, sum(M, 2), st.greens, repmat([0 1 0 0], 4, 1) > 0, 0.6);
plot(ax, [0.5 4.5], [3.5 3.5], 'w', 'LineWidth', 3);
set(ax, 'XTickLabel', st.units, 'YTickLabel', [st.forces, {'all (120)'}]);
save_png(f, fullfile(outdir, 'fig1_c.png'));
% d  SA2 rate with 95 % Wilson CI
[f, ax] = new_fig(9, 9); cols = [st.force; st.unit(2, :)];
for g = 1:4
    k = sum(P(grp{g}) == 2); n = sum(grp{g}); p = k / n; [lo, hi] = wilson(k, n);
    patch(ax, g + [-0.3 0.3 0.3 -0.3], [0 0 p p] * 100, 0.15 + 0.85 * cols(g, :), 'EdgeColor', 'none');
    plot(ax, [g g], [lo hi] * 100, 'k', 'LineWidth', 1.3); plot(ax, g + [-0.1 0.1], [lo lo] * 100, 'k', 'LineWidth', 1.3); plot(ax, g + [-0.1 0.1], [hi hi] * 100, 'k', 'LineWidth', 1.3);
    text(ax, g, hi * 100 + 1.5, sprintf('%.1f%%', p * 100), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'Color', 'k', 'FontSize', 10);
end
set(ax, 'XLim', [0.4 4.6], 'YLim', [0 108], 'XTick', 1:4, 'XTickLabel', [st.forces, {'all'}]);
save_png(f, fullfile(outdir, 'fig1_d.png'));
% e  per-trial SA2 decision margin (dots grey when not classified SA2)
[f, ax] = new_fig(10, 9); G = cell(1, 3); DC = cell(1, 3);
for g = 1:3
    m = grp{g}; G{g} = U.margin(m); DC{g} = repmat(st.force(g, :), sum(m), 1); DC{g}(P(m) ~= 2, :) = repmat(st.grey, sum(P(m) ~= 2), 1);
end
plot(ax, [0.5 3.5], [0 0], 'k--', 'LineWidth', 0.9); boxdots(ax, G, st.force, DC, 'filled'); set(ax, 'XTickLabel', st.forces);
save_png(f, fullfile(outdir, 'fig1_e.png'));
end

function [lo, hi] = wilson(k, n)
z = 1.96; p = k / n; den = 1 + z ^ 2 / n; c = (p + z ^ 2 / (2 * n)) / den; h = z * sqrt(p * (1 - p) / n + z ^ 2 / (4 * n ^ 2)) / den;
lo = c - h; hi = c + h;
end

%% ----------------------------------------------------------------------
function fig2_panels(T, Fo, outdir)
% Figure 2 a, c-e: time-normalised IFR per force and LOO confusion matrices (row %) of Methods 1-3.
L = vf_lib(); st = style(); xg = linspace(0, 1, 201); W = cell(1, 3);
for i = 1:numel(T.y)
    t = T.spikes{i}; dt = 0.001; g = (t(1):dt:t(end) - dt / 2) + dt / 2;   % = numpy.arange(t0, tN, dt) + dt/2
    c = sum(t(:) <= g, 1); c = min(max(c, 1), numel(t) - 1); isi = diff(t); r = 1 ./ isi(c);
    s = L.gauss(r, max(1, 0.02 * (t(end) - t(1)) / dt)); u = (g - t(1)) / (t(end) - t(1));
    W{T.y(i)}(end + 1, :) = interp1(u, s, min(max(xg, u(1)), u(end)));    % clamp at the ends like numpy.interp
end
% a  single trials (thin, light) + mean +- SEM (thick)
[f, ax] = new_fig(9, 6.5); ymax = 0;
for k = 1:3
    A = W{k}; ymax = max(ymax, prctile_np(A(:), 99.7) * 1.05);
    for i = 1:size(A, 1), plot(ax, xg * 100, A(i, :), 'Color', 0.78 + 0.22 * st.force(k, :), 'LineWidth', 0.45); end
end
h = cell(1, 3);
for k = 1:3
    A = W{k}; mu = mean(A, 1); se = std(A, 0, 1) / sqrt(size(A, 1));
    patch(ax, [xg, fliplr(xg)] * 100, [mu - se, fliplr(mu + se)], 0.65 + 0.35 * st.force(k, :), 'EdgeColor', 'none');
    h{k} = plot(ax, xg * 100, mu, 'Color', st.force(k, :), 'LineWidth', 2.8);
end
set(ax, 'XLim', [0 100], 'YLim', [0 ymax]);
lg = legend(ax, [h{:}], st.forces, 'Location', 'northeast', 'Box', 'off'); set(lg, 'TextColor', 'k', 'Color', 'w');
save_png(f, fullfile(outdir, 'fig2_a.png'));
% c-e  confusion matrices (LOO), row % of the true force
lab = 'cde';
for k = 1:3
    M = zeros(3); for i = 1:numel(T.y), M(T.y(i), Fo.loo(i, k)) = M(T.y(i), Fo.loo(i, k)) + 1; end
    [f, ax] = new_fig(9, 9); heat(ax, M, sum(M, 2), st.blues, eye(3) > 0, 0.6);
    set(ax, 'XTickLabel', st.forces, 'YTickLabel', st.forces);
    save_png(f, fullfile(outdir, ['fig2_' lab(k) '.png']));
end
end
function q = prctile_np(v, p)
v = sort(v); n = numel(v); q = interp1(0:n - 1, v, (p / 100) * (n - 1));
end

%% ----------------------------------------------------------------------
function st = style()
% Fixed colours (identical in light and dark MATLAB themes).
h = @(s) sscanf(s(2:end), '%2x%2x%2x')' / 255;
st.force = [h('#E0A526'); h('#D9573B'); h('#5A3E8E')];             % 25g, 65g, 100g
st.unit  = [h('#3E6DB5'); h('#2A9D6F'); h('#8A5CB0'); h('#D98E32')]; % SA1, SA2, DA, AT
st.grey = h('#999999'); st.dark = h('#333333'); st.box = h('#888888');
st.blues  = cmap({'#f7fbff','#deebf7','#c6dbef','#9ecae1','#6baed6','#4292c6','#2171b5','#08519c','#08306b'}, h);
st.greens = cmap({'#f7fcf5','#e5f5e0','#c7e9c0','#a1d99b','#74c476','#41ab5d','#238b45','#006d2c','#00441b'}, h);
st.forces = {'25g', '65g', '100g'}; st.units = {'SA1', 'SA2', 'DA', 'AT'};
end
function M = cmap(c, h)
A = cell2mat(cellfun(h, c(:), 'UniformOutput', false)); x = linspace(0, 1, size(A, 1));
M = interp1(x, A, linspace(0, 1, 256));
end

%% ----------------------------------------------------------------------
function [f, ax] = new_fig(w_cm, h_cm)
% White figure + axes with explicit black text/axis colours, so the output does not follow the MATLAB theme.
f = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 w_cm h_cm], 'InvertHardcopy', 'off');
try, theme(f, 'light'); catch, end           % R2025a+; ignored in older versions
ax = axes('Parent', f, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', 'FontSize', 11, 'Box', 'off', ...
    'TickDir', 'out', 'LineWidth', 0.8, 'Layer', 'top', 'NextPlot', 'add');
end

%% ----------------------------------------------------------------------
function save_png(f, file)
% 300 dpi PNG on a white background.
if exist('exportgraphics', 'file') == 2
    exportgraphics(f, file, 'Resolution', 300, 'BackgroundColor', 'white');
else
    print(f, file, '-dpng', '-r300');
end
close(f);
end

%% ----------------------------------------------------------------------
function boxdots(ax, groups, colors, dotcolors, boxstyle)
% Box plot (median, IQR box, whiskers to the last point within 1.5 IQR, no outlier markers) + jittered dots.
% groups: cell of vectors; colors: K x 3 box colours; dotcolors: cell of n x 3 colour per dot.
% boxstyle 'filled' = box filled with the group colour (alpha .3); 'grey' = grey outline only.
rng(0);
for k = 1:numel(groups)
    v = groups{k}(:); q = prctile_np(v, [25 50 75]); iqr = q(3) - q(1);
    lo = min(v(v >= q(1) - 1.5 * iqr)); hi = max(v(v <= q(3) + 1.5 * iqr)); x0 = k - 0.25; x1 = k + 0.25;
    if strcmp(boxstyle, 'filled')
        fc = 0.7 * [1 1 1] + 0.3 * colors(k, :);        % colour at alpha .3 on white
        patch(ax, [x0 x1 x1 x0], [q(1) q(1) q(3) q(3)], fc, 'EdgeColor', colors(k, :), 'LineWidth', 1);
        lc = [0 0 0];
    else
        patch(ax, [x0 x1 x1 x0], [q(1) q(1) q(3) q(3)], 'w', 'FaceColor', 'none', 'EdgeColor', colors(k, :), 'LineWidth', 1);
        lc = colors(k, :);
    end
    plot(ax, [x0 x1], [q(2) q(2)], 'k', 'LineWidth', 1.2);
    plot(ax, [k k], [q(1) lo], 'Color', lc, 'LineWidth', 1); plot(ax, [k k], [q(3) hi], 'Color', lc, 'LineWidth', 1);
    plot(ax, k + [-0.125 0.125], [lo lo], 'Color', lc, 'LineWidth', 1); plot(ax, k + [-0.125 0.125], [hi hi], 'Color', lc, 'LineWidth', 1);
    jx = k + (rand(numel(v), 1) * 0.34 - 0.17);
    scatter(ax, jx, v, 22, dotcolors{k}, 'filled', 'MarkerEdgeColor', 'w', 'LineWidth', 0.4);
end
set(ax, 'XLim', [0.5 numel(groups) + 0.5], 'XTick', 1:numel(groups));
end


%% ----------------------------------------------------------------------
function heat(ax, M, rowsum, cmap, boldcol, whiteabove)
% Matrix of counts shown as row percentages. Cell colour = share of the row (0..1).
P = M ./ rowsum(:); image(ax, round(P * 255) + 1); colormap(ax, cmap);
set(ax, 'YDir', 'reverse', 'XLim', [0.5 size(M, 2) + 0.5], 'YLim', [0.5 size(M, 1) + 0.5], 'XTick', 1:size(M, 2), 'YTick', 1:size(M, 1));
for i = 1:size(M, 1)
    for j = 1:size(M, 2)
        isb = boldcol(i, j); col = [0.2 0.2 0.2]; if P(i, j) > whiteabove, col = [1 1 1]; end
        text(ax, j, i, sprintf('%.1f%%', 100 * P(i, j)), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
            'FontSize', 13, 'FontWeight', ternary(isb, 'bold', 'normal'), 'Color', col);
    end
end
end
function o = ternary(c, a, b), if c, o = a; else, o = b; end, end
