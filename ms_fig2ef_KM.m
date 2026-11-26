function ms_fig2ef_KM_with_excel
% =========================================================================

% =========================================================================

clc; clear; close all;
rng('default');

%% =========================
% 0. Style template
%% =========================
S = ms_plot_style();

%% =========================
% 1. Options
%% =========================
opt.days_per_month      = 30;
opt.maxPlotTime_months  = 30;
opt.maxPlotTime_days    = opt.maxPlotTime_months * opt.days_per_month;

% Simulation event definition: first relapse is recorded when E first crosses this level.
opt.relapseThreshold_E  = 5000;

opt.showKMCI            = false;
opt.showCensorMarks     = false;
opt.runLogRank          = true;
opt.exportFigure        = true;
opt.exportExcel         = true;

opt.outputBaseName_KM   = 'Fig_KM_30months_FromSteadyState_ModelLegend';
opt.outputBaseName_Haz  = 'Fig_CumulativeHazard_30months_FromSteadyState_ModelLegend';
opt.outputExcelFile     = 'Fig2ef_KM_30months_statistics.xlsx';

% Single-figure dimensions, matched exactly to the Python phase panel.
opt.figWidth_cm         = S.fig.phase_width_cm;    % 8.5 cm
opt.figHeight_cm        = S.fig.phase_height_cm;   % 6.0 cm

% Axes position corresponding to Python fig.add_axes([0.19, 0.18, 0.75, 0.73]).
opt.axPosition          = [0.19, 0.18, 0.75, 0.73];

% Fonts and line widths.
opt.fontName            = S.font.name;
opt.fontSize_pt         = S.fs.tick;
opt.labelSize_pt        = S.fs.axis_label;
opt.legendSize_pt       = S.fs.legend;

opt.axisLineWidth       = S.lw.axis;
opt.curveLineWidth      = S.lw.survival;
opt.ciAlpha             = 0.14;
opt.censorSize          = 10;

opt.exportPNG_dpi       = S.fig.export_dpi;
opt.exportTIFF_dpi      = S.fig.export_dpi;

%% =========================
% 2. Colors
%% =========================
col.orange      = S.col.orange;   % Clinical
col.blue        = S.col.blue;     % Model

col.orangeFill  = lighten_color(col.orange, 0.68);
col.blueFill    = lighten_color(col.blue,   0.72);

%% =========================
% 3. Load clinical data
%% =========================
clinicalDataFile = 'Data_Diffs_only_exact_dates.csv';

if ~isfile(clinicalDataFile)
    error(['Clinical data file not found: %s\n', ...
           'Current working directory: %s'], ...
          clinicalDataFile, pwd);
end

data = readtable(clinicalDataFile);

if ~ismember('DAYSDIFF', data.Properties.VariableNames)
    error('Clinical data file %s must contain a DAYSDIFF column.', ...
        clinicalDataFile);
end

raw_time_days = data.DAYSDIFF(:);
valid = isfinite(raw_time_days) & raw_time_days >= 0;

if ~any(valid)
    error('No finite, nonnegative DAYSDIFF values were found in %s.', ...
        clinicalDataFile);
end

clinical_time_days = raw_time_days(valid);
clinical_censored_all = false(size(raw_time_days));

if ismember('CENSOR', data.Properties.VariableNames)
    clinical_censored_all = logical(data.CENSOR(:));
elseif ismember('CENSORED', data.Properties.VariableNames)
    clinical_censored_all = logical(data.CENSORED(:));
elseif ismember('STATUS', data.Properties.VariableNames)
    % STATUS = 1 event, STATUS = 0 censored.
    clinical_censored_all = ~logical(data.STATUS(:));
end

clinical_censored = clinical_censored_all(valid);
clinical_time_months = clinical_time_days / opt.days_per_month;

fprintf('Clinical data loaded from %s: n = %d\n', ...
    clinicalDataFile, numel(clinical_time_days));
fprintf('Clinical events: %d\n', sum(~clinical_censored));
fprintf('Clinical censored: %d\n', sum(clinical_censored));
fprintf('Clinical time range: %.1f-%.1f days (%.3f-%.3f months)\n', ...
    min(clinical_time_days), max(clinical_time_days), ...
    min(clinical_time_months), max(clinical_time_months));

% NOTE:
% The simulation below now estimates first-relapse waiting time from a
% deterministic steady state. If the clinical file still stores intervals
% between two relapses, then the clinical and model curves no longer refer
% to exactly the same statistical object. Use a baseline-to-first-relapse
% clinical table for a strict one-to-one comparison.

%% =========================
% 4. Run SDE simulation: first relapse from steady state
%% =========================
N_samples = 1000;

fprintf('Running %d independent model simulations from steady state...\n', N_samples);

p.sc = 50;
p.dr = 0.066;
p.Ce = 30000;
p.ar = 0.0042;
p.rhoe = 4.5e-5 * p.sc;
p.deltae = 1.44e-3 * p.sc;
p.ae0 = 10;

D_noise = 85;

K = p.deltae * (p.ar / p.dr) - p.rhoe;
E_st = sqrt(p.ae0 / K);
R_st = (p.ar / p.dr) * E_st;

dt = 0.01;
T_max_days = opt.maxPlotTime_days;
steps = floor(T_max_days / dt);

% -------------------------------------------------------------------------
% Initial condition
% -------------------------------------------------------------------------
% Previous version started from E = 5000 and used a cooldown flag to ignore
% the initial flare, thereby measuring the interval from one flare to the
% next flare.
%
% Current version starts from the deterministic low-inflammatory steady
% state (E_st, R_st) and records the first threshold-crossing event. Thus,
% sim_time_days is the waiting time from steady state to first relapse.
E = E_st * ones(1, N_samples);
R = R_st * ones(1, N_samples);

sim_time_days = T_max_days * ones(N_samples, 1);
sim_censored  = true(N_samples, 1);

sqrt_2Ddt = sqrt(2 * D_noise * dt);

for i = 1:steps
    dE = p.ae0 ...
        + p.rhoe .* E.^2 .* (1 - E ./ p.Ce) ...
        - p.deltae .* E .* R;

    dR = p.ar .* E - p.dr .* R;

    E = max(0, E + dE * dt + sqrt_2Ddt * randn(1, N_samples));
    R = max(0, R + dR * dt);

    % First relapse event: first upward crossing of the relapse threshold
    % after starting from the low-inflammatory steady state.
    is_first_flare = (E > opt.relapseThreshold_E) & sim_censored';
    idx = find(is_first_flare);

    if ~isempty(idx)
        sim_time_days(idx) = i * dt;
        sim_censored(idx) = false;
    end

    if all(~sim_censored)
        break;
    end
end

sim_time_months = sim_time_days / opt.days_per_month;

fprintf('Model finished: first-relapse events = %d / %d\n', sum(~sim_censored), N_samples);
fprintf('Model censored at %.1f months: %d\n', opt.maxPlotTime_months, sum(sim_censored));

%% =========================
% 5. Build statistics in months
%% =========================
[km_x_clin, km_y_clin, km_lo_clin, km_hi_clin] = ...
    km_curve_manual(clinical_time_months, clinical_censored, opt.maxPlotTime_months);

[km_x_sim, km_y_sim, km_lo_sim, km_hi_sim] = ...
    km_curve_manual(sim_time_months, sim_censored, opt.maxPlotTime_months);

[na_x_clin, na_y_clin] = ...
    nelson_aalen_curve(clinical_time_months, clinical_censored, opt.maxPlotTime_months);

[na_x_sim, na_y_sim] = ...
    nelson_aalen_curve(sim_time_months, sim_censored, opt.maxPlotTime_months);

med_clin = median_from_km(km_x_clin, km_y_clin);
med_sim  = median_from_km(km_x_sim,  km_y_sim);

if opt.runLogRank
    [p_lr, chi2_lr] = logrank_test(clinical_time_months, clinical_censored, ...
                                   sim_time_months, sim_censored);
    p_txt = format_p_value(p_lr);
else
    p_lr = NaN;
    chi2_lr = NaN;
    p_txt = 'not computed';
end

%% =========================
% 6. Figure 1: Kaplan-Meier
%% =========================
fig1 = figure('Color', 'w', ...
    'Units', 'centimeters', ...
    'Position', [3, 3, opt.figWidth_cm, opt.figHeight_cm]);

fig1.PaperPositionMode = 'auto';

set(fig1, 'DefaultAxesFontName', opt.fontName);
set(fig1, 'DefaultTextFontName', opt.fontName);

ax1 = axes('Parent', fig1, 'Position', opt.axPosition);
hold(ax1, 'on');

if opt.showKMCI
    draw_step_ribbon(ax1, km_x_clin, km_lo_clin, km_hi_clin, col.orangeFill, opt.ciAlpha);
    draw_step_ribbon(ax1, km_x_sim,  km_lo_sim,  km_hi_sim,  col.blueFill,   opt.ciAlpha);
end

hClin1 = stairs(ax1, km_x_clin, km_y_clin, '-', ...
    'Color', col.orange, ...
    'LineWidth', opt.curveLineWidth, ...
    'DisplayName', 'Clinical');

hSim1 = stairs(ax1, km_x_sim, km_y_sim, '-', ...
    'Color', col.blue, ...
    'LineWidth', opt.curveLineWidth, ...
    'DisplayName', 'Model');

if opt.showCensorMarks
    add_censor_marks(ax1, clinical_time_months, clinical_censored, col.orange, opt.censorSize);
    add_censor_marks(ax1, sim_time_months, sim_censored, col.blue, opt.censorSize);
end

xlim(ax1, [0, opt.maxPlotTime_months]);
ylim(ax1, [0, 1]);

xticks(ax1, 0:5:opt.maxPlotTime_months);
yticks(ax1, 0:0.2:1.0);

xlabel(ax1, 'Time (months)');
ylabel(ax1, 'Relapse-free probability');

format_unified_axes(ax1, opt, S, false);

lgd1 = legend(ax1, [hClin1, hSim1], {'Clinical', 'Model'}, ...
    'Location', 'northeast', ...
    'Box', 'off');

format_unified_legend(lgd1, opt, S);

%% =========================
% 7. Figure 2: Cumulative hazard
%% =========================
fig2 = figure('Color', 'w', ...
    'Units', 'centimeters', ...
    'Position', [12, 3, opt.figWidth_cm, opt.figHeight_cm]);

fig2.PaperPositionMode = 'auto';

set(fig2, 'DefaultAxesFontName', opt.fontName);
set(fig2, 'DefaultTextFontName', opt.fontName);

ax2 = axes('Parent', fig2, 'Position', opt.axPosition);
hold(ax2, 'on');

hClin2 = stairs(ax2, na_x_clin, na_y_clin, '-', ...
    'Color', col.orange, ...
    'LineWidth', opt.curveLineWidth, ...
    'DisplayName', 'Clinical');

hSim2 = stairs(ax2, na_x_sim, na_y_sim, '-', ...
    'Color', col.blue, ...
    'LineWidth', opt.curveLineWidth, ...
    'DisplayName', 'Model');

xlim(ax2, [0, opt.maxPlotTime_months]);
xticks(ax2, 0:5:opt.maxPlotTime_months);

haz_ymax = max([6, max(na_y_clin), max(na_y_sim)]);
haz_ymax = ceil(haz_ymax);

ylim(ax2, [0, haz_ymax]);
yticks(ax2, 0:1:haz_ymax);

xlabel(ax2, 'Time (months)');
ylabel(ax2, 'Cumulative hazard');

format_unified_axes(ax2, opt, S, false);

lgd2 = legend(ax2, [hClin2, hSim2], {'Clinical', 'Model'}, ...
    'Location', 'northwest', ...
    'Box', 'off');

format_unified_legend(lgd2, opt, S);

%% =========================
% 8. Export
%% =========================
if opt.exportFigure
    exportgraphics(fig1, [opt.outputBaseName_KM, '.pdf'], 'ContentType', 'vector');
    exportgraphics(fig1, [opt.outputBaseName_KM, '.png'], 'Resolution', opt.exportPNG_dpi);

    exportgraphics(fig2, [opt.outputBaseName_Haz, '.pdf'], 'ContentType', 'vector');
    exportgraphics(fig2, [opt.outputBaseName_Haz, '.png'], 'Resolution', opt.exportPNG_dpi);

    try
        exportgraphics(fig1, [opt.outputBaseName_KM, '.svg'], 'ContentType', 'vector');
        exportgraphics(fig2, [opt.outputBaseName_Haz, '.svg'], 'ContentType', 'vector');
    catch
    end

    fprintf('\nExported files:\n');
    fprintf('  %s.pdf / .png / .svg\n', opt.outputBaseName_KM);
    fprintf('  %s.pdf / .png / .svg\n', opt.outputBaseName_Haz);
end

%% =========================
% 9. Export statistical data to Excel
%% =========================
if opt.exportExcel
    Dataset = ["Clinical"; "Model"];
    SampleSize = [numel(clinical_time_months); numel(sim_time_months)];
    Events = [sum(~clinical_censored); sum(~sim_censored)];
    Censored = [sum(clinical_censored); sum(sim_censored)];
    EventFraction = Events ./ SampleSize;
    MedianRelapseFreeTimeMonths = [str2double(med_clin); str2double(med_sim)];

    GroupSummary = table( ...
        Dataset, SampleSize, Events, Censored, EventFraction, ...
        MedianRelapseFreeTimeMonths);

    LogRankTest = table( ...
        "Clinical vs Model", chi2_lr, p_lr, string(p_txt), ...
        'VariableNames', {'Comparison', 'ChiSquare', 'PValue', 'FormattedPValue'});

    KMData = [ ...
        km_export_table( ...
            "Clinical", km_x_clin, km_y_clin, km_lo_clin, km_hi_clin, ...
            clinical_time_months, clinical_censored); ...
        km_export_table( ...
            "Model", km_x_sim, km_y_sim, km_lo_sim, km_hi_sim, ...
            sim_time_months, sim_censored)];

    CumulativeHazardData = [ ...
        cumulative_hazard_export_table( ...
            "Clinical", na_x_clin, na_y_clin, ...
            clinical_time_months, clinical_censored); ...
        cumulative_hazard_export_table( ...
            "Model", na_x_sim, na_y_sim, ...
            sim_time_months, sim_censored)];

    ClinicalData = table( ...
        (1:numel(clinical_time_days)).', ...
        clinical_time_days, clinical_time_months, ...
        clinical_censored, ~clinical_censored, ...
        'VariableNames', { ...
        'ID', 'ObservationTimeDays', 'ObservationTimeMonths', ...
        'Censored', 'EventOccurred'});

    ModelData = table( ...
        (1:numel(sim_time_days)).', ...
        sim_time_days, sim_time_months, ...
        sim_censored, ~sim_censored, ...
        'VariableNames', { ...
        'ID', 'ObservationTimeDays', 'ObservationTimeMonths', ...
        'Censored', 'EventOccurred'});

    if isfile(opt.outputExcelFile)
        delete(opt.outputExcelFile);
    end

    writetable(GroupSummary, opt.outputExcelFile, 'Sheet', 'GroupSummary');
    writetable(LogRankTest, opt.outputExcelFile, 'Sheet', 'LogRankTest');
    writetable(KMData, opt.outputExcelFile, 'Sheet', 'KMData');
    writetable(CumulativeHazardData, opt.outputExcelFile, ...
        'Sheet', 'CumulativeHazard');
    writetable(ClinicalData, opt.outputExcelFile, 'Sheet', 'ClinicalData');
    writetable(ModelData, opt.outputExcelFile, 'Sheet', 'ModelData');

    fprintf('\nExported statistical data:\n');
    fprintf('  %s\n', opt.outputExcelFile);
end

%% =========================
% 10. Print summary
%% =========================
fprintf('\nSummary statistics\n');
fprintf('  Clinical median survival: %s months\n', med_clin);
fprintf('  Model median first-relapse time: %s months\n', med_sim);

if opt.runLogRank
    fprintf('  Log-rank chi-square: %.4f\n', chi2_lr);
    fprintf('  Log-rank p-value: %.6g\n', p_lr);
    fprintf('  Log-rank p %s\n', p_txt);
end

end

%% =========================================================================
%% Local functions
%% =========================================================================

function S = ms_plot_style()
% MATLAB unified plotting style
% All font sizes are increased by 2 pt relative to the original template.

    S.font.name = 'Arial';

    %% =========================
    % Font sizes: original + 2 pt
    %% =========================
    S.fs.base        = 8.5;
    S.fs.axis_label  = 9.5;
    S.fs.title       = 9.5;
    S.fs.tick        = 8.5;
    S.fs.legend      = 8.5;
    S.fs.panel_label = 11.0;
    S.fs.annotation  = 8.5;
    S.fs.inset_tick  = 8.0;
    S.fs.inset_label = 8.0;

    %% =========================
    % Line widths
    %% =========================
    S.lw.axis             = 0.80;
    S.lw.main             = 2.35;
    S.lw.secondary        = 1.95;
    S.lw.survival         = 1.20;
    S.lw.trajectory       = 2.35;
    S.lw.heavy            = 2.35;
    S.lw.background       = 1.00;
    S.lw.background_arrow = 0.75;
    S.lw.inset_main       = 1.20;
    S.lw.inset_secondary  = 1.20;
    S.lw.inset_background = 0.70;
    S.lw.inset_axis       = 0.70;
    S.lw.connector        = 0.65;
    S.lw.legend           = 2.00;

    %% =========================
    % Tick style
    %% =========================
    S.tick.major_len  = [0.012 0.012];
    S.tick.major_w    = 0.80;
    S.tick.pad        = 2.0;
    S.tick.direction  = 'out';

    %% =========================
    % Markers
    %% =========================
    S.marker.initial_size      = 4.0;
    S.marker.stable_size       = 4.8;
    S.marker.inset_stable_size = 3.8;
    S.marker.edge_width        = 0.80;

    %% =========================
    % Legend
    %% =========================
    S.legend.handlelength = 1.8;
    S.legend.borderpad    = 0.25;
    S.legend.labelspacing = 0.35;
    S.legend.frameon      = 'off';

    %% =========================
    % Colors
    %% =========================
    S.col.blue       = hex2rgb_local('#0072B2');
    S.col.orange     = hex2rgb_local('#D55E00');
    S.col.green      = hex2rgb_local('#009E73');
    S.col.red        = hex2rgb_local('#C43C39');
    S.col.purple     = hex2rgb_local('#CC79A7');
    S.col.black      = [0 0 0];
    S.col.gray       = [0.72 0.72 0.72];
    S.col.gray_light = [0.76 0.76 0.76];
    S.col.white      = [1 1 1];

    %% =========================
    % Figure size
    %% =========================
    S.fig.phase_width_cm  = 8.5;
    S.fig.phase_height_cm = 6.0;

    S.fig.preview_dpi = 140;
    S.fig.export_dpi  = 600;

    %% =========================
    % Grid
    %% =========================
    S.grid.alpha = 0.18;
    S.grid.style = ':';
    S.grid.color = [0.82 0.82 0.82];
end

function rgb = hex2rgb_local(hex)
    hex = char(hex);
    if hex(1) == '#'
        hex = hex(2:end);
    end

    r = hex2dec(hex(1:2));
    g = hex2dec(hex(3:4));
    b = hex2dec(hex(5:6));

    rgb = [r, g, b] / 255;
end

function c2 = lighten_color(c, amount)
    c2 = c + amount * (1 - c);
    c2 = min(max(c2, 0), 1);
end

function T = km_export_table(datasetName, x, y, ylo, yhi, times, censored)
    x = x(:);
    y = y(:);
    ylo = ylo(:);
    yhi = yhi(:);

    times = times(:);
    censored = logical(censored(:));

    valid = isfinite(times) & times >= 0;
    times = times(valid);
    censored = censored(valid);

    nRows = numel(x);
    Dataset = repmat(string(datasetName), nRows, 1);
    PointIndex = (1:nRows).';
    TimeMonths = x;
    NumberAtRisk = zeros(nRows, 1);
    NumberOfEvents = zeros(nRows, 1);
    NumberCensored = zeros(nRows, 1);

    for i = 1:nRows
        ti = TimeMonths(i);
        NumberAtRisk(i) = sum(times >= ti);
        NumberOfEvents(i) = sum(times == ti & ~censored);
        NumberCensored(i) = sum(times == ti & censored);
    end

    RelapseFreeProbability = y;
    CI95Lower = ylo;
    CI95Upper = yhi;

    T = table( ...
        Dataset, PointIndex, TimeMonths, NumberAtRisk, ...
        NumberOfEvents, NumberCensored, RelapseFreeProbability, ...
        CI95Lower, CI95Upper);
end

function T = cumulative_hazard_export_table(datasetName, x, H, times, censored)
    x = x(:);
    H = H(:);

    times = times(:);
    censored = logical(censored(:));

    valid = isfinite(times) & times >= 0;
    times = times(valid);
    censored = censored(valid);

    nRows = numel(x);
    Dataset = repmat(string(datasetName), nRows, 1);
    PointIndex = (1:nRows).';
    TimeMonths = x;
    NumberAtRisk = zeros(nRows, 1);
    NumberOfEvents = zeros(nRows, 1);
    NumberCensored = zeros(nRows, 1);

    for i = 1:nRows
        ti = TimeMonths(i);
        NumberAtRisk(i) = sum(times >= ti);
        NumberOfEvents(i) = sum(times == ti & ~censored);
        NumberCensored(i) = sum(times == ti & censored);
    end

    CumulativeHazard = H;

    T = table( ...
        Dataset, PointIndex, TimeMonths, NumberAtRisk, ...
        NumberOfEvents, NumberCensored, CumulativeHazard);
end

function [x, y, ylo, yhi] = km_curve_manual(times, censored, xEnd)
    times = times(:);
    censored = logical(censored(:));

    valid = isfinite(times) & times >= 0;
    times = times(valid);
    censored = censored(valid);

    event_times = unique(times(~censored));
    event_times = sort(event_times(:));
    event_times = event_times(event_times <= xEnd);

    x = 0;
    y = 1;

    ylo = 1;
    yhi = 1;

    Sval = 1;
    greenwood = 0;

    for i = 1:numel(event_times)
        ti = event_times(i);

        n_i = sum(times >= ti);
        d_i = sum(times == ti & ~censored);

        if n_i <= 0 || d_i <= 0
            continue;
        end

        Sval = Sval * (1 - d_i / n_i);

        if n_i - d_i > 0
            greenwood = greenwood + d_i / (n_i * (n_i - d_i));
        end

        se = sqrt(max(0, Sval^2 * greenwood));

        x(end+1,1)   = ti; %#ok<AGROW>
        y(end+1,1)   = Sval; %#ok<AGROW>
        ylo(end+1,1) = max(0, Sval - 1.96 * se); %#ok<AGROW>
        yhi(end+1,1) = min(1, Sval + 1.96 * se); %#ok<AGROW>
    end

    if x(end) < xEnd
        x(end+1,1)   = xEnd;
        y(end+1,1)   = y(end);
        ylo(end+1,1) = ylo(end);
        yhi(end+1,1) = yhi(end);
    end
end

function [x, H] = nelson_aalen_curve(times, censored, xEnd)
    times = times(:);
    censored = logical(censored(:));

    valid = isfinite(times) & times >= 0;
    times = times(valid);
    censored = censored(valid);

    event_times = unique(times(~censored));
    event_times = sort(event_times(:));
    event_times = event_times(event_times <= xEnd);

    x = 0;
    H = 0;

    cumH = 0;

    for i = 1:numel(event_times)
        ti = event_times(i);

        n_i = sum(times >= ti);
        d_i = sum(times == ti & ~censored);

        if n_i <= 0 || d_i <= 0
            continue;
        end

        cumH = cumH + d_i / n_i;

        x(end+1,1) = ti; %#ok<AGROW>
        H(end+1,1) = cumH; %#ok<AGROW>
    end

    if x(end) < xEnd
        x(end+1,1) = xEnd;
        H(end+1,1) = H(end);
    end
end

function mtxt = median_from_km(x, y)
    idx = find(y <= 0.5, 1, 'first');

    if isempty(idx)
        mtxt = 'not reached';
    else
        mtxt = sprintf('%.1f', x(idx));
    end
end

function [p, chi2stat] = logrank_test(t1, c1, t2, c2)
    t1 = t1(:); c1 = logical(c1(:));
    t2 = t2(:); c2 = logical(c2(:));

    valid1 = isfinite(t1) & t1 >= 0;
    valid2 = isfinite(t2) & t2 >= 0;

    t1 = t1(valid1); c1 = c1(valid1);
    t2 = t2(valid2); c2 = c2(valid2);

    all_event_times = unique([t1(~c1); t2(~c2)]);
    all_event_times = sort(all_event_times(:));

    O1_minus_E1 = 0;
    V1 = 0;

    for i = 1:numel(all_event_times)
        ti = all_event_times(i);

        n1 = sum(t1 >= ti);
        n2 = sum(t2 >= ti);

        d1 = sum(t1 == ti & ~c1);
        d2 = sum(t2 == ti & ~c2);

        n = n1 + n2;
        d = d1 + d2;

        if n <= 1 || d == 0
            continue;
        end

        e1 = d * (n1 / n);
        v1 = (n1 * n2 * d * (n - d)) / (n^2 * (n - 1));

        O1_minus_E1 = O1_minus_E1 + (d1 - e1);
        V1 = V1 + v1;
    end

    if V1 <= 0
        chi2stat = NaN;
        p = NaN;
        return;
    end

    chi2stat = (O1_minus_E1^2) / V1;
    p = gammainc(chi2stat / 2, 1/2, 'upper');
end

function txt = format_p_value(p)
    if isnan(p)
        txt = '= NA';
    elseif p < 1e-4
        txt = '< 1e-4';
    else
        txt = sprintf('= %.3g', p);
    end
end

function draw_step_ribbon(ax, x, ylo, yhi, faceColor, alphaVal)
    [xs1, ys1] = stairs(x, ylo);
    [xs2, ys2] = stairs(x, yhi);

    fill(ax, [xs1; flipud(xs2)], [ys1; flipud(ys2)], faceColor, ...
        'FaceAlpha', alphaVal, ...
        'EdgeColor', 'none', ...
        'HandleVisibility', 'off');
end

function add_censor_marks(ax, times, censored, colorRGB, markerSize)
    ctimes = unique(times(censored));

    if isempty(ctimes)
        return;
    end

    [x, y, ~, ~] = km_curve_manual(times, censored, max(times));

    yc = zeros(size(ctimes));

    for k = 1:numel(ctimes)
        idx = find(x <= ctimes(k), 1, 'last');

        if isempty(idx)
            yc(k) = 1;
        else
            yc(k) = y(idx);
        end
    end

    plot(ax, ctimes, yc, '|', ...
        'Color', colorRGB, ...
        'MarkerSize', markerSize, ...
        'LineWidth', 0.9, ...
        'HandleVisibility', 'off');
end

function format_unified_axes(ax, opt, S, use_y_grid)
    ax.Box = 'off';
    ax.Color = 'none';

    ax.LineWidth = opt.axisLineWidth;
    ax.TickDir = S.tick.direction;
    ax.TickLength = S.tick.major_len;

    ax.FontName = opt.fontName;
    ax.FontSize = opt.fontSize_pt;

    ax.XColor = [0, 0, 0];
    ax.YColor = [0, 0, 0];

    ax.Layer = 'top';

    ax.XMinorTick = 'off';
    ax.YMinorTick = 'off';

    ax.XLabel.FontName = opt.fontName;
    ax.YLabel.FontName = opt.fontName;
    ax.Title.FontName  = opt.fontName;

    ax.XLabel.FontSize = opt.labelSize_pt;
    ax.YLabel.FontSize = opt.labelSize_pt;
    ax.Title.FontSize  = opt.fontSize_pt;

    ax.TickLabelInterpreter = 'none';

    ax.XGrid = 'off';

    if use_y_grid
        ax.YGrid = 'on';
        ax.GridAlpha = S.grid.alpha;
        ax.GridLineStyle = S.grid.style;
        ax.GridColor = S.grid.color;
    else
        ax.YGrid = 'off';
    end
end

function format_unified_legend(lgd, opt, S)
    lgd.Box = 'off';
    lgd.FontName = opt.fontName;
    lgd.FontSize = opt.legendSize_pt;
    lgd.Interpreter = 'none';

    try
        lgd.ItemTokenSize = [S.legend.handlelength * 14, 8];
    catch
    end
end


