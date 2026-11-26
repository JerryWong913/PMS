%% ============================================================
%  One simulated cohort, two KM analyses
%
%  Figure 1:
%      Time is measured from disease onset.
%      Groups are defined by the number of relapses during the first
%      2 years after disease onset:
%          1 relapse
%          >=2 relapses
%      Endpoint:
%          Sustained high-damage state
%
%  Figure 2:
%      Time is measured from the confirmed crossing of D > 1% C_D.
%      Groups are defined by relapse occurrence after D > 1% C_D:
%          0 relapses after D > 1% C_D
%          >=1 relapse after D > 1% C_D
%      Endpoint (same as Figure 1):
%          Sustained high-damage state
%
%  Endpoint:
%      Sustained high-damage state:
%      D >= 0.50 * C_D
%      and D remains approximately stable for 1 year
%
%  Stability criteria:
%      max(D) - min(D) <= 0.03 * C_D
%      abs(D_end - D_start) <= 0.01 * C_D
%
%  Outputs:
%      KM_from_disease_onset_high_damage_state.pdf
%      KM_from_D1pct_high_damage_state.pdf
%      dual_KM_high_damage_state_statistics.xlsx
%% ============================================================

clear; clc; close all;
rng('shuffle');

%% ===================== 0. Unified plotting template =====================
tpl = ms_plot_template();

%% ===================== 1. Baseline parameters =====================
p_base.Ce = 30000;
p_base.Cd = 1200000;

p_base.ae0 = 10;
p_base.aed = 0.07;
p_base.rhoe = 0.00225;
p_base.deltae = 0.072;
p_base.ar = 0.0042;
p_base.dr = 0.066;

p_base.ds = 60000;
p_base.Ks = 50;
p_base.deltas = 0.0004;
sc = 6;
p_base.asg = 0.3;
p_base.asd = 0.006;

p_base.dp = 4;
p_base.Kp = 50;
p_base.deltap = 0.0133;
p_base.ap = 0.00183;

sc1 = 0.02;
p_base.rhod = 0.003;
p_base.dd   = 0.0012;

sc2 = 0.02;
p_base.ag  = 0.01;
p_base.age = 2.2;
p_base.dg  = 0.003;

p_base.D_diff = 60;
p_base.sca = 1;

%% ===================== 2. Simulation settings =====================
cfg.N = 400;
cfg.Tmax_year = 60;
cfg.Tmax_day  = 365.25 * cfg.Tmax_year;

cfg.dt = 0.05;
cfg.sample_day = 30;

% Initial condition [E, R, D, G].
% E starts below the relapse threshold, so its first upward crossing is
% counted naturally by the crossedUp criterion.
X0 = [5000, 15, 10, 18000];

% Relapse criterion.
cfg.relapse_E_threshold = 8000;
cfg.relapse_min_gap_day = 120;

% Figure 1 counts relapses only during the first 2 years after disease onset.
cfg.early_relapse_window_day = 2 * 365.25;

% Criterion defining the D > 1% C_D time origin.
cfg.D_1pct_threshold = 0.01 * p_base.Cd;
cfg.D_1pct_confirm_day = 365.25;
cfg.D_1pct_min_net_increase_frac = 0.00;
cfg.require_positive_D_drift_at_confirm = true;

% sustained high-damage state endpoint
cfg.D_high_damage_threshold = 0.50 * p_base.Cd;

% Stability criteria for the sustained high-damage state.
cfg.high_damage_stable_day = 365.25;
cfg.high_damage_sample_day = 1.0;
cfg.high_damage_range_frac = 0.03;
cfg.high_damage_net_change_frac = 0.01;

% Figure 1 groups: relapse count during the first 2 years.
cfg.early_grp1_count = 1;   % Exactly 1 relapse.
cfg.early_grp2_min = 2;     % At least 2 relapses.

% Figure 2 groups: relapse count after D > 1% C_D.
cfg.after_D1pct_grp1_max = 0;  % 0
cfg.after_D1pct_grp2_min = 1;  % >=1

% Simulation may continue after endpoint detection until the D > 1% C_D
% origin is confirmed and the 2-year relapse window for Figure 1 is complete.
cfg.stop_after_endpoint = true;

%% ===================== 3. Parallel-computing settings =====================
cfg.useParallel = license('test', 'Distrib_Computing_Toolbox');

if cfg.useParallel
    poolobj = gcp('nocreate');
    if isempty(poolobj)
        try
            parpool('local');
        catch
            cfg.useParallel = false;
        end
    end
end

%% ===================== 4. Generate one cohort of individual parameters =====================
Pcohort = repmat(p_base, cfg.N, 1);

for i = 1:cfg.N
    Pcohort(i) = draw_individual_parameters(p_base);
end

seeds = randi(2^31 - 1, cfg.N, 1);

%% ===================== 5. Simulate the shared cohort =====================
terminal_time_year = nan(cfg.N, 1);          % Disease onset to endpoint/censoring.
is_censored_terminal = true(cfg.N, 1);

D1pct_onset_year = nan(cfg.N, 1);
analysis_time_year = nan(cfg.N, 1);          % D > 1% C_D to endpoint/censoring.
is_censored_after_D1pct = true(cfg.N, 1);

relapse_count_first2yr = nan(cfg.N, 1);      % First 2 years after disease onset.
relapse_count_after_D1pct = nan(cfg.N, 1);   % D > 1% C_D to endpoint/censoring.

has_confirmed_D1pct = false(cfg.N, 1);

fprintf('Starting simulations for %d patients...\n', cfg.N);
fprintf('Relapse threshold: E >= %.3g\n', cfg.relapse_E_threshold);
fprintf('D > 1%% C_D threshold: D > %.3g and confirmed after %.1f year\n', ...
    cfg.D_1pct_threshold, cfg.D_1pct_confirm_day / 365.25);
fprintf('Endpoint: sustained high-damage state, D >= %.3g and stable for %.1f year\n', ...
    cfg.D_high_damage_threshold, cfg.high_damage_stable_day / 365.25);
fprintf('Stability criteria: range <= %.2f*C_D, net change <= %.2f*C_D\n', ...
    cfg.high_damage_range_frac, cfg.high_damage_net_change_frac);

tic;

if cfg.useParallel && ~isempty(gcp('nocreate'))
    parfor i = 1:cfg.N
        rng(seeds(i), 'twister');

        [terminal_time_year(i), is_censored_terminal(i), ...
            D1pct_onset_year(i), analysis_time_year(i), is_censored_after_D1pct(i), ...
            relapse_count_first2yr(i), relapse_count_after_D1pct(i), has_confirmed_D1pct(i)] = ...
            simulate_one_patient_dual_KM(Pcohort(i), X0, cfg);
    end
else
    for i = 1:cfg.N
        rng(seeds(i), 'twister');

        [terminal_time_year(i), is_censored_terminal(i), ...
            D1pct_onset_year(i), analysis_time_year(i), is_censored_after_D1pct(i), ...
            relapse_count_first2yr(i), relapse_count_after_D1pct(i), has_confirmed_D1pct(i)] = ...
            simulate_one_patient_dual_KM(Pcohort(i), X0, cfg);

        if mod(i, 25) == 0
            fprintf('  Completed %d / %d\n', i, cfg.N);
        end
    end
end

fprintf('Simulation complete. Total elapsed time: %.1f seconds.\n\n', toc);

%% ===================== 6. Figure 1 groups: relapses in the first 2 years =====================
grp_early_1 = relapse_count_first2yr == cfg.early_grp1_count;
grp_early_ge2 = relapse_count_first2yr >= cfg.early_grp2_min;

fprintf('Figure 1 group summary: relapses during the first 2 years after disease onset\n');
fprintf('  1 relapse:   n = %d, events = %d\n', ...
    sum(grp_early_1), sum(~is_censored_terminal(grp_early_1)));
fprintf('  >=2 relapses: n = %d, events = %d\n\n', ...
    sum(grp_early_ge2), sum(~is_censored_terminal(grp_early_ge2)));

if sum(grp_early_1) == 0
    warning('The Figure 1 group with 1 relapse is empty.');
end

if sum(grp_early_ge2) == 0
    warning('The Figure 1 group with >=2 relapses is empty.');
end

[t_early1, S_early1] = km_curve_manual( ...
    terminal_time_year(grp_early_1), ...
    ~is_censored_terminal(grp_early_1), ...
    cfg.Tmax_year);

[t_early_ge2, S_early_ge2] = km_curve_manual( ...
    terminal_time_year(grp_early_ge2), ...
    ~is_censored_terminal(grp_early_ge2), ...
    cfg.Tmax_year);

%% ===================== 7. Figure 2 groups: time from D > 1% C_D =====================
valid_D1pct = has_confirmed_D1pct & isfinite(analysis_time_year);

grp_after_D1pct_0 = valid_D1pct & relapse_count_after_D1pct >= 0 & ...
    relapse_count_after_D1pct <= cfg.after_D1pct_grp1_max;

grp_after_D1pct_ge1 = valid_D1pct & relapse_count_after_D1pct >= cfg.after_D1pct_grp2_min;

fprintf('Figure 2 group summary: time from D > 1%% C_D\n');
fprintf('  Excluded: no confirmed D > 1%% C_D time: n = %d\n', sum(~valid_D1pct));
fprintf('  0 relapses after D > 1%% C_D:  n = %d, events = %d\n', ...
    sum(grp_after_D1pct_0), sum(~is_censored_after_D1pct(grp_after_D1pct_0)));
fprintf('  >=1 relapse after D > 1%% C_D: n = %d, events = %d\n\n', ...
    sum(grp_after_D1pct_ge1), sum(~is_censored_after_D1pct(grp_after_D1pct_ge1)));

if sum(grp_after_D1pct_0) == 0
    warning('The Figure 2 group with 0 relapses after D > 1%% C_D is empty.');
end

if sum(grp_after_D1pct_ge1) == 0
    warning('The Figure 2 group with >=1 relapse after D > 1%% C_D is empty.');
end

valid_times_after = analysis_time_year(valid_D1pct);

if isempty(valid_times_after)
    plot_tmax_after = 5;
    warning('No patient has a confirmed D > 1%% C_D time; Figure 2 will be empty.');
else
    plot_tmax_after = max(5, ceil(max(valid_times_after) / 5) * 5);
end

[t_after0, S_after0] = km_curve_manual( ...
    analysis_time_year(grp_after_D1pct_0), ...
    ~is_censored_after_D1pct(grp_after_D1pct_0), ...
    plot_tmax_after);

[t_after1, S_after1] = km_curve_manual( ...
    analysis_time_year(grp_after_D1pct_ge1), ...
    ~is_censored_after_D1pct(grp_after_D1pct_ge1), ...
    plot_tmax_after);

%% ===================== 8. Export the two KM figures =====================
col_black  = [0.10, 0.10, 0.10];
col_orange = [0.80, 0.33, 0.00];

%% --------------------- Figure 1: disease onset ---------------------
fig1 = new_single_panel_figure(tpl);
ax1 = axes(fig1);
hold(ax1, 'on');

h1 = stairs(ax1, t_early1, 100 * S_early1, '-', ...
    'Color', col_black, ...
    'LineWidth', tpl.kmLineWidth);

h2 = stairs(ax1, t_early_ge2, 100 * S_early_ge2, '-', ...
    'Color', col_orange, ...
    'LineWidth', tpl.kmLineWidth);

xlim(ax1, [0, cfg.Tmax_year]);
ylim(ax1, [0, 102]);

xticks(ax1, 0:20:cfg.Tmax_year);
yticks(ax1, 0:20:100);

xlabel(ax1, 'Time from disease onset (year)');
ylabel(ax1, 'Remaining free of high-damage state (%)');

apply_km_axis_template(ax1, tpl);

lgd1 = legend(ax1, [h1, h2], ...
    {sprintf('1 relapse (Y1-2), n=%d', sum(grp_early_1)), ...
     sprintf('\\geq2 relapses (Y1-2), n=%d', sum(grp_early_ge2))}, ...
    'Location', 'northeast', ...
    'Box', 'off');

apply_legend_template(lgd1, tpl);

hold(ax1, 'off');

export_pdf(fig1, 'KM_from_disease_onset_high_damage_state.pdf');


%% --------------------- Figure 2: D > 1% C_D ---------------------
fig2 = new_single_panel_figure(tpl);
ax2 = axes(fig2);
hold(ax2, 'on');

hno = stairs(ax2, t_after0, 100 * S_after0, '-', ...
    'Color', col_black, ...
    'LineWidth', tpl.kmLineWidth);

hyes = stairs(ax2, t_after1, 100 * S_after1, '-', ...
    'Color', col_orange, ...
    'LineWidth', tpl.kmLineWidth);

xlim(ax2, [0, plot_tmax_after]);
ylim(ax2, [0, 102]);

xtick_step = choose_tick_step(plot_tmax_after);
xticks(ax2, 0:xtick_step:plot_tmax_after);
yticks(ax2, 0:20:100);

xlabel(ax2, 'Time from D > 1% C_D (year)');
ylabel(ax2, 'Remaining free of high-damage state (%)');

apply_km_axis_template(ax2, tpl);

lgd2 = legend(ax2, [hno, hyes], ...
    {sprintf('0 relapses, n=%d', sum(grp_after_D1pct_0)), ...
     sprintf('\\geq1 relapse, n=%d', sum(grp_after_D1pct_ge1))}, ...
    'Location', 'northeast', ...
    'Box', 'off');

apply_legend_template(lgd2, tpl);

hold(ax2, 'off');

export_pdf(fig2, 'KM_from_D1pct_high_damage_state.pdf');

fprintf('PDF files written:\n');
fprintf('  KM_from_disease_onset_high_damage_state.pdf\n');
fprintf('  KM_from_D1pct_high_damage_state.pdf\n');

%% ===================== 9. Export KM statistics to Excel =====================
GroupFromDiseaseOnset = strings(cfg.N, 1);
GroupFromDiseaseOnset(grp_early_1) = "1 relapse in first 2 years";
GroupFromDiseaseOnset(grp_early_ge2) = ">=2 relapses in first 2 years";

GroupFromD1pct = strings(cfg.N, 1);
GroupFromD1pct(~valid_D1pct) = "Excluded: no confirmed D > 1% C_D time";
GroupFromD1pct(grp_after_D1pct_0) = "0 relapses after D > 1% C_D";
GroupFromD1pct(grp_after_D1pct_ge1) = ">=1 relapse after D > 1% C_D";

ResultTable = table( ...
    (1:cfg.N).', ...
    seeds, ...
    GroupFromDiseaseOnset, GroupFromD1pct, ...
    terminal_time_year, is_censored_terminal, ...
    has_confirmed_D1pct, D1pct_onset_year, analysis_time_year, is_censored_after_D1pct, ...
    relapse_count_first2yr, relapse_count_after_D1pct, ...
    [Pcohort.D_diff].', [Pcohort.ae0].', [Pcohort.aed].', ...
    [Pcohort.rhoe].', [Pcohort.ar].', [Pcohort.rhod].', ...
    [Pcohort.dd].', [Pcohort.age].', [Pcohort.ag].', [Pcohort.dg].', ...
    'VariableNames', { ...
    'ID', 'RandomSeed', ...
    'GroupFromDiseaseOnset', 'GroupFromD1pct', ...
    'TimeFromDiseaseOnsetToHighDamageStateYear', 'IsCensoredFromDiseaseOnset', ...
    'HasConfirmedD1pct', 'D1pctOnsetYear', ...
    'TimeFromD1pctToHighDamageStateYear', 'IsCensoredAfterD1pct', ...
    'RelapseCountInFirst2Years', 'RelapseCountAfterD1pct', ...
    'Ddiff', 'ae0', 'aed', 'rhoe', 'ar', 'rhod', 'dd', 'age', 'ag', 'dg'});

Analysis = [ ...
    "From disease onset"; ...
    "From disease onset"; ...
    "From confirmed D > 1% C_D"; ...
    "From confirmed D > 1% C_D"];

Group = [ ...
    "1 relapse in first 2 years"; ...
    ">=2 relapses in first 2 years"; ...
    "0 relapses after D > 1% C_D"; ...
    ">=1 relapse after D > 1% C_D"];

GroupSize = [ ...
    sum(grp_early_1); ...
    sum(grp_early_ge2); ...
    sum(grp_after_D1pct_0); ...
    sum(grp_after_D1pct_ge1)];

Events = [ ...
    sum(~is_censored_terminal(grp_early_1)); ...
    sum(~is_censored_terminal(grp_early_ge2)); ...
    sum(~is_censored_after_D1pct(grp_after_D1pct_0)); ...
    sum(~is_censored_after_D1pct(grp_after_D1pct_ge1))];

Censored = GroupSize - Events;
EventFraction = Events ./ GroupSize;
EventFraction(GroupSize == 0) = nan;

MedianTimeToEndpointYear = [ ...
    km_median_time(t_early1, S_early1); ...
    km_median_time(t_early_ge2, S_early_ge2); ...
    km_median_time(t_after0, S_after0); ...
    km_median_time(t_after1, S_after1)];

GroupSummary = table( ...
    Analysis, Group, GroupSize, Events, Censored, EventFraction, ...
    MedianTimeToEndpointYear);

KMPlotData = [ ...
    km_plot_table(t_early1, S_early1, ...
        "From disease onset", "1 relapse in first 2 years"); ...
    km_plot_table(t_early_ge2, S_early_ge2, ...
        "From disease onset", ">=2 relapses in first 2 years"); ...
    km_plot_table(t_after0, S_after0, ...
        "From confirmed D > 1% C_D", "0 relapses after D > 1% C_D"); ...
    km_plot_table(t_after1, S_after1, ...
        "From confirmed D > 1% C_D", ">=1 relapse after D > 1% C_D")];

KMLifeTable = [ ...
    km_life_table( ...
        terminal_time_year(grp_early_1), ...
        ~is_censored_terminal(grp_early_1), ...
        cfg.Tmax_year, ...
        "From disease onset", ...
        "1 relapse in first 2 years"); ...
    km_life_table( ...
        terminal_time_year(grp_early_ge2), ...
        ~is_censored_terminal(grp_early_ge2), ...
        cfg.Tmax_year, ...
        "From disease onset", ...
        ">=2 relapses in first 2 years"); ...
    km_life_table( ...
        analysis_time_year(grp_after_D1pct_0), ...
        ~is_censored_after_D1pct(grp_after_D1pct_0), ...
        plot_tmax_after, ...
        "From confirmed D > 1% C_D", ...
        "0 relapses after D > 1% C_D"); ...
    km_life_table( ...
        analysis_time_year(grp_after_D1pct_ge1), ...
        ~is_censored_after_D1pct(grp_after_D1pct_ge1), ...
        plot_tmax_after, ...
        "From confirmed D > 1% C_D", ...
        ">=1 relapse after D > 1% C_D")];

disp(head(ResultTable, 10));

excelFilename = 'dual_KM_high_damage_state_statistics.xlsx';

if isfile(excelFilename)
    delete(excelFilename);
end

writetable(GroupSummary, excelFilename, 'Sheet', 'GroupSummary');
writetable(KMPlotData, excelFilename, 'Sheet', 'KMPlotData');
writetable(KMLifeTable, excelFilename, 'Sheet', 'KMLifeTable');
writetable(ResultTable, excelFilename, 'Sheet', 'IndividualData');

fprintf('Excel file written:\n');
fprintf('  %s\n', excelFilename);


%% ============================================================
%% ======================== Plotting-template functions =======================

function tpl = ms_plot_template()
    % ============================================================
    % Unified MATLAB plotting template.
    %
    % Double-column width = 170 mm.
    % Panel width in a 3-by-3 layout = 170/3 mm.
    % Each single figure is exported at the size of one 3-by-3 panel.
    % ============================================================

    tpl.doubleColumnWidthMM = 170;
    tpl.panelWmm = tpl.doubleColumnWidthMM / 3;
    tpl.panelHmm = tpl.doubleColumnWidthMM / 3;

    tpl.panelWcm = tpl.panelWmm / 10;
    tpl.panelHcm = tpl.panelHmm / 10;

    % Single-y-axis KM plot: reserve space for the long y-axis label.
    tpl.axesPosition = [0.25, 0.22, 0.69, 0.68];

    % Fonts.
    tpl.fontName = 'Arial';
    tpl.tickFontSize = 7.0;
    tpl.labelFontSize = 8.0;

    % Axes.
    tpl.axisLineWidth = 0.70;
    tpl.tickLength = [0.010, 0.010];
    tpl.tickDir = 'out';

    % Curves.
    tpl.kmLineWidth = 1.20;

    % Grid.
    tpl.showYGrid = true;
    tpl.gridAlpha = 0.10;
    tpl.gridLineStyle = '-';

    % legend
    tpl.legendFontSize = 6.2;
    tpl.legendItemTokenSize = [10, 6];

    % Export.
    tpl.renderer = 'painters';
end


function fig = new_single_panel_figure(tpl)
    fig = figure( ...
        'Color', 'w', ...
        'Units', 'centimeters', ...
        'Position', [2, 2, tpl.panelWcm, tpl.panelHcm], ...
        'Renderer', tpl.renderer);

    set(fig, 'PaperUnits', 'centimeters');
    set(fig, 'PaperSize', [tpl.panelWcm, tpl.panelHcm]);
    set(fig, 'PaperPosition', [0, 0, tpl.panelWcm, tpl.panelHcm]);
    set(fig, 'PaperPositionMode', 'manual');

    set(fig, 'DefaultAxesFontName', tpl.fontName);
    set(fig, 'DefaultTextFontName', tpl.fontName);
end


function apply_km_axis_template(ax, tpl)
    ax.Units = 'normalized';
    ax.Position = tpl.axesPosition;

    ax.Box = 'off';
    ax.LineWidth = tpl.axisLineWidth;
    ax.FontName = tpl.fontName;
    ax.FontSize = tpl.tickFontSize;
    ax.TickDir = tpl.tickDir;
    ax.TickLength = tpl.tickLength;

    ax.XMinorTick = 'off';
    ax.YMinorTick = 'off';

    ax.XColor = 'k';
    ax.YColor = 'k';

    grid(ax, 'off');
    ax.XGrid = 'off';

    if tpl.showYGrid
        ax.YGrid = 'on';
        ax.GridAlpha = tpl.gridAlpha;
        ax.GridLineStyle = tpl.gridLineStyle;
        ax.GridColor = [0, 0, 0];
    else
        ax.YGrid = 'off';
    end

    ax.XLabel.FontName = tpl.fontName;
    ax.XLabel.FontSize = tpl.labelFontSize;
    ax.XLabel.FontWeight = 'normal';
    ax.XLabel.Color = 'k';

    ax.YLabel.FontName = tpl.fontName;
    ax.YLabel.FontSize = tpl.labelFontSize;
    ax.YLabel.FontWeight = 'normal';
    ax.YLabel.Color = 'k';
end


function apply_legend_template(lgd, tpl)
    if isempty(lgd) || ~isvalid(lgd)
        return;
    end

    lgd.FontName = tpl.fontName;
    lgd.FontSize = tpl.legendFontSize;
    lgd.Box = 'off';

    try
        lgd.ItemTokenSize = tpl.legendItemTokenSize;
    catch
    end
end


function export_pdf(fig, filename)
    try
        exportgraphics(fig, filename, ...
            'ContentType', 'vector', ...
            'BackgroundColor', 'white');
    catch
        set(fig, 'Renderer', 'painters');
        print(fig, filename, '-dpdf', '-painters');
    end
end


function step = choose_tick_step(tmax)
    if tmax <= 10
        step = 2;
    elseif tmax <= 25
        step = 5;
    elseif tmax <= 60
        step = 10;
    else
        step = 20;
    end
end


function medianTime = km_median_time(tKM, SKM)
    idx = find(SKM <= 0.5, 1, 'first');

    if isempty(idx)
        medianTime = nan;
    else
        medianTime = tKM(idx);
    end
end


function T = km_plot_table(tKM, SKM, analysisName, groupName)
    tKM = tKM(:);
    SKM = SKM(:);
    nRows = numel(tKM);

    Analysis = repmat(string(analysisName), nRows, 1);
    Group = repmat(string(groupName), nRows, 1);
    PointIndex = (1:nRows).';
    TimeYear = tKM;
    SurvivalProbability = SKM;
    RemainingFreePercent = 100 * SKM;

    T = table( ...
        Analysis, Group, PointIndex, TimeYear, ...
        SurvivalProbability, RemainingFreePercent);
end


function T = km_life_table(times, eventFlag, Tmax, analysisName, groupName)
    % Create a KM life table at every observed event or censoring time.
    % The exported table includes numbers at risk, events, censoring,
    % survival estimates, Greenwood standard errors, and 95% confidence
    % intervals. Survival is updated for events before same-time censoring.

    times = times(:);
    eventFlag = eventFlag(:);

    valid = isfinite(times) & isfinite(eventFlag);
    times = times(valid);
    eventFlag = logical(eventFlag(valid));

    if isempty(times)
        timeline = 0;
        numberAtRisk = 0;
        numberEvents = 0;
        numberCensored = 0;
        survivalProbability = nan;
        greenwoodSE = nan;
        ci95Lower = nan;
        ci95Upper = nan;
    else
        times = min(max(times, 0), Tmax);
        observedTimes = unique(times(times > 0));
        timeline = [0; observedTimes];

        nRows = numel(timeline);
        numberAtRisk = zeros(nRows, 1);
        numberEvents = zeros(nRows, 1);
        numberCensored = zeros(nRows, 1);
        survivalProbability = ones(nRows, 1);
        greenwoodSE = zeros(nRows, 1);
        ci95Lower = ones(nRows, 1);
        ci95Upper = ones(nRows, 1);

        numberAtRisk(1) = numel(times);
        currentSurvival = 1;
        greenwoodSum = 0;

        for i = 2:nRows
            ti = timeline(i);
            nRisk = sum(times >= ti);
            dEvent = sum(times == ti & eventFlag);
            nCensor = sum(times == ti & ~eventFlag);

            numberAtRisk(i) = nRisk;
            numberEvents(i) = dEvent;
            numberCensored(i) = nCensor;

            if nRisk > 0 && dEvent > 0
                currentSurvival = currentSurvival * (1 - dEvent / nRisk);

                if nRisk > dEvent
                    greenwoodSum = greenwoodSum + ...
                        dEvent / (nRisk * (nRisk - dEvent));
                end
            end

            survivalProbability(i) = currentSurvival;

            if currentSurvival <= 0
                greenwoodSE(i) = 0;
            else
                greenwoodSE(i) = currentSurvival * sqrt(greenwoodSum);
            end

            ci95Lower(i) = max(0, currentSurvival - 1.96 * greenwoodSE(i));
            ci95Upper(i) = min(1, currentSurvival + 1.96 * greenwoodSE(i));
        end
    end

    nRows = numel(timeline);
    Analysis = repmat(string(analysisName), nRows, 1);
    Group = repmat(string(groupName), nRows, 1);
    TimeYear = timeline;
    NumberAtRisk = numberAtRisk;
    NumberOfEvents = numberEvents;
    NumberCensored = numberCensored;
    SurvivalProbability = survivalProbability;
    RemainingFreePercent = 100 * survivalProbability;
    GreenwoodStandardError = greenwoodSE;
    CI95Lower = ci95Lower;
    CI95Upper = ci95Upper;

    T = table( ...
        Analysis, Group, TimeYear, NumberAtRisk, NumberOfEvents, ...
        NumberCensored, SurvivalProbability, RemainingFreePercent, ...
        GreenwoodStandardError, CI95Lower, CI95Upper);
end


%% ============================================================
%% ======================== Simulation helper functions ===========================

function p = draw_individual_parameters(p_base)
    p = p_base;

    % D_diff is not sampled and remains fixed at the baseline value of 60
    % for every patient. The remaining sampled parameters use the CV values
    % listed below.
    varSpec = {
        'rhoe',      0.1,   0.70,   1.35
        'ar',        0.1,   0.70,   1.35
        'ae0',       0.001,   0.75,   1.30
        'aed',       0.1,   0.70,   1.35
        'rhod',      0.9,   0.10,  10.00
        'dd',        0.1,   0.7,   1.35
        'age',       0.10,   0.7,   1.35
        'ag',        0.1,   0.7,   1.35
        'dg',        0.001,   0.7,   1.35
    };

    for k = 1:size(varSpec, 1)
        name = varSpec{k, 1};
        cv = varSpec{k, 2};
        minF = varSpec{k, 3};
        maxF = varSpec{k, 4};

        fold = lognormal_fold(cv, minF, maxF);
        p.(name) = p_base.(name) * fold;
    end
end


function fold = lognormal_fold(cv, minFold, maxFold)
    sigma = sqrt(log(1 + cv^2));
    mu = -0.5 * sigma^2;
    fold = exp(mu + sigma * randn);
    fold = min(max(fold, minFold), maxFold);
end


function [terminalTimeYear, isCensoredTerminal, ...
          D1pctOnsetYear, analysisTimeYear, isCensoredAfterD1pct, ...
          nRelapseFirst2yr, nRelapseAfterD1pct, hasConfirmedD1pct] = ...
          simulate_one_patient_dual_KM(p, X0, cfg)

    dt = cfg.dt;
    nSteps = ceil(cfg.Tmax_day / dt);

    x = X0(:);

    % relapse storage
    maxRelapseStore = ceil(cfg.Tmax_day / cfg.relapse_min_gap_day) + 50;
    relapseDays = nan(maxRelapseStore, 1);
    nRelapseAll = 0;
    lastRelapseDay = -inf;

    % Detection of the D > 1% C_D time origin.
    D1pctCandidateActive = false;
    D1pctCandidateDay = nan;
    D1pctCandidateD = nan;
    hasConfirmedD1pct = false;
    D1pctOnsetDay = nan;

    % sustained high-damage state endpoint
    highDamageDetected = false;
    highDamageEventDay = cfg.Tmax_day;

    % Rolling window used to assess high-damage-state stability.
    highDamageTimes = [];
    highDamageDs = [];
    nextHighDamageSampleDay = 0;

    Eprev = x(1);

    for step = 1:nSteps
        tNow = step * dt;

        % -------------------------
        % SDE: noise only on E
        % -------------------------
        noiseVal = sqrt(2 * p.D_diff * dt) * randn;
        noiseVec = [noiseVal; 0; 0; 0];

        f1 = ms_drift_qssa(x, p);
        xPred = x + dt * f1 + noiseVec;
        xPred = max(xPred, 1e-9);

        f2 = ms_drift_qssa(xPred, p);
        x = x + 0.5 * dt * (f1 + f2) + noiseVec;
        x = max(x, 1e-9);

        E = x(1);
        D = x(3);

        % -------------------------
        % relapse counting
        % -------------------------
        crossedUp = (Eprev < cfg.relapse_E_threshold) && (E >= cfg.relapse_E_threshold);
        enoughGap = (tNow - lastRelapseDay) >= cfg.relapse_min_gap_day;

        if crossedUp && enoughGap
            nRelapseAll = nRelapseAll + 1;
            lastRelapseDay = tNow;

            if nRelapseAll > numel(relapseDays)
                relapseDays = [relapseDays; nan(maxRelapseStore, 1)]; %#ok<AGROW>
            end

            relapseDays(nRelapseAll) = tNow;
        end

        Eprev = E;

        % -------------------------
        % D > 1% C_D candidate:
        % D > 0.01*C_D and confirmed after 1 year of net increase
        % -------------------------
        if ~hasConfirmedD1pct
            if D >= cfg.D_1pct_threshold
                if ~D1pctCandidateActive
                    D1pctCandidateActive = true;
                    D1pctCandidateDay = tNow;
                    D1pctCandidateD = D;
                else
                    elapsed = tNow - D1pctCandidateDay;

                    if elapsed >= cfg.D_1pct_confirm_day
                        netIncreaseOK = D > D1pctCandidateD * ...
                            (1 + cfg.D_1pct_min_net_increase_frac);

                        if cfg.require_positive_D_drift_at_confirm
                            fNow = ms_drift_qssa(x, p);
                            driftOK = fNow(3) > 0;
                        else
                            driftOK = true;
                        end

                        if netIncreaseOK && driftOK
                            hasConfirmedD1pct = true;
                            D1pctOnsetDay = D1pctCandidateDay;
                        else
                            D1pctCandidateActive = false;
                            D1pctCandidateDay = nan;
                            D1pctCandidateD = nan;
                        end
                    end
                end
            else
                D1pctCandidateActive = false;
                D1pctCandidateDay = nan;
                D1pctCandidateD = nan;
            end
        end

        % -------------------------
        % Sustained high-damage state endpoint
        %
        % Criteria:
        %   1) D >= 0.5*C_D
        %   2) D remains above the threshold throughout a 1-year window
        %   3) max(D)-min(D) <= range_tol
        %   4) abs(D_end-D_start) <= net_tol
        % -------------------------
        if ~highDamageDetected
            if D < cfg.D_high_damage_threshold
                highDamageTimes = [];
                highDamageDs = [];
                nextHighDamageSampleDay = tNow;
            else
                if isempty(highDamageTimes)
                    highDamageTimes = tNow;
                    highDamageDs = D;
                    nextHighDamageSampleDay = tNow + cfg.high_damage_sample_day;
                elseif tNow >= nextHighDamageSampleDay
                    highDamageTimes(end+1, 1) = tNow; %#ok<AGROW>
                    highDamageDs(end+1, 1) = D;       %#ok<AGROW>
                    nextHighDamageSampleDay = nextHighDamageSampleDay + cfg.high_damage_sample_day;
                end

                if ~isempty(highDamageTimes)
                    windowIdx = highDamageTimes >= (tNow - cfg.high_damage_stable_day);
                    tWin = highDamageTimes(windowIdx);
                    dWin = highDamageDs(windowIdx);

                    if numel(tWin) >= 3
                        windowDurationOK = (tWin(end) - tWin(1)) >= ...
                            (cfg.high_damage_stable_day - cfg.high_damage_sample_day);

                        if windowDurationOK
                            rangeOK = (max(dWin) - min(dWin)) <= ...
                                cfg.high_damage_range_frac * p.Cd;

                            netChangeOK = abs(dWin(end) - dWin(1)) <= ...
                                cfg.high_damage_net_change_frac * p.Cd;

                            if rangeOK && netChangeOK
                                highDamageDetected = true;

                                % Record the start of the qualifying stability
                                % window as the event time, not the confirmation time.
                                highDamageEventDay = tWin(1);
                            end
                        end
                    end

                    keepIdx = highDamageTimes >= (tNow - cfg.high_damage_stable_day - ...
                        2 * cfg.high_damage_sample_day);

                    highDamageTimes = highDamageTimes(keepIdx);
                    highDamageDs = highDamageDs(keepIdx);
                end
            end
        end

        % -------------------------
        % Stopping logic.
        % Once the endpoint has been detected, D > 1% C_D has been confirmed,
        % and the 2-year relapse window for Figure 1 is complete, all
        % information required for both figures has been collected.
        % -------------------------
        if cfg.stop_after_endpoint && highDamageDetected && hasConfirmedD1pct && ...
                tNow >= cfg.early_relapse_window_day
            break;
        end
    end

    relapseDays = relapseDays(1:nRelapseAll);

    % =========================
    % Figure 1: disease onset to terminal endpoint.
    % =========================
    if highDamageDetected
        terminalEndDay = highDamageEventDay;
        isCensoredTerminal = false;
    else
        terminalEndDay = cfg.Tmax_day;
        isCensoredTerminal = true;
    end

    terminalTimeYear = terminalEndDay / 365.25;
    nRelapseFirst2yr = sum(relapseDays >= 0 & ...
        relapseDays <= cfg.early_relapse_window_day);

    % =========================
    % Figure 2: D > 1% C_D to terminal endpoint.
    % =========================
    if ~hasConfirmedD1pct
        D1pctOnsetYear = nan;
        analysisTimeYear = nan;
        isCensoredAfterD1pct = true;
        nRelapseAfterD1pct = nan;
        return;
    end

    D1pctOnsetYear = D1pctOnsetDay / 365.25;

    if highDamageDetected && highDamageEventDay >= D1pctOnsetDay
        analysisEndDay = highDamageEventDay;
        isCensoredAfterD1pct = false;
    else
        analysisEndDay = cfg.Tmax_day;
        isCensoredAfterD1pct = true;
    end

    nRelapseAfterD1pct = sum(relapseDays >= D1pctOnsetDay & relapseDays <= analysisEndDay);
    analysisTimeYear = (analysisEndDay - D1pctOnsetDay) / 365.25;
end


function f = ms_drift_qssa(x, p)
    E = x(1);
    R = x(2);
    D = x(3);
    G = x(4);

    % P: quasi-steady state of DAMPs/mtDNA.
    Bp = p.dp * p.Kp + p.deltap * G - p.ap * D;
    discP = max(Bp^2 + 4 * p.dp * p.ap * p.Kp * D, 0);
    P = (-Bp + sqrt(discP)) / (2 * p.dp);

    % S: quasi-steady state of ROS/H2O2.
    S = (p.asd * D + p.asg * G) / p.ds;

    % E/R fast immune subsystem
    dEdt = p.ae0 + p.aed * D ...
        + p.rhoe * E^2 * (1 - E / p.Ce) ...
        - p.deltae * E * R;

    dRdt = p.ar * E - p.dr * R;

    % D/G slow subsystem
    dDdt = (p.rhod * S * D * (1 - D / p.Cd) - p.dd * D) * p.sca;

    dGdt = (p.ag * (P / (p.Kp + P)) * G ...
        + p.age * E ...
        - p.dg * G) * p.sca;

    f = [dEdt; dRdt; dDdt; dGdt];
end


function [tKM, SKM] = km_curve_manual(times, eventFlag, Tmax)
    % eventFlag = true indicates an endpoint event.
    % times     = event or censoring times.

    times = times(:);
    eventFlag = eventFlag(:);

    valid = isfinite(times) & isfinite(eventFlag);
    times = times(valid);
    eventFlag = eventFlag(valid);

    if isempty(times)
        tKM = [0; Tmax];
        SKM = [1; 1];
        return;
    end

    eventTimes = unique(times(eventFlag));

    if isempty(eventTimes)
        tKM = [0; Tmax];
        SKM = [1; 1];
        return;
    end

    tKM = 0;
    SKM = 1;

    S = 1;

    for i = 1:numel(eventTimes)
        ti = eventTimes(i);

        nRisk = sum(times >= ti);
        dEvent = sum(times == ti & eventFlag);

        if nRisk > 0
            S = S * (1 - dEvent / nRisk);
        end

        tKM(end+1, 1) = ti; %#ok<AGROW>
        SKM(end+1, 1) = S;  %#ok<AGROW>
    end

    if tKM(end) < Tmax
        tKM(end+1, 1) = Tmax;
        SKM(end+1, 1) = SKM(end);
    end
end