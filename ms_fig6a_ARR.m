%% MS 40-Year Cohort Evolution: Comparison of 1,000 Stochastic Trajectories with Clinical Data
% Four-variable model with physical units
%
% Revision goals:
% 1. Use the dimensions of one panel in a 3-by-3 figure layout:
%    double-column width = 170 mm; single-panel width = 170/3 mm.
% 2. Control lines, axes, ticks, fonts, and legend through template functions.
% 3. Export the figure as a PDF.
% 4. Export plotted time-series data and individual annual relapse counts to Excel.
% 5. Preserve the original parameters, SDE, spike-detection, and data-import logic.

clear; clc; close all;

%% ============================================================
%% 0. Plotting template
%% ============================================================
tpl = ms_plot_template();

%% ============================================================
%% 1. Import clinical data from Excel
%% ============================================================
try
    data_exp = readtable('ARR.xlsx');
    data_err = readtable('ARR_err.xlsx');

    % Extract variables
    t_exp = data_exp.t;   % Years since disease onset (1-40)
    y_exp = data_exp.y;   % Mean ARR
    y_err = data_err.y;   % SEM for the error bars

    fprintf('Clinical data imported successfully: %d annual observations.\n', length(t_exp));
catch ME
    error(['Failed to read the input files. Confirm that ARR.xlsx and ARR_err.xlsx ' ...
           'are in the current folder and contain columns named t and y.\n' ...
           'Error message: %s'], ME.message);
end

%% ============================================================
%% 2. Simulation and parallel-computing settings
%% ============================================================
num_trials = 1000;            % Number of simulated patients
years_total = 40;             % Total simulation duration in years
days_per_year = 365;
t_end = years_total * days_per_year;
dt = 0.01;                    % Time step in days
tspan = 0 : dt : t_end;

% Initial state [E, R, D, G]
X0 = [2500, 15, 10, 18000];

% Start a parallel pool if one is not already running
if isempty(gcp('nocreate'))
    parpool('local');
end

%% ============================================================
%% 3. Baseline parameters
%% ============================================================
p.Ce = 30000;
p.Cd = 1200000;

p.ae0 = 10;
p.aed_base = 0.07;
p.rhoe = 0.00225*0.95;
p.deltae = 0.072;
p.ar = 0.0042;
p.dr = 0.066;

sc = 6;
sc1 = 0.02;
sc2 = 0.02;

p.ds = 60000;
p.Ks = 50;
p.deltas = 0.0004;
p.asg = 0.3;
p.asd = 0.006;

p.dp = 4;
p.Kp = 50;
p.deltap = 0.0133;
p.ap = 0.00183;

p.rhod = 0.003;
p.dd = 0.0012;

p.ag = 0.01;
p.age = 2.2;
p.dg = 0.003;

p.D_diff = 60;       % Diffusion noise intensity applied to E

all_yearly_counts = zeros(num_trials, years_total);

fprintf('Starting %d parallel cohort simulations...\n', num_trials);
tic;

%% ============================================================
%% 4. Main parfor loop
%% ============================================================
parfor trial = 1:num_trials
    % Assign an independent parameter structure to each simulated patient
    lp = p;
    lp.aed = p.aed_base;

    % Solve the SDE system
    [t_vec, X] = sde_qssa_solver(tspan, X0, lp);

    % Detect acute bursts in E
    [~, spike_positions] = detect_spikes_silent(X(:, 1), 5, 30 / dt);

    if ~isempty(spike_positions)
        s_times = t_vec(spike_positions);
        y_bins = ceil(s_times / days_per_year);
        y_bins(y_bins > years_total) = years_total;

        trial_vec = zeros(1, years_total);

        for idx = 1:length(y_bins)
            trial_vec(y_bins(idx)) = trial_vec(y_bins(idx)) + 1;
        end

        all_yearly_counts(trial, :) = trial_vec;
    end
end

fprintf('Simulation completed in %.2f seconds.\n', toc);

%% ============================================================
%% 5. Summary statistics
%% ============================================================
ARR_sim_mean = mean(all_yearly_counts, 1);
ARR_sim_sem  = std(all_yearly_counts, 0, 1) / sqrt(num_trials);

%% ============================================================
%% 6. Export time-series data to Excel
%% ============================================================
output_excel = 'MS_ARR_QSSA_time_series.xlsx';

simulation_time_series = table( ...
    (1:years_total)', ...
    ARR_sim_mean(:), ...
    ARR_sim_sem(:), ...
    ARR_sim_mean(:) - ARR_sim_sem(:), ...
    ARR_sim_mean(:) + ARR_sim_sem(:), ...
    'VariableNames', { ...
        'Year', ...
        'Simulation_Mean_ARR', ...
        'Simulation_SEM', ...
        'Simulation_Lower_1SEM', ...
        'Simulation_Upper_1SEM'});

clinical_time_series = table( ...
    t_exp(:), ...
    y_exp(:), ...
    y_err(:), ...
    'VariableNames', { ...
        'Year', ...
        'Clinical_Mean_ARR', ...
        'Clinical_SEM'});

arr_time_series = outerjoin( ...
    simulation_time_series, ...
    clinical_time_series, ...
    'Keys', 'Year', ...
    'MergeKeys', true, ...
    'Type', 'full');
arr_time_series = sortrows(arr_time_series, 'Year');

year_columns = cellstr(compose('Year_%02d', 1:years_total));
individual_annual_counts = array2table( ...
    all_yearly_counts, ...
    'VariableNames', year_columns);
individual_annual_counts = addvars( ...
    individual_annual_counts, ...
    (1:num_trials)', ...
    'Before', 1, ...
    'NewVariableNames', 'Trial');

if isfile(output_excel)
    delete(output_excel);
end

writetable(arr_time_series, output_excel, 'Sheet', 'ARR_Time_Series');
writetable(individual_annual_counts, output_excel, 'Sheet', 'Individual_Counts');

fprintf('Time-series data exported to Excel: %s\n', output_excel);

%% ============================================================
%% 7. Colors
%% ============================================================
col_sim  = [0.78, 0.16, 0.16];   % Dark red
col_band = [0.93, 0.63, 0.63];   % Light red shading
col_exp  = [0.12, 0.30, 0.55];   % Dark blue

%% ============================================================
%% 8. Plot one panel and export it as a PDF
%% ============================================================
fig = new_single_panel_figure(tpl);
ax = axes(fig);
hold(ax, 'on');

% -------- Simulation: mean curve with a semitransparent error band --------
H_sim = plot_shaded_error(ax, ...
    1:years_total, ...
    ARR_sim_mean, ...
    ARR_sim_sem, ...
    col_sim, ...
    col_band, ...
    tpl);

% -------- Clinical data: blue circles with thin error bars --------
H_exp = errorbar(ax, t_exp, y_exp, y_err, 'o', ...
    'Color', col_exp, ...
    'MarkerEdgeColor', col_exp, ...
    'MarkerFaceColor', 'w', ...
    'MarkerSize', tpl.markerSize, ...
    'LineWidth', tpl.errorbarLineWidth, ...
    'CapSize', tpl.errorbarCapSize);

% -------- Axis settings --------
xlim(ax, [0, years_total]);
ylim(ax, [0, 1.4]);

xticks(ax, 0:10:40);
yticks(ax, 0:0.2:1.4);

xlabel(ax, 'Disease duration (years)');
ylabel(ax, 'Annualized relapse rate, ARR (events year^{-1})');

apply_axis_template(ax, tpl);

% -------- Legend --------
lgd = legend(ax, [H_sim.mainLine, H_exp], ...
    {'Simulation', 'Clinical data'}, ...
    'Location', 'northeast', ...
    'Box', 'off');

apply_legend_template(lgd, tpl);

hold(ax, 'off');

% -------- Export PDF --------
export_pdf(fig, 'MS_ARR_QSSA_vs_clinical_panel.pdf');

fprintf('PDF exported: MS_ARR_QSSA_vs_clinical_panel.pdf\n');


%% ============================================================
%% ===================== Plotting template functions =====================
%% ============================================================

function tpl = ms_plot_template()
    % ============================================================
    % Unified MATLAB plotting template
    %
    % Double-column width = 170 mm
    % Width of one panel in a 3-by-3 figure layout = 170/3 mm
    % ============================================================

    tpl.doubleColumnWidthMM = 170;
    tpl.panelWmm = tpl.doubleColumnWidthMM / 3;
    tpl.panelHmm = tpl.doubleColumnWidthMM / 3;

    tpl.panelWcm = tpl.panelWmm / 10;
    tpl.panelHcm = tpl.panelHmm / 10;

    % Axes position within the figure
    % A single-y-axis panel can be slightly wider than a dual-y-axis panel
    tpl.axesPosition = [0.22, 0.22, 0.70, 0.68];

    % Fonts
    tpl.fontName = 'Arial';
    tpl.tickFontSize = 7.0;
    tpl.labelFontSize = 8.0;

    % Legend
    tpl.legendFontSize = 6.2;
    tpl.legendItemTokenSize = [10, 6];

    % Axes and ticks
    tpl.axisLineWidth = 0.70;
    tpl.tickLength = [0.010, 0.010];
    tpl.tickDir = 'out';

    % Curves and markers
    tpl.lineWidth = 0.90;
    tpl.bandEdgeLineWidth = 0.45;
    tpl.errorbarLineWidth = 0.75;
    tpl.markerSize = 3.6;
    tpl.errorbarCapSize = 2.8;

    % Grid
    tpl.showYGrid = true;
    tpl.gridAlpha = 0.10;
    tpl.gridLineStyle = '-';

    % Export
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


function apply_axis_template(ax, tpl)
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

    % Grid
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

    % Labels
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


function H = plot_shaded_error(ax, x, y, err, lineColor, bandColor, tpl)
    x = x(:)';
    y = y(:)';
    err = err(:)';

    upper = y + err;
    lower = y - err;

    Xpatch = [x, fliplr(x)];
    Ypatch = [upper, fliplr(lower)];

    H.patch = patch(ax, Xpatch, Ypatch, bandColor, ...
        'EdgeColor', 'none', ...
        'FaceAlpha', 0.30, ...
        'HandleVisibility', 'off');

    H.edge(1) = plot(ax, x, upper, '-', ...
        'Color', bandColor, ...
        'LineWidth', tpl.bandEdgeLineWidth, ...
        'HandleVisibility', 'off');

    H.edge(2) = plot(ax, x, lower, '-', ...
        'Color', bandColor, ...
        'LineWidth', tpl.bandEdgeLineWidth, ...
        'HandleVisibility', 'off');

    H.mainLine = plot(ax, x, y, '-', ...
        'Color', lineColor, ...
        'LineWidth', tpl.lineWidth);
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


%% ============================================================
%% ===================== Core computational functions ====================
%% ============================================================

function f = ms_drift(x, p)
    E = x(1);
    R = x(2);
    D = x(3);
    G = x(4);

    % Quasi-steady-state approximation for P
    Bp = p.dp * p.Kp + p.deltap * G - p.ap * D;
    P = (-Bp + sqrt(Bp^2 + 4 * p.dp * p.ap * p.Kp * D)) / (2 * p.dp);

    % Quasi-steady-state approximation for S
    S = (p.asd * D + p.asg * G) / p.ds;

    % ODEs
    dEdt = p.ae0 + p.aed * D ...
        + p.rhoe * E^2 * (1 - E / p.Ce) ...
        - p.deltae * E * R;

    dRdt = p.ar * E - p.dr * R;

    sca  = 1;

    dDdt = (p.rhod * S * D * (1 - D / p.Cd) ...
        - p.dd * D) * sca;

    dGdt = (p.ag * (P / (p.Kp + P)) * G ...
        + p.age * E ...
        - p.dg * G) * sca;

    f = [dEdt; dRdt; dDdt; dGdt];
end


function [t, X] = sde_qssa_solver(tspan, X0, p)
    t = tspan';
    num_steps = length(tspan);

    X = zeros(num_steps, 4);
    X(1, :) = X0;

    x_curr = X0(:);
    Diff_coef = p.D_diff;

    for i = 1 : num_steps - 1
        h = t(i + 1) - t(i);

        % Apply stochastic noise only to E
        noise_val = sqrt(2 * Diff_coef * h) * randn;
        noise_vec = [noise_val; 0; 0; 0];

        % Heun predictor-corrector step
        f1 = ms_drift(x_curr, p);
        x_p = x_curr + h * f1 + noise_vec;
        x_p = max(x_p, 0);

        f2 = ms_drift(x_p, p);
        x_curr = x_curr + 0.5 * h * (f1 + f2) + noise_vec;

        x_curr = max(x_curr, 1e-6);

        X(i + 1, :) = x_curr';
    end
end


function [spike_count, spike_positions] = detect_spikes_silent(data, thresh_mult, min_dist)
    data_detrended = detrend(data);

    th = mean(data_detrended) + thresh_mult * std(data_detrended);
    above = data_detrended > th;

    starts = find(diff([0; above]) == 1);
    spike_positions = zeros(length(starts), 1);

    for i = 1:length(starts)
        s_start = starts(i);
        s_end = find(~above(s_start:end), 1) + s_start - 2;

        if isempty(s_end)
            s_end = length(data_detrended);
        end

        [~, max_idx] = max(data_detrended(s_start:min(s_end, length(data_detrended))));
        spike_positions(i) = s_start + max_idx - 1;
    end

    if ~isempty(spike_positions)
        valid = true(size(spike_positions));

        for i = 2:length(spike_positions)
            if (spike_positions(i) - spike_positions(i - 1)) < min_dist
                valid(i) = false;
            end
        end

        spike_positions = spike_positions(valid);
    end

    spike_count = length(spike_positions);
end




