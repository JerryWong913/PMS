function ms_fig2d
% ============================================================
% Unified-style stochastic MS time-series panel
%
% This panel is somewhat unusual:
% The upper and lower small plots are treated as "one subplot"
% Overall canvas = 8.5 cm × 6.0 cm
% Consistent with the preceding Python phase-space plot
%
% Upper plot: Effector T cells E, orange #D55E00
% Lower plot: Regulatory T cells R, blue #0072B2
%
% Stochastic algorithm:
% Fixed-step stochastic Heun method
%
% Boundary conditions:
% Reflecting boundaries at both E = 0 and R = 0
% ============================================================

    %% =========================
    % 0. Style template
    %% =========================
    S = ms_plot_style();

    %% =========================
    % 1. Parameter definitions
    % Specify the final parameters directly; sc is no longer used
    %% =========================
    p.dr     = 0.066;
    p.Ce     = 30000;
    p.ar     = 0.0042;
    p.ae0    = 10;

    % Original parameters:
    % rhoe   = 4.5e-5 × 50 = 0.00225
    % deltae = 1.44e-3 × 50 = 0.072
    p.rhoe   = 0.00225;
    p.deltae = 0.072;

    %% =========================
    % 2. Simulation configuration
    %% =========================
    T_total = 600;        % days
    dt      = 0.01;       % Fixed time step
    tspan   = 0:dt:T_total;

    E0 = 200;
    R0 = 12;
    X0 = [E0; R0];

    %% =========================
    % 3. Noise intensity
    %% =========================
    D = [85; 0];

    %% =========================
    % 4. Solution
    %% =========================
    rng('shuffle');

    odefun = @(t, x) ms_drift(t, x, p);

    % Fixed-step stochastic Heun method with reflecting boundaries at zero
    [t, X] = sde_fixed_step_reflecting( ...
        odefun, tspan, X0, D);

    E = X(:,1);
    R = X(:,2);

    % This is only for display on logarithmic axes;
    % the numerical simulation itself uses true reflecting boundaries at zero.
    E_plot = max(E, 1e-9);
    R_plot = max(R, 1e-9);

    time_month = t / 30;

    %% =========================
    % 5. Colors
    % Orange in the upper plot = Python T_r nullcline
    % Blue in the lower plot = Python T_e nullcline
    %% =========================
    colE = S.col.orange;
    colR = S.col.blue;

    %% =========================
    % 6. Figure setup
    %% =========================
    fig = figure( ...
        'Color', 'w', ...
        'Units', 'centimeters', ...
        'Position', ...
        [3, 3, S.fig.phase_width_cm, S.fig.phase_height_cm] ...
    );

    set(fig, 'DefaultAxesFontName', S.font.name);
    set(fig, 'DefaultTextFontName', S.font.name);
    set(fig, 'PaperPositionMode', 'auto');

    % Manually control the positions of the two axes:
    % This makes it easier than tiledlayout to keep the overall panel dimensions consistent
    left    = 0.20;
    width   = 0.74;
    h_ax    = 0.335;
    gap     = 0.075;
    bottom2 = 0.16;
    bottom1 = bottom2 + h_ax + gap;

    ax1 = axes( ...
        'Parent', fig, ...
        'Position', [left, bottom1, width, h_ax]);

    ax2 = axes( ...
        'Parent', fig, ...
        'Position', [left, bottom2, width, h_ax]);

    %% =========================
    % 7. Upper plot: Effector T cells
    %% =========================
    hold(ax1, 'on');

    plot(ax1, time_month, E_plot, ...
        '-', ...
        'Color', colE, ...
        'LineWidth', S.lw.timeseries);

    set(ax1, 'YScale', 'log');

    xlim(ax1, [0, T_total/30]);
    ylim(ax1, [1e-1, 1e5]);

    yticks(ax1, [1e-1, 1e1, 1e3, 1e5]);
    xticks(ax1, 0:5:20);

    % Hide x tick labels in the upper plot to avoid crowding the lower plot
    ax1.XTickLabel = [];

    ylabel(ax1, 'Effector T cells (\muL^{-1})', ...
        'FontName', S.font.name, ...
        'FontSize', S.fs.axis_label);

    style_time_axis(ax1, S, true);

    %% =========================
    % 8. Lower plot: Regulatory T cells
    %% =========================
    hold(ax2, 'on');

    plot(ax2, time_month, R_plot, ...
        '-', ...
        'Color', colR, ...
        'LineWidth', S.lw.timeseries);

    set(ax2, 'YScale', 'log');

    xlim(ax2, [0, T_total/30]);
    ylim(ax2, [1e0, 1e3]);

    yticks(ax2, [1e0, 1e1, 1e2, 1e3]);
    xticks(ax2, 0:5:20);

    xlabel(ax2, 'Time (month)', ...
        'FontName', S.font.name, ...
        'FontSize', S.fs.axis_label);

    ylabel(ax2, 'Regulatory T cells (\muL^{-1})', ...
        'FontName', S.font.name, ...
        'FontSize', S.fs.axis_label);

    style_time_axis(ax2, S, true);

    %% =========================
    % 9. Export
    %% =========================
    exportgraphics( ...
        fig, ...
        'MS_Tcell_timeseries_unified_style.pdf', ...
        'ContentType', 'vector');

    exportgraphics( ...
        fig, ...
        'MS_Tcell_timeseries_unified_style.png', ...
        'Resolution', S.fig.export_dpi);

    %% ============================================================
    %% Local functions
    %% ============================================================

    function dX = ms_drift(~, x, p)
        E = x(1);
        R = x(2);

        dE = p.ae0 ...
            + p.rhoe * E^2 * (1 - E/p.Ce) ...
            - p.deltae * E * R;

        dR = p.ar * E ...
            - p.dr * R;

        dX = [dE; dR];
    end

    function [t, X] = sde_fixed_step_reflecting( ...
            odefun, tspan, X0, D)
        % ========================================================
        % Fixed-step stochastic Heun method
        %
        % dx = f(x,t)dt + sqrt(2D)dW
        %
        % Use reflecting boundaries at E = 0 and R = 0:
        % If x < 0 after a discrete update, set x = -x.
        % ========================================================

        t = tspan';

        n         = length(X0);
        num_steps = length(tspan);

        X = zeros(num_steps, n);
        X(1,:) = reflect_at_zero(X0(:))';

        x_curr = reflect_at_zero(X0(:));

        for i = 1:num_steps-1
            % Fixed step size, determined by the uniformly spaced input tspan
            h = t(i+1) - t(i);

            % Use the same stochastic increment for both prediction and correction
            dW = sqrt(h) .* randn(n,1);
            noise = sqrt(2 .* D(:)) .* dW;

            % Drift at the current point
            f1 = odefun(t(i), x_curr);

            % -------------------------
            % Predictor
            % -------------------------
            x_predict_raw = x_curr ...
                + h .* f1 ...
                + noise;

            % Apply the reflecting boundary at zero to the predicted point
            x_predict = reflect_at_zero(x_predict_raw);

            % Drift at the predicted point
            f2 = odefun(t(i+1), x_predict);

            % -------------------------
            % Corrector
            % -------------------------
            x_next_raw = x_curr ...
                + 0.5 .* h .* (f1 + f2) ...
                + noise;

            % Apply the reflecting boundary at zero to the corrected result
            x_curr = reflect_at_zero(x_next_raw);

            X(i+1,:) = x_curr';
        end
    end

    function x_reflected = reflect_at_zero(x)
        % Specular reflecting boundary at zero:
        %
        % x >= 0: retain the original value
        % x <  0: map to -x
        %
        % For a variable with only the lower boundary x = 0, abs(x) implements specular reflection.
        x_reflected = abs(x);
    end

    function style_time_axis(ax, S, use_y_grid)
        ax.Box = 'off';
        ax.LineWidth = S.lw.axis;
        ax.FontName = S.font.name;
        ax.FontSize = S.fs.tick;
        ax.TickDir = S.tick.direction;
        ax.TickLength = S.tick.major_len;

        ax.XMinorTick = 'off';
        ax.YMinorTick = 'off';

        ax.TickLabelInterpreter = 'tex';

        ax.XGrid = 'off';

        if use_y_grid
            ax.YGrid = 'off';
            ax.GridAlpha = S.grid.alpha;
            ax.GridLineStyle = S.grid.style;
            ax.GridColor = S.grid.color;
        else
            ax.YGrid = 'off';
        end

        ax.Layer = 'top';
    end
end
