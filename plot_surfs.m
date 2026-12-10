function [out] = plot_surfs(config)
% Plots 3 response surfaces for MSD
% :: inputs :: 
%      config                 --  struct with fields:
%               H             --  FOM function handle
%               g             --  ROM function handle
%               freqs         --  (optional) custom frequency grid
%               x2            --  (optional) custom param 2 grid
%               fixed_ps      --  (optional) size(3,2) with fixed param values
%               verbose       --  (optional) extra info prints
%               save_fig      --  (optional) save figures
%               save_name     --  (optional) prefix for figure save
%               fig_name      --  (optional) figure name

missing = [~isfield(config,'H'),~isfield(config,'g')];

if any(missing)
    miss_strs = ["H","g"];
    miss_str = miss_strs(missing);
    error("Config is missing field(s) :: %s",join(miss_str,', '))
end

if isfield(config,'fig_name')
    fig_name = config.fig_name;
end

if ~isfield(config,'verbose')
    verbose_ = false;
else
    verbose_ = config.verbose;
end

if ~isfield(config,'save_figs')
    save_ = false;
else
    save_ = config.save_figs;
end

% Provide custom frequency grid 
if ~isfield(config,'freqs')
    x1 = logspace(-2,1,201); 
else
    x1 = config.freqs;
end

% Provide custom sets of fixed validation param points shape (3,2)
if ~isfield(config,'fixed_ps')
    fixed_ps = -1 + 2*rand(3,2);         % default random
else
    fixed_ps = config.fixed_ps;       % custom fixed param values (1 x 2)
end

% Provide custom sencond axis grids
if ~isfield(config,'x2')
    x2 = linspace(-1, 1, 101) + rand(1)/100;
else
    x2 = config.x2;             % custom param grid
end

out = struct();
delta_lbls = ["$\delta_m$","$\delta_k$", "$\delta_d$"];
for idx = 1:3
    fixed_p = fixed_ps(idx,:);
    if verbose_
        fprintf("Progress (%i/3) ... \n",idx)
    end
    rem = setdiff([1,2,3], idx, 'sorted');     % remaining 2 axes
    yaxis_lbl = delta_lbls(idx);
    title_lbls = delta_lbls(rem);

    [X,Y] = meshgrid(x1,x2);
    tab_ref = zeros(numel(x2),numel(x1));
    tab_app1 = zeros(numel(x2),numel(x1));
    p = [0,0,0];
    for ii = 1:numel(x1)
        for jj = 1:numel(x2)
            p(idx) = x2(jj);
            p(rem) = fixed_p;
            param = [1j*x1(ii), p];
            tab_ref(jj,ii)  = config.H(param);
            tab_app1(jj,ii) = config.g(param);
        end
    end
    out(idx).ref = tab_ref;
    out(idx).approx = tab_app1;

    if verbose_ && any(isnan(tab_app1(:)))  
        warning("NaNi in Lagrange")
    end

    tab_ref_db = 20*log10(abs(tab_ref));                 % gain [dB]
    tab_approx_db = 20*log10(abs(tab_app1));
    
    abs_err = abs(tab_ref - tab_app1); 
    rel_err = log10(abs_err ./ abs(tab_ref));               % log relative error

    t1_str = "For " +title_lbls(1) +" = " + num2str(fixed_p(1),3) + ", " +title_lbls(2) +" = "+num2str(fixed_p(2),3);
    if exist('fig_name','var')
        figure("Name", fig_name)
    else 
        figure
    end
    t = tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
    % title(t,t_str,'Interpreter','latex','FontSize',16);
    t1 = nexttile(t); 
    surf(X,Y,tab_approx_db,'EdgeColor','none'), hold on;  grid on
    surf(X,Y,tab_ref_db,'EdgeColor','k','FaceColor','none','LineWidth',0.1)
    view(25,15)
    % scatter3(x1(col_idx),x2(row_idx),tab_approx_db(row_idx,col_idx),'r.') % max error point 
    xlabel('frequency [rad/s]','Interpreter','latex','FontSize',10)
    ylabel(yaxis_lbl,'Interpreter','latex','FontSize',12)
    zlabel('magnitude [dB]','Interpreter','latex','FontSize',10)
    title(t1_str,'Interpreter','latex','FontSize',12)
    zlim([min(tab_ref_db(:)) max(tab_ref_db(:))]), 
    axis tight, 
    set(gca,'xscale','log'), 
    
    t2 = nexttile(t); 
    imagesc(rel_err,'XData',x1,'YData',x2)
    hold on, grid on, 
    xlabel('frequency [rad/s]','Interpreter','latex','FontSize',10)
    ylabel(yaxis_lbl,'Interpreter','latex','FontSize',12)
    title(t2,'Log relative error','Interpreter','latex','FontSize',12)
    colorbar,
    set(gca,'xscale','log')
    if save_
        if isfield(config,'save_name')
            prefix = config.save_name;
        else
            prefix = num2str(randi(10000));
        end
        name = prefix + "_surf_" +num2str(idx)+".png";
        exportgraphics(gcf, name, "Resolution", 600);
    end
end
end