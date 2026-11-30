function [out] = run(loew_opts, config)
%RUN fit a multivarite Loewner model to 3-param MSD and show 3 plots 
% :: inputs :: 
%      loew_opts              --  struct with fields:
%               n_pts         --  (1 x n_pts) vector 
%               xlim          --  (1 x n_pts) cell 
%               spaces        --  (1 x n_pts) cell of strings 
%               epsilon       --  (optional) epsilon shift
%
%      config                 --  struct with mLF fields + extras: 
%               verbose       --  bool, print status and warnings
%               valid_freqs   --  custom validation frequency grid 
%               valid_p_2     --  custom validation param grid
%               valid_p_rem   --  fixed params values (1 x 3) cell
%               ASM           --  bool, if true, then must also have:
%               H_act         --  handle to ridge approximation
%               U_act         --  projector size (n_p x n_r) 
% :: outputs :: 
%      out   --  struct with mLF model and data used for it constuction. 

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
% Active subspace (config needs to have H_act and U_act objects)
if ~isfield(config,'ASM')
    ASM_ = false;
else
    ASM_ = config.ASM;
end

if ASM_ && (~isfield(config,'U_act') || ~isfield(config,'H_act'))
    error("ASM option needs a projector and fun handle")
end
if ASM_ && isfield(config,'H_act')
    H = config.H_act;
else
    H = config.H;
end

[p_c, p_r, ~] = get_split(loew_opts);
ok = mlf.check(p_c,p_r);
if ~ok
    error("Sample sets not disjoint")
end

[y,~,dim] = mlf.make_tab_vec(H, p_c, p_r);
tab = mlf.vec2mat(y,dim);
[g_lag, g_info] = mlf.alg1(tab, p_c, p_r, config);  % config must have mLF options !

out.loew_tf = g_lag;
out.loew_info = g_info;
out.tab = tab;
out.p_c = p_c; 
out.p_r = p_r; 

if ASM_ 
    g_lag = @(x) g_lag([x(:,1), x(:,2:end) * config.U_act]);
end

% Provide custom frequency grid 
if ~isfield(config,'valid_freqs')
    x1 = logspace(-2,1,201); 
else
    x1 = config.valid_freqs;
end

delta_lbls = ["$\delta_m$","$\delta_k$", "$\delta_d$"];
for ID2 = 2:4
    idx = ID2 - 1;  % frequency variable is always first
    if verbose_
        fprintf("Progress (%i/3) ... \n",idx)
    end
    rem = setdiff([2,3,4], ID2, 'sorted');     % remaining 2 axes
    yaxis_lbl = delta_lbls(idx);
    title_lbls = delta_lbls(rem - 1);
    % Provide custom set of validation param points
    if isfield(config,'valid_p_rem')
        rnd_p = config.valid_p_rem{idx};       % custom fixed param values (1 x 2)
    elseif loew_opts.n_p == 4                  % fixed p from normal grid
        rnd_p = mlf.rand(loew_opts.n_p - 2 , p_r(rem), false);
    else
        rnd_p = -1 + 2*rand(1,2);              % for active subspace grid
    end
    if ~isfield(config,'valid_p_2')
        if ID2 > loew_opts.n_p                 % active subspace grid might be smaller, so xlim{4} doesnt exist 
            ID2 = 2;
        end
        x2 = linspace(loew_opts.xlim{ID2}(1), loew_opts.xlim{ID2}(2) , 101) + rand(1)/100;
    else
        x2 = config.valid_p_2;             % custom param grid
    end

    [X,Y] = meshgrid(x1,x2);
    tab_ref = zeros(numel(x2),numel(x1));
    tab_app1 = zeros(numel(x2),numel(x1));

    for ii = 1:numel(x1)
        for jj = 1:numel(x2)
            param           = [1j*x1(ii) x2(jj) rnd_p]; % IMAG !
            tab_ref(jj,ii)  = config.H(param);
            tab_app1(jj,ii) = g_lag(param);
        end
    end

    if verbose_ && any(isnan(tab_app1(:)))  
        warning("NaNi in Lagrange")
    end

    tab_ref_db = 20*log10(abs(tab_ref));                 % gain [dB]
    tab_approx_db = 20*log10(abs(tab_app1));
    
    abs_err = abs(tab_ref - tab_app1); 
    rel_err = log10(abs_err ./ abs(tab_ref));               % log relative error

    t1_str = "For " +title_lbls(1) +" = " + num2str(rnd_p(1),3) + ", " +title_lbls(2) +" = "+ num2str(rnd_p(2),3);

    figure("Name", "Model order ("+num2str(g_info.ord)+")")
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
        name = "surf_" +num2str(idx)+"_ord_" + join(string(g_info.ord), "_") + ".png";
        exportgraphics(gcf, name, "Resolution", 600);
    end
end



end

