%% Simplified MSD example  
clc,clear,close all
rng(42); % For reproducibility of minlfr1()

% 50 masses default params
params = get_msd_params(50); 

% struct with MSD uss & its settings
FOM = get_FOM_msd(params);

% Transfer function handle accepts values x as rows [s, m, k, d] 
H = @(x) eval_msd_modal(x, params);

% Number of parameters in the grid
loew.n_p = 4;    
% Paramter ranges (! frequency nodes are overwritten below !)
loew.xlim = {[0.01j, 100j], [-1, 1], [-1, 1], [-1, 1]};  
% Number of samples in each parameter: [s, m, k, d]
loew.n_pts = [100, 20, 20, 20];    
% Linear or log spaced points
loew.log_spaced = [1,0,0,0];

[p_c, p_r, ip] = get_col_row_data(loew.n_pts, loew.xlim, loew.log_spaced);

% ------- !!! Overwrites the frequency nodes !!! ------- %
EPS_ = 0.1;                                              % epsilon shifted 
p_c{1} = logspace(-1, 1, 50);                            % along real axis in Laplace domain
p_r{1} = p_c{1} + EPS_;            
% ------------------------------------------------------ %

% Returns 1 if sets are disjoint 
ok = mlf.check(p_c,p_r); 

% Replaces nested for loops, H is a fun handle with 1 input (pass as rows)
[loew.y,loew.x,loew.dim] = mlf.make_tab_vec(H,p_c,p_r);

% Reshape to (100 x 20 x 20 x 20) tensor 
loew.tab = mlf.vec2mat(loew.y,loew.dim);
%% Alg. 1: direct pLoe [A/G/P-V, 2025]
opt = [];
tic;
opt.ord_tol     = 1e-2;                            % sigma tolerance value
opt.method_null = 'svd0';
opt.method      = 'full';
opt.ord_obj     = [2 1 1 1];                       % specify order directly 
% opt.ord_N       = 20;
% opt.ord_show    = true;
% opt.data_min    = true;
[lag, lag_info]  = mlf.alg1(loew.tab, p_c, p_r, opt);
toc
% lag_info.ord                                           % model order
%% Surface plots
plt_opt = [];
plt_opt.H = H;       % FOM handle
plt_opt.g = lag;     % ROM handle

% Save the 3 surfaces plots
plt_opt.save_figs = false;   
plt_opt.save_name = "ord_" +  join(string(lag_info.ord), "_");

% Specify custom frequency grid
plt_opt.valid_freqs = logspace(-2,1,101) + rand/10;

% Specify custom parameter grid
plt_opt.x2 = linspace(-1,1,51) + rand/10;

% Specify custom validation fixed param values
plt_opt.fixed_ps = -1 + 2*rand(3,2);   

plt_opt.verbose = true;
plt_opt.fig_name = "Model order ("+num2str(lag_info.ord)+")";
plot_surfs(plt_opt);

%% ROM lfr
% Loewner transfer fun in monomial basis 
[g1,info] = mlf.tf_monomial(lag_info.pc, lag_info.w, lag_info.c, false);

% Loewner tf in Lagrange basis
[g2,info2] = mlf.tf_lagrangian(lag_info.pc, lag_info.w, lag_info.c, false);  

symz = []; 

symz.g1_loew_mon = g1;
symz.g2_loew_lag = g2;
symz.g1_info = info;
symz.g2_info = info2;

symz.Int = sym('Int');        % 'Int' is a reserved keywork for 1/s
symz.delta_m = sym('d_m');      % mass uncertainty
symz.delta_k = sym('d_k');      % spring uncertainty
symz.delta_d = sym('d_c');      % damper uncertainty

symz.vars_ = symvar(g1);
symz.g1 = subs(g1, symz.vars_ , [1/symz.Int, symz.delta_m, symz.delta_k, symz.delta_d]);
symz.g2 = subs(g2, symz.vars_ , [1/symz.Int, symz.delta_m, symz.delta_k, symz.delta_d]);

symz.g1_smpl = simplify(symz.g1);
symz.g2_smpl = simplify(symz.g2);

symz.g1_lfr = sym2lfr(symz.g1_smpl);
symz.g2_lfr = sym2lfr(symz.g2_smpl);

symz.g1_lfr1 = minlfr1(symz.g1_lfr);      % \Delta size 42 
symz.g2_lfr1 = minlfr1(symz.g2_lfr);   
symz.g1_lfr1_nd = minlfr(symz.g1_lfr1);   % \Delta size 7
symz.g2_lfr1_nd = minlfr(symz.g2_lfr1); 

ROM = lfr2rob(symz.g1_lfr1_nd);
ROM2 = lfr2rob(symz.g2_lfr1_nd);

% [a,b,c,d,dd] = lfrdata(symz.g1_lfr1_nd)

% aa = lfr2rob(uplft(symz.g1_lfr1_nd,'d_m',0,'d_k',0,'d_c',0))
% [M_ROM, Delta_ROM, blk_ROM] = lftdata(ROM);

%% Error system one
param_val1 = -1 + 2.*rand(1,3);
omega = logspace(-2,2,101); 

e1_opt = [];
e1_opt.FOM = FOM.sys;
e1_opt.ROM = ROM;
e1_opt.omega = omega;
e1_opt.param_val = param_val1;

e1_opt.save = false;
e1_opt.fig_size = [100,100,600,500];
e1_opt.variant = 1;          % Show 1 (default), 2 or 4 plots

% FRF plot
plot_error_sys1(e1_opt);

% Simulation error 
[~, FOM1, ROM1] = get_error_sys(FOM.sys, ROM, param_val1);
plot_sim_error(FOM1, ROM1)


%% Error system many
% Take 50 random samples:
n_trials = 50;
min_ = -1;
max_ = 1;
param_vals = min_ + (max_ - min_) .*rand(n_trials,3);
% param_vals = min_ + (max_ - min_) .*lhsdesign(n_trials,3);

errors_mag = zeros(length(omega),n_trials);
for i = 1:n_trials
    [error_sys, ~, ~] = get_error_sys(FOM.sys, ROM, param_vals(i,:));
    [mag_e, ~] = bode(error_sys, omega);
    errors_mag(:,i) = 20*log10(squeeze(mag_e));
end
%% Plot error system many
figure, t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
nexttile(t); title(t,"Bode for the error system $\Sigma - \Sigma_{r}$ ",'Interpreter','latex','FontSize',14);
semilogx(omega,errors_mag); grid;
ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
% exportgraphics(gcf, "bode_many.png", "Resolution", 600);

% FOMgrid = gridureal(FOM.sys,'d_m',3,'d_k',3,'d_c',3); 
% figure,bode(FOM.sys, FOMgrid, omega);
% figure,pzmap(FOM.sys, FOMgrid);
% 
% ROMgrid = gridureal(ROM,'d_m',3,'d_k',3,'d_c',3); 
% figure,bode(ROM, ROMgrid, omega);
% figure,pzmap(ROM, ROMgrid);
