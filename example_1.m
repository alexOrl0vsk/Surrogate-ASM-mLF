%% Simplified MSD example  
clc,clear,close all
rng(42); % For reproducibility of minlfr1()

% 50 masses default params
params = get_msd_params(50); 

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

% Replaces nested for loops 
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
opt.ord_show    = true;
% opt.data_min    = true;
[r_loe1r,i1_r]  = mlf.alg1(loew.tab, p_c, p_r, opt);
toc
% i1_r.ord                                           % model order
%% Make validation surface: change ID2 = {2,3,4}
ID2 = 3;                    % Y-axis var (2, 3, 4) = (m, k, d)
CASE = 'INT';               % 'INT' -> interpolation range, 'EXT' -> extrapolation
EXTR_GAIN = 1.5;            % extrapolation range gain

delta_lbls = ["$\delta_m$","$\delta_k$", "$\delta_d$"];
rem = setdiff([2,3,4], ID2, 'sorted');     % remaining 2 axes
yaxis_lbl = delta_lbls(ID2 - 1);
title_lbls = delta_lbls(rem - 1);

switch CASE
    case 'INT'
        x1 = logspace(-2,1,100);                                                              % [-0.01, 10] rad/s
        x2 = linspace(loew.xlim{ID2}(1), loew.xlim{ID2}(2), 101) + rand(1)/100;               % + perturb the grid 
        rnd_p = mlf.rand(loew.n_p - 2, p_r(rem), false);                                      % remaining 2 params
    case 'EXT'
        x1 = logspace(-3,2,100);                                                              % [-0.001, 100] rad/s
        x2 = EXTR_GAIN * linspace(loew.xlim{ID2}(1), loew.xlim{ID2}(2) , 101) + rand(1)/100; 
        rnd_p = EXTR_GAIN * mlf.rand(loew.n_p - 2, p_r(rem), false);                          % remaining 2 params
end

[X,Y] = meshgrid(x1,x2);
tab_ref = zeros(numel(x2),numel(x1));
tab_app1 = zeros(numel(x2),numel(x1));
for ii = 1:numel(x1)
    for jj = 1:numel(x2)
        param           = [1j*x1(ii) x2(jj) rnd_p]; % IMAG !
        tab_ref(jj,ii)  = H(param);
        tab_app1(jj,ii) = r_loe1r(param);
    end
end

tab_ref_db = 20*log10(abs(tab_ref));                 % gain [dB]
tab_approx_db = 20*log10(abs(tab_app1));

abs_err = abs(tab_ref - tab_app1); 
% rel_err = log10(abs_err ./ max(abs(tab_ref(:))));     % log relative error over max
rel_err = log10(abs_err ./ abs(tab_ref));               % log relative error
% rel_err = log10(abs_err );                            % log abs error

[max_e , max_e_idx] = max(abs_err(:));
[row_idx, col_idx] = ind2sub(size(abs_err), max_e_idx);  % max error point

%% Plot validation surface
t1_str = "For " +title_lbls(1) +" = " + num2str(rnd_p(1),3) + ", " +title_lbls(2) +" = "+ num2str(rnd_p(2),3);
% t_str = "pROM order ("+num2str(i1_r.ord)+")";

figure, 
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
imagesc(rel_err,'XData',x1,'YData',x2);hold on, 
xlabel('frequency [rad/s]','Interpreter','latex','FontSize',10)
ylabel(yaxis_lbl,'Interpreter','latex','FontSize',12)
title(t2,'Log relative error','Interpreter','latex','FontSize',12)
set(gca,'xscale','log');colorbar;grid on;

%% ROM lfr
% Loewner transfer fun in monomial basis (seems to give smaller lfrs)
[g,info] = mlf.tf_monomial(i1_r.pc,i1_r.w,i1_r.c,false);      
% Loewner tf in Lagrange basis
% [g2,info2] = mlf.tf_lagrangian(i1_r.pc,i1_r.w,i1_r.c,false);  

G_sym = g;
syms Int d_m d_k d_c      % 'Int' is a reserved keywork for 1/s
vars_ = symvar(G_sym);
G_sym_sub = subs(G_sym, vars_ , [1/Int, d_m, d_k, d_c]);

G_sym2 = simplify(G_sym_sub);
G_lfr = sym2lfr(G_sym2);

% Applying n-D reduction right away gives wrong result:
% G_lfr_nd = minlfr(G_lfr);  
%      LFR-object with 1 output(s), 1 input(s) and 2 state(s).
%      Uncertainty blocks (globally (0 x 0)):
   
% Applying first 1-D followed by n-D (smallest delta block thus far):
G_lfr_1 = minlfr1(G_lfr);
G_lfr_min = minlfr(G_lfr_1);   

ROM = lfr2rob(G_lfr_min)
% [M_ROM, Delta_ROM, blk_ROM] = lftdata(ROM);
%% Error system one
FOM = get_FOM_msd(params);

% Take random sample
min_ = -1;
max_ = 1;
param_val1 = min_ + (max_ - min_) .*rand(1,3);

% Specify directly
% param_val1 = [0,0,0];

param_str = sprintf("$\\delta_m$ = %.3f, $\\delta_k$ = %.3f, $\\delta_d$ = %.3f",param_val1);
[error_sys, FOM1, ROM1] = get_error_sys(FOM.sys, ROM, param_val1);

omega = logspace(-3,2,301);
[mag_FOM, phase_FOM] = bode(FOM1,omega);
[mag_ROM, phase_ROM] = bode(ROM1,omega);
[mag_e, phase_e] = bode(error_sys,omega);

figure, t = tiledlayout(2,1,'TileSpacing','compact','Padding','tight');
title(t,"Bode for "+ param_str,'Interpreter','latex','FontSize',14);
t1 = nexttile(t);
s1 = semilogx(omega,20*log10(squeeze(mag_FOM)),'k', 'LineWidth', 1.2,'DisplayName','FOM'); hold on;
s2 = semilogx(omega,20*log10(squeeze(mag_ROM)),'r--', 'LineWidth', 1.2,'DisplayName','ROM'); grid on;
s3 = semilogx(omega,20*log10(squeeze(mag_e)),'b.', 'MarkerSize', 6,'DisplayName',"$\Sigma - \Sigma_r$"); grid on;
ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);

t2 = nexttile(t);
s4 = semilogx(omega,squeeze(phase_FOM),'k', 'LineWidth', 1.2); hold on;
semilogx(omega,squeeze(phase_ROM)-360,'r--', 'LineWidth', 1.2);grid on;
xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
ylabel("phase [deg]",'Interpreter','latex','FontSize',12);
legend(t2,[s1,s2,s3],'Location','best', 'interpreter','latex','FontSize',9)

figure, t = tiledlayout(1,2,'TileSpacing','compact','Padding','tight');
t2 = nexttile(t); step(FOM1); hold on; step(ROM1,'r--'); grid on;
legend("FOM","ROM",'Location','best','interpreter','latex');%ylim([0,2])
t3 = nexttile(t); pzmap(FOM1); hold on; pzmap(ROM1,'r--'); 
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

% Mgrid3 = gridureal(FOM.sys,'d_m',3,'d_k',3,'d_c',3); 
% figure,bode(FOM.sys, Mgrid3, omega);
% figure,pzmap(FOM.sys, Mgrid3);
% 
% ROMgrid = gridureal(ROM,'d_m',3,'d_k',3,'d_c',3); 
% figure,bode(ROM, ROMgrid, omega);
% figure,pzmap(ROM, ROMgrid);
