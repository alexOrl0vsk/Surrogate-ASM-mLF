%% Active subspace MSD example
clc,clear,close all
rng(42);  % For reproducibility of minlfr1() & the active subspace vector
params = get_msd_params(50);
% Heuristic from active subspace book chapter 3
%       a -> oversampling factor,
%       r -> active subspace size
% makeM_ = @(a, r, n_p) 2*ceil(a * r * log(n_p));     
% AS.a = 100;                                         % over-sampling factor (recommended 2 - 10) 
AS.r = 1;                                             % active subpace dimension
AS.M_MC = 1000; %makeM_(AS.a, AS.r, 4);               % number of Monter Carlo samples
AS.M_boot = 10000;                                    % for bootstrap interval 
AS.n_p = 3;

AS.f_min = -1;
AS.f_max = 1;

% AS.f_min = 1e-1*1j;       % + abs(grad) gives a better subspace 
% AS.f_max = 100j;

% (1) Sample the param space + freqs
AS.samples_f = AS.f_min + (AS.f_max - AS.f_min).*rand(1, AS.M_MC ); % (1 x M) 
% AS.samples_f = sort([AS.samples_f conj(AS.samples_f)]);
AS.samples_p = -1 + 2*rand(AS.n_p, AS.M_MC);                               % (n_p x M) 
% (2) Get gradients
AS.grad_evals = zeros(3,AS.M_MC);
for i = 1:AS.M_MC
    AS.grad_evals(:,i) = eval_grad_msd(AS.samples_f(i), AS.samples_p(:,i), params);   % (n_p x M) 
    % AS.grad_evals(:,i) = abs(eval_grad_msd(AS.samples_f(i), AS.samples_p(:,i), params));   % for complex f values
end                        
% (3) Get sqrt of (1/M) * sum_i(grad_x * grad_x') = U * L * U'
AS.G = 1/sqrt(AS.M_MC) * AS.grad_evals;
[U, S, Vt] = svd(AS.G, 'econ');
L = diag(S).^2;
% (4) Bootstrap 
AS.btstrp = struct();
for i = 1:AS.M_boot
    % (a) Draw M_MC random integers in [1, M_MC] 
    k = randi([1, AS.M_MC], 1, AS.M_MC);
    % (b) Get bootstrap replicate C*
    G_boot = 1/sqrt(AS.M_MC) * AS.grad_evals(:,k); 
    [U_boot, S_boot, ~] = svd(G_boot, 'econ');
    % AS.btstrp.U_boots(:,:,i) = U_boot;
    AS.btstrp.Ls(:,i) = diag(S_boot).^2;
    AS.btstrp.dist_sub1(i) = get_subspace_distance(U,U_boot, 1); 
    AS.btstrp.dist_sub2(i) = get_subspace_distance(U,U_boot, 2); 
end

lb = prctile(AS.btstrp.Ls, 2.5, 2);   % 2.5th percentile
ub = prctile(AS.btstrp.Ls, 97.5, 2);


% eig plot
figure,
t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
% title(t,sprintf("$M_{\\textrm{MC}}$ = %d, $M_{\\textrm{boot}}$ = %d, $\\alpha$ = %d, r = %d",AS.M_MC,AS.M_boot,AS.a,AS.r),'Interpreter', 'latex')
% fill([1:length(ub), fliplr(1:length(lb))], [ub', fliplr(lb')],'y','FaceAlpha',0.1,'LineWidth',0.5);
fill([1:length(ub), fliplr(1:length(lb))], [ub'./max(L), fliplr(lb')./max(L)],'y','FaceAlpha',0.1,'LineWidth',0.5);
hold on;
% plot(diag(L),'r+','MarkerSize',8,'LineWidth',2); 
plot(L./max(L),'r+','MarkerSize',8,'LineWidth',2); 
xlabel("$\# \lambda$",'Interpreter', 'latex','FontSize',12);
ylabel('normalized eigenvalues', 'Interpreter', 'latex','FontSize',12);
title("Bootstrap interval for eigenvalues of $\hat{C}$",'Interpreter', 'latex','FontSize',14);
legend('BI',"$\hat{\lambda}$", 'Location', 'best', 'Interpreter', 'latex','FontSize',12);
xticks([0:3]);grid on;
set(gca,'YScale','log'); 

dist_subs = [AS.btstrp.dist_sub1(:), AS.btstrp.dist_sub2(:)];
figure,
t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
boxplot(dist_subs, 'Labels', {'$n_r = 1$', '$n_r = 2$'});
ylabel('subspace distance', 'Interpreter', 'latex', 'FontSize', 12);
set(gca, 'TickLabelInterpreter', 'latex', 'FontSize', 12) 
title('Subspace distance bootstrap intervals', 'Interpreter', 'latex', 'FontSize', 14);
grid on;


U1 = U(:, 1:AS.r)        % U1 is (n_p x n_r) = (3 x 2)
U2 = U(:, AS.r+1:end);

% % ridge f(x) ~ g(x1)
% x1 = U1' * AS.samples_p;        % active variables
% x2 = U2' * AS.samples_p;
% % approximate x ~ x1 = W W' x 
% x_approx = U1 * x1;   
%% Active subspace Loewner 4D to 2D 
% x is (N_evals, x_act + 1)
AS_loew.H = @(x) eval_msd_modal([x(:,1), x(:,2:end) * U1'], params); 

switch AS.r 
    case 3 
        AS_loew.n_p = 3;             
        AS_loew.xlim = {[0.01j, 100j], [-1, 1], [-1, 1], [-1, 1]};
        AS_loew.n_pts = [100, 20, 20, 20];                          % s, d_x1, d_x2, d_x3 
        AS_loew.log_spaced = [1,0,0,0];
    case 2 
        AS_loew.n_p = 2;             
        AS_loew.xlim = {[0.01j, 100j], [-1, 1], [-1, 1]};
        AS_loew.n_pts = [100, 20, 20];                          % s, d_x1, d_x2 
        AS_loew.log_spaced = [1,0,0];
    case 1 
        AS_loew.n_p = 1;             
        AS_loew.xlim = {[0.01j, 100j], [-1, 1]};
        AS_loew.n_pts = [100, 20];                          % s, d_x1,
        AS_loew.log_spaced = [1,0];
    otherwise
        error("Invalid AS size")
end

[AS_loew.p_c, AS_loew.p_r, AS_loew.ip] = get_col_row_data(AS_loew.n_pts, AS_loew.xlim, AS_loew.log_spaced);

% %        % REAL APPROX HERMITE 
AS_loew.EPS_ = 0.1;
AS_loew.p_c{1} = logspace(-1, 1, 50);
AS_loew.p_r{1} = AS_loew.p_c{1} + AS_loew.EPS_;

ok = mlf.check(AS_loew.p_c, AS_loew.p_r);
[AS_loew.y,AS_loew.x,AS_loew.dim] = mlf.make_tab_vec(AS_loew.H, AS_loew.p_c, AS_loew.p_r);
AS_loew.tab = mlf.vec2mat(AS_loew.y, AS_loew.dim);

opt = [];
tic;
opt.ord_tol     = 1e-6;                            % sigma tolerance value
opt.method_null = 'svd0';
opt.method      = 'full';
% opt.ord_obj     = [4 3 2];                       % specify order directly 
% opt.ord_N       = 20;
opt.ord_show    = true;
% opt.data_min    = true;
[g_AS,info_AS]  = mlf.alg1(AS_loew.tab, AS_loew.p_c, AS_loew.p_r, opt);
toc

% i1_AS.ord 
%% Validate AS Loewner
plt_opt = [];
plt_opt.H = @(x) eval_msd_modal(x,params);           % FOM handle
plt_opt.g = @(x) g_AS([x(:,1), x(:,2:end) * U1]);    % ASM ROM handle

% Save the 3 surfaces plots
plt_opt.save_figs = true;   
plt_opt.save_name = "ord_" +  join(string(info_AS.ord), "_");

% Specify custom frequency grid
plt_opt.freqs = logspace(-2,1,101) + rand/100;

% Specify custom parameter grid
plt_opt.x2 = linspace(-1,1,51) + rand/10;

% Specify custom validation fixed param values
plt_opt.fixed_ps = -1 + 2*rand(3,2);   

plt_opt.verbose = true;
plt_opt.fig_name = "Model order ("+num2str(info_AS.ord)+")";
plot_surfs(plt_opt);
%% ROM lfr
[AS_loew.g, AS_loew.g_info] = mlf.tf_monomial(info_AS.pc,info_AS.w,info_AS.c,false);       % Loewner tf in monomial basis
% [g2,info2] = mlf.tf_lagrangian(i1_r.pc,i1_r.w,i1_r.c,true);  % in Lagrange

G_sym = AS_loew.g;
AS_loew.vars_ = symvar(G_sym);
switch AS.r 
    case 3 
        syms Int d_x1 d_x2 d_x3 
        G_sym_sub = subs(G_sym, AS_loew.vars_ , [1/Int, d_x1, d_x2, d_x3]);
    case 2 
        syms Int d_x1 d_x2 
        G_sym_sub = subs(G_sym, AS_loew.vars_ , [1/Int, d_x1, d_x2]);
    case 1 
        syms Int d_x1  
        G_sym_sub = subs(G_sym, AS_loew.vars_ , [1/Int, d_x1]);
    otherwise
        error("Invalid AS size")
end

G_sym2 = simplify(G_sym_sub);
G_lfr = sym2lfr(G_sym2);
G_lfr_1 = minlfr1(G_lfr);

% G_lfr_nd = minlfr(G_lfr);   % doesn't help ...

AS_loew.ROM = lfr2rob(G_lfr_1);
AS_loew.ROM

%% Error system one
FOM = get_FOM_msd(params);
e1_opt = [];
e1_opt.FOM = FOM.sys;
e1_opt.ROM = AS_loew.ROM;
e1_opt.ASM = true;          % specify ASM is used
e1_opt.U1 = U1;

param_val1 = -1 + 2.*rand(1,3);
omega = logspace(-2,2,101); 

e1_opt.omega = omega;
e1_opt.param_val = param_val1;

e1_opt.save = 1;
e1_opt.fig_name = "ASM pROM";
e1_opt.fig_size = [100,100,560,420];
e1_opt.variant = 1;          % Show 1 (default), 2 or 4 plots

plot_error_sys1(e1_opt);

%% Simulation error 


ROM = AS_loew.ROM;
fig_loc = [100,100, 1000, 600];
param_val1 = -1 + 2.*rand(1,3);

[~, FOM1, ROM1] = get_error_sys_AS(FOM.sys, ROM, param_val1, U1);


N_id = 8192;  % number of samples
T_end = 100;
A = 10;

clock = 10;   % PRBS clock period 

r1 = idinput(N_id,'sine',[0.01 50],[-A A],[100,10,1]);  % [NumSinusoids,NumTrials,GridSkip]
r2 = idinput(N_id,'prbs',[0 1/clock],[-A A]); % 

r1 = r1 + randn([N_id,1]);
r2 = r2 + rand([N_id,1]);


clc;
tt = linspace(0,T_end,N_id);

[y1_FOM, tt1] = lsim(FOM1,r1,tt);
[y2_FOM, tt2] = lsim(ROM1,r2,tt);

[y1_ROM, tt1] = lsim(ROM1,r1,tt);
[y2_ROM, tt2] = lsim(ROM1,r2,tt);

err1 = y1_FOM - y1_ROM;
err2 = y2_FOM - y2_ROM;

figure,tiledlayout(2,2,'TileSpacing','compact','Padding','compact');

t1 = nexttile;
plot(tt2,r1,'b', 'LineWidth', 1.2);
xlabel(t1,"time [s]",'Interpreter','latex','FontSize',12);
ylabel(t1,"Input u(t) [N]",'Interpreter','latex','FontSize',12);
ylim([-1.1*A 1.1*A])
title(t1,"Random phase multisine",'Interpreter','latex','FontSize',14);
t2 = nexttile;
plot(tt1,y1_FOM,'k', 'LineWidth', 1.2); hold on;
plot(tt1,y1_ROM,'r--', 'LineWidth', 1.2); 
plot(tt1,err1,'m', 'LineWidth', 1.2);  grid on;
legend(t2,"FOM","ROM","error")
xlabel(t2,"time [s]",'Interpreter','latex','FontSize',12);
ylabel(t2,"position [m]",'Interpreter','latex','FontSize',12);
title(t2,"Multisine simulation output",'Interpreter','latex','FontSize',14);


t3 = nexttile;
plot(tt2,r2,'b', 'LineWidth', 1.2); grid on;
xlabel(t3,"time [s]",'Interpreter','latex','FontSize',12);
ylabel(t3,"Input u(t) [N]",'Interpreter','latex','FontSize',12);
title(t3,"PRBS input signal",'Interpreter','latex','FontSize',14);
ylim([-1.1*A 1.1*A])
set(gcf,'position',[fig_loc(1),fig_loc(2),fig_loc(3),fig_loc(4)])
t4 = nexttile;
plot(tt2,y2_FOM,'k', 'LineWidth', 1.2);  hold on;
plot(tt2,y2_ROM,'r--', 'LineWidth', 1.2); 
plot(tt2,err2,'m', 'LineWidth', 1.2); grid on;
legend(t4,"FOM","ROM","error")
xlabel(t4,"time [s]",'Interpreter','latex','FontSize',12);
ylabel(t4,"position [m]",'Interpreter','latex','FontSize',12);
title(t4,"PRBS simulation output",'Interpreter','latex','FontSize',14);


%% Error system many
n_trials = 100;
min_ = -1;
max_ = 1;
param_vals = min_ + (max_ - min_) .*rand(n_trials,3);
% param_vals = min_ + (max_ - min_) .*lhsdesign(n_trials,3);
errors_mag = zeros(length(omega),n_trials);
for i = 1:n_trials
    [error_sys, ~, ~] = get_error_sys_AS(FOM.sys, AS_loew.ROM, param_vals(i,:), U1);
    [mag_e, ~] = bode(error_sys, omega);
    errors_mag(:,i) = 20*log10(squeeze(mag_e));
end
%% plot error system many
figure, t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
nexttile(t); title(t,"Bode for the error system $\Sigma - \Sigma_{r}$ ",'Interpreter','latex','FontSize',14);
semilogx(omega,errors_mag); grid;
ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
exportgraphics(gcf, "bode_many.png", "Resolution", 600);

% Mgrid3 = gridureal(FOM.sys,'d_m',3,'d_k',3,'d_c',3); 
% figure,bode(FOM.sys, Mgrid3);
% figure,pzmap(FOM.sys, Mgrid3);

% ROMgrid = gridureal(AS_loew.ROM,'d_x1',5); 
% figure,bode(AS_loew.ROM, ROMgrid, omega);
% figure,pzmap(AS_loew.ROM, ROMgrid);
