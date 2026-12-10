%% Simplified MSD: Loewner pROM vs ASM Loewner pROM
clc,clear,close all
rng(42);  % For reproducibility of minlfr1() & the active subspace vector
params = get_msd_params(50);
AS.r = 1;                                             % active subpace dimension
AS.M_MC = 1000; %makeM_(AS.a, AS.r, 4);               % number of Monter Carlo samples
AS.M_boot = 10000;                                    % for bootstrap interval 
AS.n_p = 3;

% AS.f_min = -1;
% AS.f_max = 1;

AS.f_min = 1e-1*1j;       % + abs(grad) gives a better subspace 
AS.f_max = 100j;

% (1) Sample the param space + freqs
AS.samples_f = AS.f_min + (AS.f_max - AS.f_min).*rand(1, AS.M_MC );    % (1 x M) 
AS.samples_p = -1 + 2*rand(AS.n_p, AS.M_MC);                           % (n_p x M) 
% (2) Get gradients
AS.grad_evals = zeros(3,AS.M_MC);
for i = 1:AS.M_MC
    % AS.grad_evals(:,i) = eval_grad_msd(AS.samples_f(i), AS.samples_p(:,i), params);   % (n_p x M) 
    AS.grad_evals(:,i) = abs(eval_grad_msd(AS.samples_f(i), AS.samples_p(:,i), params));   % for complex f values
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

% lb = prctile(AS.btstrp.Ls, 2.5, 2);   % 2.5th percentile
% ub = prctile(AS.btstrp.Ls, 97.5, 2);
% 
% 
% eig plot
% figure,
% t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
% % title(t,sprintf("$M_{\\textrm{MC}}$ = %d, $M_{\\textrm{boot}}$ = %d, $\\alpha$ = %d, r = %d",AS.M_MC,AS.M_boot,AS.a,AS.r),'Interpreter', 'latex')
% % fill([1:length(ub), fliplr(1:length(lb))], [ub', fliplr(lb')],'y','FaceAlpha',0.1,'LineWidth',0.5);
% fill([1:length(ub), fliplr(1:length(lb))], [ub'./max(L), fliplr(lb')./max(L)],'y','FaceAlpha',0.1,'LineWidth',0.5);
% hold on;
% % plot(diag(L),'r+','MarkerSize',8,'LineWidth',2); 
% plot(L./max(L),'r+','MarkerSize',8,'LineWidth',2); 
% xlabel("$\# \lambda$",'Interpreter', 'latex','FontSize',12);
% ylabel('normalized eigenvalues', 'Interpreter', 'latex','FontSize',12);
% title("Bootstrap interval for eigenvalues of $\hat{C}$",'Interpreter', 'latex','FontSize',14);
% legend('BI',"$\hat{\lambda}$", 'Location', 'best', 'Interpreter', 'latex','FontSize',12);
% xticks([0:3]);grid on;
% set(gca,'YScale','log'); 
% 
% dist_subs = [AS.btstrp.dist_sub1(:), AS.btstrp.dist_sub2(:)];
% figure,
% t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
% boxplot(dist_subs, 'Labels', {'$n_r = 1$', '$n_r = 2$'});
% ylabel('subspace distance', 'Interpreter', 'latex', 'FontSize', 12);
% set(gca, 'TickLabelInterpreter', 'latex', 'FontSize', 12) 
% title('Subspace distance bootstrap intervals', 'Interpreter', 'latex', 'FontSize', 14);
% grid on;


U1 = U(:, 1:AS.r)        % U1 is (n_p x n_r) = (3 x 1)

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
% opt.ord_show    = true;
% opt.data_min    = true;
[g_AS,info_AS]  = mlf.alg1(AS_loew.tab, AS_loew.p_c, AS_loew.p_r, opt);
AS_loew.info = info_AS;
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

AS_loew.ROM = lfr2rob(G_lfr_1);

%% Direct Loewner 
loew.H = @(x) eval_msd_modal(x, params);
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

[loew.y,loew.x,loew.dim] = mlf.make_tab_vec(loew.H,p_c,p_r);
loew.tab = mlf.vec2mat(loew.y,loew.dim);

% opt = [];                             % SAME OPTS AS ABOVE
% tic;
% opt.ord_tol     = 1e-2;                            % sigma tolerance value
% opt.method_null = 'svd0';
% opt.method      = 'full';
opt.ord_obj     = [2 1 1 1];                       % specify order directly 
% opt.ord_N       = 20;
% opt.ord_show    = true;
% opt.data_min    = true;
[lag, lag_info]  = mlf.alg1(loew.tab, p_c, p_r, opt);
[g,info] = mlf.tf_monomial(lag_info.pc, lag_info.w, lag_info.c, false);      
G_sym = g;
syms Int d_m d_k d_c      % 'Int' is a reserved keywork for 1/s
vars_ = symvar(G_sym);
G_sym_sub = subs(G_sym, vars_ , [1/Int, d_m, d_k, d_c]);

G_sym2 = simplify(G_sym_sub);
G_lfr = sym2lfr(G_sym2);
G_lfr_1 = minlfr1(G_lfr);      % \Delta size 42
G_lfr_min = minlfr(G_lfr_1);   % \Delta size 7

ROM = lfr2rob(G_lfr_min);

%% Simulation 
FOM = get_FOM_msd(params);
p_val1 = -1 + 2.*rand(1,3);

FOM1 = usubs(FOM.sys,'d_m',p_val1(1),'d_k',p_val1(2),'d_c',p_val1(3));
ROM1 = usubs(ROM,'d_m',p_val1(1),'d_k',p_val1(2),'d_c',p_val1(3));


d_AS = p_val1 * U1;  % active parameter (1, n_r) 

switch AS.r
    case 3
        ROM2 = usubs(AS_loew.ROM,'d_x1',d_AS(1),'d_x2',d_AS(2),'d_x3',d_AS(3));   % no reduction, but orthogonal
    case 2
        ROM2 = usubs(AS_loew.ROM,'d_x1',d_AS(1),'d_x2',d_AS(2));                  % 2-dim AS
    case 1
        ROM2 = usubs(AS_loew.ROM,'d_x1',d_AS(1));                                 % 1-dim AS
    otherwise
        error("Wrong projector dimensions")
end



sim_config.FOM = FOM1;
sim_config.ROM1 = minreal(ROM1);        % Loewner pROM
sim_config.ROM2 = minreal(ROM2);        % ASM Loewner pROM

sim_config.rom_lbls = ["mLF order ("+num2str(lag_info.ord)+")", "ASM mLF order ("+num2str(info_AS.ord)+")"];
sim_config.fig_name = "Simple MSD";
sim_config.fig_size = [100,100, 800, 600];

N_id = 1000;
T_end = 100;
sim_config.sim_time = linspace(0,T_end,N_id)';

sim_config.input = idinput(N_id,'rgs');
sim_config.input_name = "RGS";

% sim_config.input = idinput(N_id,'sine',[0.01 1],[-10 10],[100,10,1]); 
% sim_config.input_name = "Multisine";

clock = 5;
sim_config.input =  idinput(N_id,'prbs',[0 1/clock],[-10 10]); % 
sim_config.input_name = "PRBS clock = "+num2str(clock);


plot_sim_compare(sim_config)
