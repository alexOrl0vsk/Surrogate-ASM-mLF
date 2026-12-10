%% Lightly damped MSD: setup 
clc,clear,close all 
rng(42) 
params = get_msd_params(50); % 50 masses default params
% ------------------- MSD parameters ---------------------------------
% nominal values
params.m_nom = 1.5;
params.k_nom = 0.1;
params.d_nom = 0.05;
params.k_wall_nom = 0.3;
params.d_wall_nom = 0.1;
% weights 
params.W_m = params.m_nom * 0.5;     
params.W_k = params.k_nom * 0.5;
params.W_d = params.d_nom * 0.5;
% --------------------------------------------------------------------

% Options for run.m: 
config.H = @(x) eval_msd_modal(x,params);
config.verbose = true;
% ------------- mLF options -------------
config.ord_tol     = 1e-6;                            % sigma tolerance value
config.method_null = 'svd0';
config.method      = 'full';
config.ord_obj     = [20 1 1 1];                    % specify order directly 
% config.ord_N       = 20;
% config.ord_show    = true;                          % show sigma decay
% config.data_min    = true;
% ---------------------------------------

% Number of parameters, ranges, number of points 
loew.n_p = 4;                                             % s, m, k, d
loew.xlim = {[0.01j, 10j], [-1, 1], [-1, 1], [-1, 1]};    
loew.n_pts = [400, 10, 10, 10];                          
loew.epsilon = 0.1;            % epsilon shift value 

% Node distributions: Chebyshev eps / even-odd seem to work best
loew.spaces = {"conj_cheb","even_odd_cheb","even_odd_cheb","even_odd_cheb"};
% loew.spaces = {"conj_cheb","eps_cheb","eps_cheb","eps_cheb"};
% loew.spaces = {"conj_log","even_odd_cheb","even_odd_cheb","even_odd_cheb"};

% Fit the model
[out] = run(loew, config);
out.loew_info.ord    
info = out.loew_info;
[g,g_info] = mlf.tf_monomial(info.pc,info.w,info.c,false);         % Loewner tf in monomial basis

% Drop round off imag noise below tolerance (noise grows with pROM order)
max_imag = max(  max(abs(imag(g_info.num_coeff(:))))  ,  max(abs(imag(g_info.den_coeff(:))))   );
imag_tol = 1e-5;
if ( max_imag > imag_tol )
    error("Noise tolernace violated: imag_tol = %.3g, max_imag = %.3g",imag_tol,max_imag)
end
g_real = mapSymType(g, "complex", @(z) real(z)); 

% g_real2 = mapSymType(g_real, "complex", @(z) real(z)); 

G_sym = g_real;
vars_ = symvar(G_sym);
syms Int d_m d_k d_c      % 'Int' is a reserved keywork for 1/s
G_sym_sub = subs(G_sym, vars_ , [1/Int, d_m, d_k, d_c]);

G_sym2 = simplify(G_sym_sub);
G_lfr = sym2lfr(G_sym2);
G_lfr_1 = minlfr1(G_lfr);     

ROM = lfr2rob(G_lfr_1);

%% Discover the active subspace 
% Heuristic from active subspace book chapter 3
get_M_MC = @(a, r, n_p) 2*ceil(a * r * log(n_p));     
AS.a = 10;                                            % over-sampling factor (recommended 2 - 10) 
AS.r = 1;                                             % active subpace dimension
AS.M_MC = get_M_MC(AS.a, AS.r, 4);                    % number of Monter Carlo samples
AS.M_boot = 10000;                                    % for bootstrap interval 
AS.n_p = 3;

% Frequency sample ranges
AS.f_min = 1e-3*1j;
AS.f_max = 100j;

% (1) Sample the space + freq
AS.samples_f = AS.f_min + (AS.f_max - AS.f_min).*rand(1, AS.M_MC );        % (1 x M) 

AS.samples_p = -1 + 2*rand(AS.n_p, AS.M_MC);                               % (n_p x M) 
% (2) Get gradients
AS.grad_evals = zeros(3,AS.M_MC);
for i = 1:AS.M_MC
    AS.grad_evals(:,i) = abs(eval_grad_msd(AS.samples_f(i), AS.samples_p(:,i), params));   % (n_p x M) 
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
% % eig plot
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
% % exportgraphics(gcf, "boot_eig.png", "Resolution", 600);
% 
% dist_subs = [AS.btstrp.dist_sub1(:), AS.btstrp.dist_sub2(:)];
% figure,
% t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
% boxplot(dist_subs, 'Labels', {'$n_r = 1$', '$n_r = 2$'});
% ylabel('subspace distance', 'Interpreter', 'latex', 'FontSize', 12);
% set(gca, 'TickLabelInterpreter', 'latex', 'FontSize', 12) 
% title('Subspace distance bootstrap intervals', 'Interpreter', 'latex', 'FontSize', 14);
% grid on;
% % exportgraphics(gcf, "boot_dist.png", "Resolution", 600);

%% Exploit the active subspace
% AS.r = 2;
U1 = U(:, 1:AS.r)        % U1 is (n_p x n_r) = (3 x 2)
U2 = U(:, AS.r+1:end);

% x is (N_evals, x_act + 1)
config.ASM = true;
config.H_act = @(x) eval_msd_modal([x(:,1), x(:,2:end) * U1'], params); 
config.U_act = U1;

AS_loew.n_p = AS.r ;
AS_loew.xlim = [{loew.xlim{1}}, repmat({[-1, 1]}, 1, AS.r)];
AS_loew.n_pts = [400, 10 .* ones(1,AS.r)];
% AS_loew.spaces = cellstr(["conj_cheb",repmat("eps_cheb", 1, AS.r)]);
AS_loew.spaces = cellstr(["conj_cheb",repmat("even_odd_cheb", 1, AS.r)]);
% AS_loew.epsilon = loew.epsilon;

% config.ord_tol = 1e-5;
% config.ord_obj = [12 5];
config.ord_obj = [];
[AS_out] = run(AS_loew, config);     % use the same configs or edit above this line
% AS_out.loew_info.ord

%% LFR ASM
info = AS_out.loew_info;
[g,g_info] = mlf.tf_monomial(info.pc,info.w,info.c,false);         % Loewner tf in monomial basis
% [g2,g_info2] = mlf.tf_lagrangian(info.pc,info.w,info.c,false);     % in Lagrange
% [Hr,info_r] = mlf.make_realization_mon(info.pc,info.w,info.c)    % realization 

% Lagrange nodes location can affect the conditioning of the LFR:
% info.pc{1}
% info.pc{2}

% Drop round off imag noise below tolerance (noise grows with pROM order)
max_imag = max(  max(abs(imag(g_info.num_coeff(:))))  ,  max(abs(imag(g_info.den_coeff(:))))   );
imag_tol = 1e-5;
if ( max_imag > imag_tol )
    error("Noise tolernace violated: imag_tol = %.3g, max_imag = %.3g",imag_tol,max_imag)
end
g_real = mapSymType(g, "complex", @(z) real(z)); 

% g_real2 = mapSymType(g_real, "complex", @(z) real(z)); 

G_sym = g_real;
vars_ = symvar(G_sym);

switch AS.r 
    case 3 
        syms Int d_x1 d_x2 d_x3 
        G_sym_sub = subs(G_sym, vars_ , [1/Int, d_x1, d_x2, d_x3]);
    case 2 
        syms Int d_x1 d_x2 
        G_sym_sub = subs(G_sym, vars_ , [1/Int, d_x1, d_x2]);
    case 1 
        syms Int d_x1  
        G_sym_sub = subs(G_sym, vars_ , [1/Int, d_x1]);
    otherwise
        error("Invalid AS size")
end

G_sym2 = simplify(G_sym_sub);

if AS.r == 1                          % if LFT has a single active variable, factor d_x1 in Horner form 
    [n_sym,d_sym] = numden(G_sym2);
    n_horner = horner(n_sym, d_x1);
    d_horner = horner(d_sym, d_x1);
    g_horner = n_horner / d_horner ;
    G_lfr_horner = sym2lfr(g_horner);
    G_horner_1 = minlfr1(G_lfr_horner);
    ROM_horner = lfr2rob(G_horner_1);
    % [aa_horner,bb_horner,cc_horner,dd_horner,unc_horner] = lfrdata(G_lfr_horner);
    % figure,plot(bb/max(abs(bb(:))),'rd');hold on ; plot(cc/max(abs(cc(:))),'bs'); grid on;
    % xlabel("index j", 'Interpreter', 'latex', 'FontSize', 10);
    % title("Normalized LFR entries", 'Interpreter', 'latex', 'FontSize', 10);
    % legend("B(j)","C(j)", 'Interpreter', 'latex', 'FontSize', 10);
    % figure,plot(abs(eig(aa))/max(abs(eig(aa))),'rd');hold on ; grid on;
    % xlabel("index j", 'Interpreter', 'latex', 'FontSize', 10);
    % title("Normalized LFR entries", 'Interpreter', 'latex', 'FontSize', 10);
    % legend("$\lambda(A)$",, 'Interpreter', 'latex', 'FontSize', 10);
    % figure,sigma(ROM_horner,'bd');hold on
end


G_lfr = sym2lfr(G_sym2);
G_lfr_1 = minlfr1(G_lfr);
AS_loew.ROM = lfr2rob(G_lfr_1)       % U1 is (n_p x n_r) = (3 x 2)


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

stab_opt = [];
stab_opt.tol = 10;
stab_opt.offset = 0;

[ROM1_stab, ~] = stabsep(minreal(ROM1),'SepTol',stab_opt.tol,'Offset',stab_opt.offset);
[ROM2_stab, ~] = stabsep(minreal(ROM2),'SepTol',stab_opt.tol,'Offset',stab_opt.offset);

sim_config.FOM = FOM1;
sim_config.ROM1 = ROM1_stab;        % Loewner pROM
sim_config.ROM2 = ROM2_stab;        % ASM Loewner pROM

N_id = 1000;


sim_config.input = idinput(N_id,'rgs');
sim_config.input_name = "RGS";


% sim_config.input = idinput(N_id,'sine',[0.01 100],[-10 10],[100,10,1]); 
% sim_config.input_name = "Multisine";
sim_config.sim_time = linspace(0,100,N_id)';

sim_config.fig_size = [100,100, 800, 600];


plot_sim_compare(sim_config)
