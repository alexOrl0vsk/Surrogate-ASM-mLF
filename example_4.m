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
params.W_m = params.m_nom * 0.75;     
params.W_k = params.k_nom * 0.75;
params.W_d = params.d_nom * 0.75;
% --------------------------------------------------------------------
FOM = get_FOM_msd(params);

% Options for run.m: 
config.H = @(x) eval_msd_modal(x,params);
config.verbose = true;
% ------------- mLF options -------------
config.ord_tol     = 1e-6;                            % sigma tolerance value
config.method_null = 'svd0';
config.method      = 'full';
% config.ord_obj     = [24 2 3 2];                    % specify order directly 
% config.ord_N       = 20;
config.ord_show    = true;                          % show sigma decay
% config.data_min    = true;
% ---------------------------------------

% Save the 3 surfaces plots
% config.save_figs = true;   

% Specify custom validation frequency grid
config.valid_freqs = logspace(-2,2,101) + rand/10;

% Specify custom validation parameter grid
config.valid_p_2 = linspace(-1,1,51) + rand/10;

% Specify custom validation fixed param values
valid_p_rem = -1 + 2*rand(3,2);
config.valid_p_rem = num2cell(valid_p_rem,2);   % (1 x 3) cell with two entries each

% Number of parameters, ranges, number of points 
loew.n_p = 4;                                             % s, m, k, d
loew.xlim = {[0.01j, 10j], [-1, 1], [-1, 1], [-1, 1]};    
loew.n_pts = [400, 10, 10, 10];                          
loew.epsilon = 0.1;            % epsilon shift value 

% Node distributions: Chebyshev eps / even-odd seem to work best

% loew.spaces = {"even_odd_cheb","even_odd_cheb","even_odd_cheb","even_odd_cheb"};
% loew.spaces = {"eps_cheb","eps_cheb","eps_cheb","eps_cheb"};
% loew.spaces = {"even_odd_lin","even_odd_lin","even_odd_lin","even_odd_lin"};  
% loew.spaces = {"conj_cheb","eps_log","eps_log","eps_log"};
% loew.spaces = {"conj_log","eps_cheb","eps_cheb","eps_cheb"};
loew.spaces = {"conj_cheb","even_odd_cheb","even_odd_cheb","even_odd_cheb"};
% loew.spaces = {"conj_cheb","eps_cheb","eps_cheb","eps_cheb"};

% Other space options in get_split.m, conjugates need n_pts divisible by 4 

% Fit the model
[out] = run(loew, config);
out.loew_info.ord             % model order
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
% AS.samples_f2 = 0.5*(AS.f_max + AS.f_min) + 0.5*(AS.f_max - AS.f_min).* cos( (1:AS.M_MC)* pi ./ AS.M_MC );        % (1 x M) 
% AS.samples_f3 = 1j*logspace(log(imag(AS.f_min)),log(imag(AS.f_max)),AS.M_MC);
% AS.samples_f = sort([AS.samples_f conj(AS.samples_f)]);

% figure, 
% plot(real(AS.samples_f),imag(AS.samples_f),'rd');
% hold on
% plot(1+real(AS.samples_f2),imag(AS.samples_f2),'bd'); grid
% plot(2+real(AS.samples_f3),imag(AS.samples_f3),'gd'); grid
% legend("rand","cheb2","logspace")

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
% exportgraphics(gcf, "boot_eig.png", "Resolution", 600);

dist_subs = [AS.btstrp.dist_sub1(:), AS.btstrp.dist_sub2(:)];
figure,
t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
boxplot(dist_subs, 'Labels', {'$n_r = 1$', '$n_r = 2$'});
ylabel('subspace distance', 'Interpreter', 'latex', 'FontSize', 12);
set(gca, 'TickLabelInterpreter', 'latex', 'FontSize', 12) 
title('Subspace distance bootstrap intervals', 'Interpreter', 'latex', 'FontSize', 14);
grid on;
% exportgraphics(gcf, "boot_dist.png", "Resolution", 600);

%% Exploit the active subspace
% AS.r = 1;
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
AS_loew.epsilon = loew.epsilon;

% config.ord_tol = 1e-5;
% config.ord_obj = [12 5];

[AS_out] = run(AS_loew, config);     % use the same configs or edit above this line
AS_out.loew_info.ord

%% LFR
info = AS_out.loew_info;
[g,g_info] = mlf.tf_monomial(info.pc,info.w,info.c,false);         % Loewner tf in monomial basis
% [g2,g_info2] = mlf.tf_lagrangian(info.pc,info.w,info.c,false);     % in Lagrange
% [Hr,info_r] = mlf.make_realization_mon(info.pc,info.w,info.c)    % realization 

% Lagrange nodes location can affect the conditioning of the LFR:
% info.pc{1}
% info.pc{2}

% Drop round off imag noise below tolerance (noise grows with pROM order)
max_imag = max(  max(abs(imag(g_info.num_coeff(:))))  ,  max(abs(imag(g_info.den_coeff(:))))   );
imag_tol = 1e-4;
if ( max_imag > imag_tol )
    error("Noise tolernace violated: imag_tol = %.3g, max_imag = %.3g",imag_tol,max_imag)
end
g_real = mapSymType(g, "complex", @(z) real(z));  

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
G_lfr = sym2lfr(G_sym2);
G_lfr_1 = minlfr1(G_lfr);
ROM = lfr2rob(G_lfr_1)

%% Error system one (run this block multiple times to see unstable ones as well)
min_ = -1;
max_ = 1;
param_vals = min_ + (max_ - min_) .*rand(1,3);
% param_vals = [1,0,1];
param_str = sprintf("$\\delta_m$ = %.3f, $\\delta_k$ = %.3f, $\\delta_d$ = %.3f",param_vals);

[error_sys, FOM1, ROM1] = get_error_sys_AS(FOM.sys, ROM, param_vals, U1);

stab_opt.tol = 10;
stab_opt.offset = 0;
[error_sys_stab, ~, ~, ROM1_stab] = force_stab_AS(FOM.sys, ROM, param_vals, U1, stab_opt);

omega = logspace(-2,2,301);
[mag_FOM, phase_FOM] = bode(FOM1,omega);
[mag_ROM, phase_ROM] = bode(ROM1,omega);
[mag_ROM_stab, phase_ROM_stab] = bode(ROM1_stab,omega);

[mag_e, ~] = bode(error_sys,omega);
[mag_e_stab, ~] = bode(error_sys_stab,omega);

figure, t = tiledlayout(2,1,'TileSpacing','compact','Padding','tight');
title(t,"Bode for "+ param_str,'Interpreter','latex','FontSize',14);
t1 = nexttile(t);
s1 = semilogx(omega,20*log10(squeeze(mag_FOM)),'k', 'LineWidth', 1.2,'DisplayName','FOM'); hold on;
s2 = semilogx(omega,20*log10(squeeze(mag_ROM)),'r--', 'LineWidth', 1.2,'DisplayName','ROM'); grid on;
s3 = semilogx(omega,20*log10(squeeze(mag_ROM_stab)),'b--', 'LineWidth', 1.2,'DisplayName',"$\mathrm{ROM}_{-}$"); grid on;
ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
t2 = nexttile();
semilogx(omega,squeeze(phase_FOM),'k', 'LineWidth', 1.2); hold on;
semilogx(omega,squeeze(phase_ROM),'r--', 'LineWidth', 1.2);grid on;
semilogx(omega,squeeze(phase_ROM_stab),'b--', 'LineWidth', 1.2);grid on;
xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
ylabel("phase [deg]",'Interpreter','latex','FontSize',12);
legend(t2,[s1,s2,s3],'Location','best', 'interpreter','latex','FontSize',10)
% exportgraphics(gcf, "Bode_1.png", "Resolution", 600);

% figure, t = tiledlayout(2,2,'TileSpacing','compact','Padding','tight');
% t1 = nexttile(t,[1,2]);
figure, t1 = tiledlayout(1,1,'TileSpacing','compact','Padding','tight');
semilogx(omega,20*log10(squeeze(mag_e)),'r--', 'LineWidth', 1.2, 'MarkerSize', 6); grid on; hold on;
semilogx(omega,20*log10(squeeze(mag_e_stab)),'b--', 'LineWidth', 1.2, 'MarkerSize', 6); grid on;
ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
legend("$\Sigma - \Sigma_r$", "$\Sigma - \Sigma_r^{{-}}$", 'Location','ne', 'interpreter','latex','FontSize',14)
title(t1,"Error Bode for "+ param_str,'Interpreter','latex','FontSize',14);
% exportgraphics(gcf, "Bode_error_1.png", "Resolution", 600);

step_t = 120;
[step_fom, t_fom] = step(FOM1,step_t);
[step_rom, t_rom] = step(ROM1,step_t);
[step_rom_stab, t_stab] = step(ROM1_stab,step_t);

figure, t2 = tiledlayout(1,1,'TileSpacing','compact','Padding','tight');
t2 = nexttile(); 
plot(t_fom, step_fom,'k','LineWidth',1.2); hold on;
plot(t_rom, step_rom,'r--','LineWidth',1.2);
plot(t_stab, step_rom_stab,'b--','LineWidth',1.2);
title(t2,"Step response",'Interpreter','latex','FontSize',14)
xlabel("time [s]",'Interpreter','latex','FontSize',12);
ylabel("y(t) [m] ",'Interpreter','latex','FontSize',12);
grid on;ylim([0,1.1*max(max(step_fom), max(step_rom_stab))]);
xlim([0, min([step_t,t_fom(end),t_rom(end),t_stab(end)])])
legend("FOM","ROM","$\mathrm{ROM}_{\mathbf{-}}$",'Location','ne','interpreter','latex','FontSize',12);
% exportgraphics(gcf, "Step1.png", "Resolution", 600);

% t3 = nexttile(); 
figure
pzmap(FOM1,'k'); hold on; 
pzmap(ROM1,'r'); 
pzmap(ROM1_stab,'b'); 
legend("FOM","ROM","$\mathrm{ROM}\_{-}$",'Location','best','interpreter','latex','FontSize',12);
% exportgraphics(gcf, "PZ1.png", "Resolution", 600);
%% Error system many
n_trials = 50;
min_ = -1;
max_ = 1;
param_vals = min_ + (max_ - min_) .*rand(n_trials,3);
% param_vals = min_ + (max_ - min_) .*lhsdesign(n_trials,3);
errors_mag = zeros(length(omega),n_trials);
errors_mag_stab = zeros(length(omega),n_trials);
for i = 1:n_trials
    [error_sys, ~] = get_error_sys_AS(FOM.sys, ROM, param_vals(i,:), U1);
    [mag_e, ~] = bode(error_sys, omega);
    errors_mag(:,i) = 20*log10(squeeze(mag_e));

    [error_sys_stab, ~,] = force_stab_AS(FOM.sys, ROM, param_vals(i,:), U1, stab_opt);
    [mag_e, ~] = bode(error_sys_stab, omega);
    errors_mag_stab(:,i) = 20*log10(squeeze(mag_e));
end
%% Plot error system many
figure, t = tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
title(t,"Bode for the error system ",'Interpreter','latex','FontSize',14);
t1 = nexttile();
semilogx(omega,errors_mag); grid; 
ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
title("$\Sigma - \Sigma_{r}$ ",'Interpreter','latex','FontSize',14);
t2 = nexttile(); 
semilogx(omega,errors_mag_stab); grid;
% ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
xlabel(t,"frequency [rad/s]",'Interpreter','latex','FontSize',12);
title("$\Sigma - \Sigma_{r}^{{-}}$ ",'Interpreter','latex','FontSize',14);
% exportgraphics(gcf, "Bode_many_both.png", "Resolution", 600);

% omega = logspace(-2,2,301);
% Mgrid3 = gridureal(FOM.sys,'d_m',3,'d_k',3,'d_c',3); 
% figure,bode(FOM.sys, Mgrid3, omega);
% figure,pzmap(FOM.sys, Mgrid3);

% ROMgrid = gridureal(ROM,'d_x1',10);   % add active vars: d_x2, d_x3 
% ROMgrid = gridureal(ROM,'d_x1',3,'d_x2',3);   % add active vars: d_x2, d_x3 
% figure,bode(ROM, ROMgrid, omega);
% figure,pzmap(ROM, ROMgrid);

% figure, t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
% t1 = nexttile();
% semilogx(omega,errors_mag); grid; 
% ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
% xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
% title("Bode for the error system $\Sigma - \Sigma_{r}$",'Interpreter','latex','FontSize',14);
% exportgraphics(gcf, "Bode_many_rom.png", "Resolution", 600);
% 
% % 
% figure, t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
% t1 = nexttile();
% semilogx(omega,errors_mag_stab); grid;
% ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
% xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
% title("Bode for the error system $\Sigma - \Sigma_{r}^{{-}}$ ",'Interpreter','latex','FontSize',14);
% exportgraphics(gcf, "Bode_many_rom_stab.png", "Resolution", 600);
