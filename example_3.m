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
%% active subspace Loewner 4D to 2D 
% x is (N_evals, x_act + 1)
AS_loew.H = @(x) eval_msd_modal([x(:,1), x(:,2:end) * U1'], params); 

switch AS.r 
    case 3 
        AS_loew.n_p = 3;             
        AS_loew.xlim = {[0.01j, 100j], [-1, 1], [-1, 1], [-1, 1]};
        AS_loew.n_pts = [100, 20, 20, 20];                          % s, x_a1, x_a2, x_a3 
        AS_loew.log_spaced = [1,0,0,0];
    case 2 
        AS_loew.n_p = 2;             
        AS_loew.xlim = {[0.01j, 100j], [-1, 1], [-1, 1]};
        AS_loew.n_pts = [100, 20, 20];                          % s, x_a1, x_a2 
        AS_loew.log_spaced = [1,0,0];
    case 1 
        AS_loew.n_p = 1;             
        AS_loew.xlim = {[0.01j, 100j], [-1, 1]};
        AS_loew.n_pts = [100, 20];                          % s, x_a1,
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
[r_loeAS,i1_AS]  = mlf.alg1(AS_loew.tab, AS_loew.p_c, AS_loew.p_r, opt);
toc

% i1_AS.ord 
%% Validate AS Loewner
ID2 = 2;                    % Y-axis var (2, 3, 4) = (m, k, d)
CASE = 'INT';               % 'INT' -> interpolation range, 'EXT' -> extrapolation
EXTR_GAIN = 1.5;            % extrapolation range gain

delta_lbls = ["$\delta_m$","$\delta_k$", "$\delta_d$"];
rem = setdiff([2,3,4], ID2, 'sorted');     % remaining 2 axes
xaxis_lbl = delta_lbls(ID2 - 1);
title_lbls = delta_lbls(rem - 1);

switch CASE
    case 'INT'
        x1 = logspace(-2,1,101);                                                % [-0.01, 10] rad/s
        x2 = linspace(AS_loew.xlim{2}(1), AS_loew.xlim{2}(2) , 101) + rand(1)/100; 
    case 'EXT'
        x1 = logspace(-3,2,100);                                                % [-0.001, 100] rad/s
        x2 = EXTR_GAIN * linspace(AS_loew.xlim{2}(1), AS_loew.xlim{2}(2) , 101) + rand(1)/100; 
end
[X,Y] = meshgrid(x1,x2);
tab_ref = zeros(numel(x2),numel(x1));
tab_app1 = zeros(numel(x2),numel(x1));

rnd_p = -1 + 2*rand(1,2);            % for FULL space 
H = @(x) eval_msd_modal(x,params); 

for ii = 1:numel(x1)
    for jj = 1:numel(x2)
        s = 1j*x1(ii);             % IMAG !
        p = [x2(jj) rnd_p]; 
        tab_ref(jj,ii)  = H([s, p]);
        tab_app1(jj,ii) = r_loeAS([s, p * U1]);
    end
end

tab_ref_db = 20*log10(abs(tab_ref));                 % gain [dB]
tab_approx_db = 20*log10(abs(tab_app1));

abs_err = abs(tab_ref - tab_app1); 
% error = log10(abs_err ./ max(abs(tab_ref(:))));     % log relative error over max
error = log10(abs_err ./ abs(tab_ref));               % log relative error
% error = log10(abs_err );                            % log abs error


t1_str = "For " +title_lbls(1) +" = " + num2str(rnd_p(1),3) + ", " +title_lbls(2) +" = "+ num2str(rnd_p(2),3);
% t_str = "pROM order ("+num2str(i1_r.ord)+")";

figure, 
t = tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
t1 = nexttile(t); 
surf(X,Y,tab_approx_db,'EdgeColor','none'), hold on;  grid on
surf(X,Y,tab_ref_db,'EdgeColor','k','FaceColor','none','LineWidth',0.1)
view(25,15)
% scatter3(x1(col_idx),x2(row_idx),tab_approx_db(row_idx,col_idx),'r.') % max error point 
xlabel('frequency [rad/s]','Interpreter','latex','FontSize',10)
ylabel(xaxis_lbl,'Interpreter','latex','FontSize',12)
zlabel('magnitude [dB]','Interpreter','latex','FontSize',10)
title(t1_str,'Interpreter','latex','FontSize',12)
zlim([min(tab_ref_db(:)) max(tab_ref_db(:))]), 
set(gca,'xscale','log'), 
axis tight, 

t2 = nexttile(t); 
imagesc(error,'XData',x1,'YData',x2)
hold on, grid on, 
xlabel('frequency [rad/s]','Interpreter','latex','FontSize',10)
ylabel(xaxis_lbl,'Interpreter','latex','FontSize',12)
title(t2,'Log relative error','Interpreter','latex','FontSize',12)
colorbar,
set(gca,'xscale','log')


%% ROM lfr
[AS_loew.g, AS_loew.g_info] = mlf.tf_monomial(i1_AS.pc,i1_AS.w,i1_AS.c,false);       % Loewner tf in monomial basis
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
FOM = get_FOM_msd(params);
%% Error system one
min_ = -1;
max_ = 1;
param_vals = min_ + (max_ - min_) .*rand(1,3);
% param_vals = [0,0,0];
param_str = sprintf("$\\delta_m$ = %.3f, $\\delta_k$ = %.3f, $\\delta_d$ = %.3f",param_vals);
[error_sys, FOM1, ROM1] = get_error_sys_AS(FOM.sys, AS_loew.ROM, param_vals, U1);

omega = logspace(-3,2,201);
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
% semilogx(omega,squeeze(phase_e)-2*360,'b.', 'LineWidth', 1.2);grid on;
xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
ylabel("phase [deg]",'Interpreter','latex','FontSize',12);
% set(findall(gcf, 'Type', 'line'), 'LineWidth', 1.2);
legend(t2,[s1,s2,s3],'Location','best', 'interpreter','latex','FontSize',9)

figure, t = tiledlayout(1,2,'TileSpacing','compact','Padding','tight');
t2 = nexttile(t); step(FOM1); hold on; step(ROM1,'r--'); grid on;
legend("FOM","ROM",'Location','best','interpreter','latex');%ylim([0,2])
t3 = nexttile(t); pzmap(FOM1); hold on; pzmap(ROM1,'r--'); 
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


% Mgrid3 = gridureal(FOM.sys,'d_m',3,'d_k',3,'d_c',3); 
% figure,bode(FOM.sys, Mgrid3);
% figure,pzmap(FOM.sys, Mgrid3);

% ROMgrid = gridureal(AS_loew.ROM,'d_x1',5); 
% figure,bode(AS_loew.ROM, ROMgrid, omega);
% figure,pzmap(AS_loew.ROM, ROMgrid);
