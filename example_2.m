%% Synthetic function example 2
clc,clear,close all
rng(42)

const.a = 0.7;
const.b = 0.6;
const.c = 0.2;
f_ = @(x1, x2, x3, x4, x5) exp(const.a .* x1 + const.b .* x2 + const.c .* x3) + cos(pi*x4 + 2*pi.*x5);
H = @(x) f_(x(:,1),x(:,2),x(:,3),x(:,4),x(:,5));

f = sym(f_);
vars = symvar(f); % [x, y]
n_p = length(vars);

dfdx = jacobian(f);
dfdx_ = matlabFunction(dfdx);

% (1) Samples points, collect value and gradient evals & sample variance
M = 100;                          % number of Monter Carlo samples 
xx = -1 + 2 * rand(M,n_p);        % row vectors (M_MC x n_p) 

grad_xx = dfdx_(xx(:,1),xx(:,2),xx(:,3),xx(:,4),xx(:,5));

% Gradient Gram matrix C = E[ dfdx * dfdx' ], where dfdx = [dfdx1 ...
% dfdx_np]'
G = 1/sqrt(M) * grad_xx.'; % normalized gradient

% (2) Compute svd of G = W S V'
[U, S, Vt] = svd(G);
L = diag(S).^2;

% (3) Take the first r colums of W = [ U_active   U_dormant ] 
r = 2;                  % reduced basis order
U1 = U(:, 1:r);         % U1 is (n_p x n_r) = (3 x 2)
U2 = U(:, r+1:end);

% find f(x) ~ g(x1)
x1 = U1' * xx';        % active variables
x2 = U2' * xx';
% x ~ x1 = W W' x 
x_approx = U1 * x1;   

figure,
t = tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
t1 = nexttile();
plot(L./max(L),'r',Marker='*',MarkerSize=10); hold on;
set(gca,'YScale','log'); grid on;
xticks([1:length(L)])
xlabel("$\# \lambda$",'Interpreter', 'latex','FontSize',12);
ylabel('normalized eigenvalue', 'Interpreter', 'latex','FontSize',12);
title("Normalized eigenvalues of C", 'Interpreter', 'latex','FontSize',14)

%% 5-D Loewner fit 
n_pts5 = [10, 10, 10, 10, 10];
xlims5 = {[-1,1], [-1,1], [-1,1], [-1,1], [-1,1]};
log_spaced5 = zeros(1,5);        % all lin-spaced
[p_c,p_r,ip] = get_col_row_data(n_pts5,xlims5,log_spaced5);

[y,x,dim] = mlf.make_tab_vec(H,p_c,p_r);
tab = mlf.vec2mat(y,dim);

opt = [];
opt.ord_tol     = 1e-2;                            % sigma tolerance value
opt.method_null = 'svd0';
opt.method      = 'full';
% opt.ord_obj     = [2 1 1 1];                       % specify order directly 
% opt.ord_N       = 5;
opt.ord_show    = true;
% opt.data_min    = true;
[loew_eval_5d, loew_info_5d] = mlf.alg1(tab,p_c,p_r,opt);
%% Active subspace 2-D Loewner fit
% Make linearly spaced grid in active n_r = 2 variables
n_pts2 = [20, 20];                       
xlim2 = {[-1,1], [-1,1]};
log_spaced_2 = [0,0];                 

[p_c2, p_r2, ip] = get_col_row_data(n_pts2, xlim2, log_spaced_2);

% Hr takes 2-dim row inputs: x is (n_pts x 2)
Hr = @(x) H(x * U1');                          % (x * U1') is (n_pts x 5) 
[y,x,dim] = mlf.make_tab_vec(Hr,p_c2,p_r2); 
tab = mlf.vec2mat(y,dim);

% Use same options as above
[loew_eval_2d, loew_info_2d] = mlf.alg1(tab,p_c2,p_r2,opt);
%% 5-D vs 2-D Loewner plots 

% Specify indices of the 2 plot axes
VARY_idx = [1, 5];

% Random indices of the 2 plot axes
% VARY_idx = randi(5,[1,2]); 
% if VARY_idx(1) == VARY_idx(2)
%     VARY_idx(2) = mod(VARY_idx(2) + 1,5);   % if same indices just shift by 1
% end

% Fixed values for remaining 3 axes
rand_xx = -1 + 2*rand(1,3);  

rem = setdiff(1:5, VARY_idx);
all_x = ["$x_1$","$x_2$","$x_3$","$x_4$","$x_5$"];

x1 = linspace(-1,1,151) + rand/10;
x2 = linspace(-1,1,151) + rand/10;
[X,Y] = meshgrid(x1,x2);

tab_ref = zeros(numel(x2),numel(x1));
tab_approx_5d = zeros(numel(x2),numel(x1));
tab_approx_2d = zeros(numel(x2), numel(x1));

p = zeros(1,5);
for i = 1:numel(x1)
    for j = 1:numel(x2)
        p(VARY_idx(1)) = x1(i);
        p(VARY_idx(2)) = x2(j);
        p(rem) = rand_xx;
        tab_ref(j,i)  = H(p);
        tab_approx_5d(j,i) = loew_eval_5d(p);           % 5-D input
        tab_approx_2d(j,i) = loew_eval_2d(p * U1);      % 2-D input
    end
end

% Errors 
abs_err_5d = abs(tab_ref - tab_approx_5d); 
rel_err_5d = log10(abs_err_5d ./ abs(tab_ref));                % log relative error 
% rel_err_5d = log10(abs_err_5d ./ max(abs(tab_ref(:))));      % log relative error over max 

abs_err_2d = abs(tab_ref - tab_approx_2d); 
rel_err_2d = log10(abs_err_2d ./ abs(tab_ref));                % log relative error 
% rel_err_2d = log10(abs_err_2d ./ max(abs(tab_ref(:))));      % log relative error over max 

rem_str = "for ";
for k = 1:3
    rem_str = rem_str +all_x(rem(k))+" = "+num2str(rand_xx(k),4)+", ";
end
rem_str = extractBefore(rem_str, strlength(rem_str) - 1);

% 5-D model plot
figure; 
tiledlayout(1,2,"TileSpacing","compact",'Padding','compact');
nexttile();
surf(X,Y,tab_approx_5d,'EdgeColor','none'), hold on
surf(X,Y,tab_ref,'EdgeColor','k','FaceColor','none','LineWidth',0.1)
xlabel(all_x(VARY_idx(1)),'Interpreter','latex','FontSize',12)
ylabel(all_x(VARY_idx(2)),'Interpreter','latex','FontSize',12)
zlabel("$f(x)$",'Interpreter','latex','FontSize',12)
str_title =("5-D Loewner model");
title(str_title,'Interpreter','latex','FontSize',14)
zlim([min(tab_ref(:)), max(tab_ref(:))])

nexttile();
imagesc(rel_err_5d,'XData',x1,'YData',x2); grid on;
xlabel("$x_1$",'Interpreter','latex','FontSize',12); ylabel("$x_5$",'Interpreter','latex','FontSize',12)
title('Log relative error','Interpreter','latex','FontSize',14)
colorbar,

% 2-D model plot
figure, t = tiledlayout(1,2,"TileSpacing","compact",'Padding','compact');
nexttile();
surf(X,Y,tab_approx_2d,'EdgeColor','none'), hold on
surf(X,Y,tab_ref,'EdgeColor','k','FaceColor','none','LineWidth',0.1)
xlabel(all_x(VARY_idx(1)),'Interpreter','latex','FontSize',12); 
ylabel(all_x(VARY_idx(2)),'Interpreter','latex','FontSize',12);
zlabel("$f(x)$",'Interpreter','latex','FontSize',12);
title("ASM 2-D Loewner model",'Interpreter','latex','FontSize',14);
zlim([min(tab_ref(:)), max(tab_ref(:))])

nexttile();
imagesc(rel_err_2d,'XData',x1,'YData',x2); grid on;
xlabel("$x_1$",'Interpreter','latex')
ylabel("$x_5$",'Interpreter','latex')
title('Log relative error','Interpreter','latex','FontSize',14);
colorbar,


%% Sufficient reduction plot
M_valid = 10000;     % number of samples 
max_ = 1; min_ = -1;
% xx = min_ + (max_ - min_) * lhsdesign(M,n_p);
xx = min_ + (max_ - min_) * rand(n_p, M_valid);        % col vectors (n_p x M_valid) 

% active_coords = U1' * xx_val ; 
true_evals = zeros(size(xx, 1), 1);
loew_evals = zeros(size(xx, 1), 1);
for i = 1:size(xx, 2)
    true_evals(i) = H(xx(:, i)');      % true values
    loew_evals(i) = loew_eval_2d(xx(:,i)' * U1); % as a row vec
end

% xx(:,ii)' * U1
% U1' * xx(:,ii)

min_f = min(true_evals);
max_f = max(true_evals);

suff_lims = [min_f - 0.1, max_f + 0.1]; 
figure;
scatter(loew_evals, true_evals,  'b.', 'LineWidth', 1); hold on;
plot(suff_lims, suff_lims, 'r--', 'LineWidth', 1);
xlim(suff_lims); 
ylim(suff_lims);
xlabel('Surrogate evaluation $g(W_1^T x)$', 'Interpreter', 'latex');
ylabel('True value f(x)', 'Interpreter', 'latex');
tit_str2 = sprintf("1-D Summary for %d random validation points", M_valid);
title(tit_str2, 'Interpreter', 'latex');
grid on;
%% LFR
rng(42)
[g,info] = mlf.tf_monomial(loew_info_2d.pc, loew_info_2d.w, loew_info_2d.c,false);
% [g2,info2] = mlf.tf_lagrangian(loew_info_2d.pc, loew_info_2d.w, loew_info_2d.c,false);

lfr_2d = sym2lfr(g);
lfr_min = minlfr1(lfr_2d);

uss_2d = lfr2rob(lfr_min)

%% LFR sufficient plot (same plot but slow)
uss_eval_ = @(x) usub_proj(x, U1, uss_2d); % pass full x as a column

% active_coords = U1' * xx_val ; 
true_evals = zeros(size(xx, 1), 1);
lfr_evals = zeros(size(xx, 1), 1);
for i = 1:size(xx, 2)
    true_evals(i) = H(xx(:, i)');      % true values
    lfr_evals(i) = uss_eval_(xx(:,i)); % as a row vec
end

min_f = min(true_evals);
max_f = max(true_evals);

suff_lims = [min_f-0.1, max_f+0.1]; 
figure;
scatter(lfr_evals, true_evals,  'b.', 'LineWidth', 1); hold on;
plot(suff_lims, suff_lims, 'r--', 'LineWidth', 1);
xlim(suff_lims); 
ylim(suff_lims);
xlabel('Surrogate LFR evaluation $g(W_1^T x)$', 'Interpreter', 'latex');
ylabel('True value f(x)', 'Interpreter', 'latex');
tit_str2 = sprintf("1-D Summary for %d random validation points", M_valid);
title(tit_str2, 'Interpreter', 'latex');
grid on;

%% local 
function H = usub_proj(x, W1, lfr_)
% :: inputs ::
%       x      --   column vector (5 x 1) 
%       W1     --   active subspace (5 x 2)
%       lfr_   --   uss object with 2 real uncertainties s1 and s2
    x_act = W1' * x; % active variables (2 x 1)
    s1 = x_act(1);
    s2 = x_act(2);
    H = usubs(lfr_, 's1', s1, 's2', s2);
end