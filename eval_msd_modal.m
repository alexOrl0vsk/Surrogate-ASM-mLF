function H_evals = eval_msd_modal(x, params)
% Evaluates MSD transfer function for frequency & param combination x. 
% This only works for MSD with same mass values.
%
% :: inputs ::
%      x        -- shape (n_evals, 4) with x(i,:) = (s, m, k, d)
%      params   -- struct with MSD configuration 
% :: returns ::
%      H_evals  -- tf evaluations row vectors (n_evals, n_y)

[V, L_q] = eig(full(params.Q_tri));
lam_q = diag(L_q)'; % (1 x N) 
modal_residues = (params.C * V) .* (V' * params.B)'; % (1 x N)

s = x(:,1);          % (n_evals x 1)
delta_m = x(:,2);
delta_k = x(:,3);
delta_d = x(:,4);

p_m = params.m_nom + params.W_m * delta_m; 
p_k = params.k_nom + params.W_k * delta_k;
p_d = params.d_nom + params.W_d * delta_d;

M_grid = p_m * ones(1, params.N);            % (n_evals x N)
K_grid = params.k_wall_nom + p_k * lam_q;
D_grid = params.d_wall_nom + p_d * lam_q;

denom = (s.^2 .* M_grid) + (s .* D_grid) + K_grid;
H_evals = sum(modal_residues ./ denom, 2);
end