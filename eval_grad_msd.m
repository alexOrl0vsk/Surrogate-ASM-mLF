function grad_H = eval_grad_msd(s, deltas, params)
% Evalute simplified MSD gradient 
% :: inputs :: 
%       s        --   Laplace variable
%       deltas   --   normalized uncertainties [delta_m; delta_k; delta_d]
%       params   --   stuct with MSD data
arguments
    s (1,1) {mustBeNumeric}
    deltas (1,3) {mustBeNumeric}
    params struct 
end
I = eye(params.N);
p_m = params.m_nom + params.W_m * deltas(1);
p_k = params.k_nom + params.W_k * deltas(2);
p_d = params.d_nom + params.W_d * deltas(3);

M = p_m *eye(params.N);
K = params.k_wall_nom * I + p_k * params.Q_tri;
D = params.d_wall_nom * I + p_d * params.Q_tri;

Q = s^2 * M + s * D + K;

CQ_inv = params.C / Q;   % C * inv(Q)
Q_invB = Q \ params.B;   % inv(Q) * B

dHdm = -CQ_inv * (s^2 * params.W_m * I) * Q_invB;
dHdk = -CQ_inv * (params.W_k * params.Q_tri) * Q_invB;
dHdd = -CQ_inv * (s * params.W_d * params.Q_tri) * Q_invB;

grad_H = [dHdm;dHdk;dHdd];

end