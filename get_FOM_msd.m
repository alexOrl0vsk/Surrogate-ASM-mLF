function FOM = get_FOM_msd(params)
% Returns the full order model for simplified MSD
% :: inputs ::
%           params    --  struct with MSD config fields named as below:
%
%      :: General :: 
%           params.N           --  number of masses
%           params.B           --  (N, n_u) input matrix 
%           params.C           --  (n_y, N) output matrix 
%           params.Q_tri       --  (N x N) coupling matrix
%     
%      :: Nominal values :: 
%           params.m_nom       --  nominal mass value
%           params.k_nom       --  nominal stiffness value
%           params.d_nom       --  nominal damping value
%           params.k_wall_nom  --  nominal wall stiffness value
%           params.d_wall_nom  --  nominal wall damping value
%     
%      :: Weights :: 
%           params.W_m         --  mass weight
%           params.W_k         --  stiffness weight
%           params.W_d         --  damping weight
%
arguments
    params struct
end
FOM.delta_m = ureal('d_m', 0, 'range', [-1,1]);
FOM.delta_d = ureal('d_c', 0, 'range', [-1,1]);
FOM.delta_k = ureal('d_k', 0, 'range', [-1,1]); 

FOM.p_m = params.m_nom + params.W_m * FOM.delta_m;
FOM.p_k = params.k_nom + params.W_k * FOM.delta_k;
FOM.p_d = params.d_nom + params.W_d * FOM.delta_d;

if ~isfield(params,'nominal_masses')
    M = eye(params.N);
else
    M = diag(params.nominal_masses);  % ! this is not supported by eval_modal_msd() !
end

FOM.M = FOM.p_m * M;
FOM.K = params.k_wall_nom * eye(params.N) + FOM.p_k * params.Q_tri;
FOM.D = params.d_wall_nom * eye(params.N) + FOM.p_d * params.Q_tri;

FOM.A = [zeros(params.N,params.N), eye(params.N);
         -FOM.M \ FOM.K, -FOM.M \ FOM.D];
FOM.B = [zeros(params.N, size(params.B,2)); FOM.M \ params.B];      
FOM.C = [params.C, zeros(size(params.C,1), params.N)];               

FOM.sys = ss(FOM.A,FOM.B,FOM.C,0);
end