function params = get_msd_params(N)
% Returns the default MSD params for N masses
arguments
    N (1,1) {mustBeNumeric,mustBePositive,mustBeInteger}
end
% number of masses   
params.N = N;                         
% nominal values
params.m_nom = 1;
params.k_nom = 1;
params.d_nom = 1;
params.k_wall_nom = 1;
params.d_wall_nom = 1;
% weights 
params.W_m = 0.75;     
params.W_k = 0.75;
params.W_d = 0.75;
% input output
params.B = [zeros(params.N-1,1);1];        % on last mass
params.C = [zeros(1,params.N-1),1];        % lass mass position
% params.C = [zeros(1,params.N-3),1,0,0];
params.Q_tri = gallery('tridiag',params.N,-1,2,-1); 
params.Q_tri(1,1) = 1; 
params.Q_tri(params.N,params.N) = 1;
end