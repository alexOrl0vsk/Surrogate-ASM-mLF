function [out] = run(loew_opts, config)
%RUN fit a multivarite Loewner model to 3-param MSD 
% :: inputs :: 
%      loew_opts              --  struct with fields:
%               n_pts         --  (1 x n_pts) vector 
%               xlim          --  (1 x n_pts) cell 
%               spaces        --  (1 x n_pts) cell of strings 
%               epsilon       --  (optional) epsilon shift
%
%      config                 --  struct with mLF fields + extras: 
%               ASM           --  bool, if true, then must also have:
%               H_act         --  handle to ridge approximation
% :: outputs :: 
%      out   --  struct with mLF model and data used for it constuction. 

% Active subspace (config needs to have H_act and U_act objects)
if ~isfield(config,'ASM')
    ASM_ = false;
else
    ASM_ = config.ASM;
end

if ASM_ && ~isfield(config,'H_act')
    error("ASM option needs a projector and fun handle")
end
if ASM_ 
    H = config.H_act;
else
    H = config.H;
end

[p_c, p_r, ~] = get_split(loew_opts);
ok = mlf.check(p_c,p_r);
if ~ok
    error("Sample sets not disjoint")
end

[y,~,dim] = mlf.make_tab_vec(H, p_c, p_r);
tab = mlf.vec2mat(y,dim);
[g_lag, g_info] = mlf.alg1(tab, p_c, p_r, config);  % config must have mLF options !

out.loew_tf = g_lag;
out.loew_info = g_info;
out.tab = tab;
out.p_c = p_c; 
out.p_r = p_r; 
end

