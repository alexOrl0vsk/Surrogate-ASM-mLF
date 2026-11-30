function [H_e, FOM1, ROM1] = get_error_sys_AS(FOM, ROM, param_vals, U1)
% Returns the error system for active subspace MSD LFR
% :: inputs ::
%      FOM, ROM           --  uss objects with uncertainty names as below
%      param_vals         --  normalized deltas 
%      U1                 --  active subspace projector (np x nr) 
% :: returns ::
%      [H_e, FOM1, ROM1]  --  error system and separate ss objects
m = param_vals(1);
k = param_vals(2);
c = param_vals(3);
param_vals = param_vals(:);         % column (3 x 1)
d_AS = U1' * param_vals;            % (n_r x 1)
n_r = size(U1,2);
switch n_r
    case 3
        ROM1 = usubs(ROM,'d_x1',d_AS(1),'d_x2',d_AS(2),'d_x3',d_AS(3));   % no reduction, but orthogonal
    case 2
        ROM1 = usubs(ROM,'d_x1',d_AS(1),'d_x2',d_AS(2));                  % 2-dim AS
    case 1
        ROM1 = usubs(ROM,'d_x1',d_AS(1));                                 % 1-dim AS
    otherwise
        error("Wrong projector dimensions")
end
FOM1 = usubs(FOM,'d_m',m,'d_k',k,'d_c',c);
ROM1 = minreal(ROM1);
H_e = FOM1 - ROM1;
end