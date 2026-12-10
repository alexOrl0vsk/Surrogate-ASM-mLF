function [H_e, FOM1, ROM1, ROM1_stab] = force_stab_AS(FOM, ROM, param_vals, U1, opt)
% Returns the stabilized error system for active subspace MSD LFR
% :: inputs ::
%      FOM, ROM           --  uss objects with uncertainty names as below
%      param_vals         --  normalized deltas 
%      U1                 --  active subspace projector (np x nr) 
%      opt                --  stabsep options: 'SepTol' and 'Offset'
% :: returns ::
%      [H_e, FOM1, ROM1]  --  error system and separate ss objects
%      lam                --  einvalues of the original system
arguments
    FOM (1,1) uss
    ROM (1,1) uss
    param_vals (1,3) {mustBeNumeric}
    U1 
    opt struct
end

if ~isfield(opt,'tol')
    opt.tol = 10;
end

if ~isfield(opt,'offset')
    opt.offset = 0;
end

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
[ROM1_stab, ~] = stabsep(ROM1,'SepTol',opt.tol,'Offset',opt.offset); % default is 10 -> higher less accurate
H_e = FOM1 - ROM1_stab;
end

% place() is poorly conditioned for keeping the stable poles at same locations
% lam = eig(ROM1.A);
% unstab = lam(real(lam)>0);
% if ~isempty(unstab)
%     stab_ = lam(real(lam)<=0);
%     K = place(ROM1.A, ROM1.B, [-unstab;stab_]);
%     ROM_stab = ss(ROM1.A-ROM1.B*K, ROM1.B, ROM1.C, ROM1.D);
%     ROM1 = ROM_stab;
% end
