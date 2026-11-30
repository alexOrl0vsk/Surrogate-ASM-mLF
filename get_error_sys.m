function [H_e, FOM1, ROM1] = get_error_sys(FOM, ROM, param_vals)
% :: inputs ::
%      FOM, ROM           --  uss objects with uncertainty names as below
%      param_vals         --  normalized deltas 
% :: returns ::
%      [H_e, FOM1, ROM1]  --  error system and separate ss objects
arguments
    FOM (1,1) uss
    ROM (1,1) uss
    param_vals (1,3) {mustBeNumeric}
end
m = param_vals(1);
k = param_vals(2);
c = param_vals(3);
FOM1 = usubs(FOM,'d_m',m,'d_k',k,'d_c',c);
ROM1 = usubs(ROM,'d_m',m,'d_k',k,'d_c',c);
ROM1 = minreal(ROM1);
H_e = FOM1 - ROM1;
end