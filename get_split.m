function [p_c, p_r, ip] = get_split(params)
% Returns the column / row points for selected cases. 
% To make complex conj with real part, just add the +- sigma to partitions.
%
% :: inputs ::
%               n_pts         --  (1 x n_pts) vector 
%               xlim          --  (1 x n_pts) cell 
%               spaces        --  (1 x n_pts) cell of strings 
%               epsilon       --  (optional) epsilon shift
% :: returns ::
%               p_c, p_r    --  (1 x N_params) cells
%               ip          --  all interpolation points cell array
arguments
    params struct
end
n_pts  = params.n_pts;
xlim   = params.xlim;
spaces = params.spaces; 
if ~isfield(params,'epsilon')
    eps_   = 0.1;
else
    eps_   = params.epsilon;
end

p_c = cell(1, numel(n_pts)); 
p_r = cell(1, numel(n_pts)); 
ip = cell(1, numel(n_pts)); 
for i = 1:numel(n_pts)
    lim = xlim{i};
    N = n_pts(i);
    is_real_ = isreal(lim);
    if ~is_real_
        jj = 1j;
    else
        jj = 1;
    end
    space_ = lower(spaces{i});
    if startsWith(space_, "conj") && is_real_
        warning("Conjugate option selected with a real grid")
    end
    switch space_
        case "even_odd_lin"
            pts  = linspace(lim(1), lim(2), N);
            lam_ = pts(1:2:end);
            mu_  = pts(2:2:end);
        case "even_odd_log"
            pts  = jj .* logspace(log10(abs(lim(1))), log10(abs(lim(2))), N);
            lam_ = pts(1:2:end);
            mu_  = pts(2:2:end);
        case "even_odd_cheb"
            k = (0:N-1) + 0.5; % type 1
            % k = (1:N); % type 2   
            cheb = 0.5.*(lim(1) + lim(2)) + 0.5*(lim(1) - lim(2)) * cos(k .* pi ./ N);
            lam_ = cheb(1:2:end);
            mu_  = cheb(2:2:end);
        case "eps_lin"
            lam_ = linspace(lim(1), lim(2), N/2);
            mu_  = linspace(lim(1), lim(2), N/2) + jj * eps_;
        case "eps_log"
            if ~is_real_
                lam_ = jj .* logspace(log10(abs(lim(1))), log10(abs(lim(2))), N/2);  
                mu_  = jj .* (logspace(log10(abs(lim(1))), log10(abs(lim(2))), N/2) + eps_);
            else
                lam_ = jj .* logspace(log10(lim(1)), log10(lim(2)), N/2);  
                mu_  = jj .* (logspace(log10(lim(1)), log10(lim(2)), N/2) + eps_);
            end
        case "eps_cheb"
            n = N/2;
            k = (0:n-1) + 0.5;
            lam_ = 0.5.*(lim(1) + lim(2)) + 0.5.*(lim(2) - lim(1)) .* cos(k.*pi ./ n);
            mu_  = 0.5.*(lim(1) + lim(2)) + 0.5.*(lim(2) - lim(1)) .* cos(k.*pi ./ n) + jj .* eps_;
        case "conj_lin"
            lam_ = linspace(lim(1), lim(2), N/4);
            lam_ = sort([lam_, conj(lam_)]);
            mu_  = linspace(lim(1), lim(2), N/4) + jj .* eps_;
            mu_  = sort([mu_, conj(mu_)]);
        case "conj_log"
            lam_ = 1j .* logspace(log10(abs(lim(1))), log10(abs(lim(2))), N/4);
            lam_ = sort([lam_, conj(lam_)]);
            mu_  = 1j .* (logspace(log10(abs(lim(1))), log10(abs(lim(2))), N/4) + eps_);
            mu_  = sort([mu_, conj(mu_)]);
        case "conj_cheb"
            n = N/4;
            k = (0:n-1) + 0.5;
            lam_ = 0.5.*(lim(1) + lim(2)) + 0.5.*(lim(2) - lim(1)) .* cos(k.*pi ./ n);
            lam_ = sort([lam_, conj(lam_)]);
            mu_  = 0.5.*(lim(1) + lim(2)) + 0.5.*(lim(2) - lim(1)) .* cos(k.*pi ./ n) + jj .* eps_;
            mu_  = sort([mu_, conj(mu_)]);
        otherwise
            error("Invalid spacing name: %s",space_)
    end
    ip{i} = [lam_, mu_];
    p_c{i} = lam_;
    p_r{i} = mu_;   
end
end