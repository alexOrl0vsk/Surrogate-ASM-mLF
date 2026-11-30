function [p_c, p_r, ip] = get_col_row_data(n_pts, xlim, log_)
% Older version of get_split(), kept for reproducibility.
%
% :: inputs ::
%               n_pts       --  (1 x n_pts) vector 
%               xlim        --  (1 x n_pts) cell 
%               log_        --  (1 x n_pts) vector 
% :: returns ::
%               p_c, p_r    --  (1 x N_params) cells
%               ip          --  all interpolation points cell array
EPSILON = 0.1;
p_c = cell(1, numel(n_pts)); 
p_r = cell(1, numel(n_pts)); 
ip = cell(1, numel(n_pts)); 
for i = 1:numel(n_pts)
    lim = xlim{i};
    N = n_pts(i);
    if log_(i)
        lam_ = 1j .* logspace(log10(abs(lim(1))), log10(abs(lim(2))), N/4);
        lam_ = sort([lam_, conj(lam_)]);
        mu_ = 1j .* (logspace(log10(abs(lim(1))), log10(abs(lim(2))), N/4) + EPSILON);
        mu_ = sort([mu_, conj(mu_)]);

        ip{i} = [lam_, mu_];
        p_c{i} = lam_;
        p_r{i} = mu_;
        continue
        % pts_c = [pts_neg , pts_pos];
        % pts_r = pts_c + EPSILON; % approximate Hermite
        % pts = sort([pts_c, pts_r]);
        % if ~isreal(lim)
        %     pts = 1j * pts;  % grid was imag 
        % end
    else
        pts = linspace(lim(1), lim(2), N);
    end
    % Even Odd split
    p_c{i} = pts(1:2:end);
    p_r{i} = pts(2:2:end);

    ip{i} = [p_c{i}, p_r{i}];
end
end