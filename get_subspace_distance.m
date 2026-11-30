function [distance] = get_subspace_distance(X,Y,n)
% Retuns distance between the first n vectors of two subpaces X and Y of same size.
%
%      dist(ran(X), ran(Y)) = || X * X' - Y * Y' || = || X_1' * Y_2 ||
%
% where X_1, Y_1 are the first n < m columns of X = [ X_1 , X_2 ], Y = [ Y_1 , Y_2 ]  
%
% Eq. (3.49) from "Active Subspaces Emerging Ideas for Dimension Reduction in Parameter
% Studies" by Paul Constantine 2015
    if size(X,2) < n || size(Y,2) < n
        error("Inconsistent active subspace size n = (%d) for  X = (%s) , Y = (%s)",n, strjoin(string(size(X)),', '),strjoin(string(size(Y)),', ') )
    end
    if ~isequal(size(X),size(Y))
        warning("Dimensions of subspaces are different: X = (%s) , Y = (%s)",strjoin(string(size(X)),', '),strjoin(string(size(Y)),', '))
    end
    [X,~] = qr(X);
    [Y,~] = qr(Y);
    X1 = X(:,1:n);
    % X2 = X(:,n+1:end);
    % Y1 = Y(:,1:n);
    Y2 = Y(:,n+1:end);  
    distance = norm(X1' * Y2, 2);
    % dist2 = norm(X1 * X1' - Y1 * Y1', 2);
    % diff_ = distance -dist2;

end