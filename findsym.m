function [r] = findsym(S,n)
% Finds the variables in a symbolic expression or matrix.
% https://math.jhu.edu/~shiffman/370/help/toolbox/symbolic/findsym.html
% Syntax
% 
%     r = findsym(S)
%     r = findsym(S,n)
% 
% Description
% findsym(S) returns all symbolic variables in S in alphabetical order, separated by commas. If S does not contain any variables, findsym returns an empty string.
% 
% findsym(S,n) returns the n variables alphabetically closest to x.
% 
% Note
% A symbolic variable is an alphanumeric name, other than i or j, that begins with an alphabetic character.

if nargin < 2
    vars = symvar(S);
else
    vars = symvar(S,n);
end

if isempty(vars)
    r = '';
    return;
end

% Convert symbolic vector or cell array to a cell array of character vectors
if isa(vars, 'sym')
    vars_cell = arrayfun(@char, vars, 'UniformOutput', false);
elseif iscell(vars)
    vars_cell = vars;
else
    vars_cell = cellstr(string(vars));
end

% Join the variable names with commas and spaces to match original behavior
r = strjoin(vars_cell, ', ');
end

