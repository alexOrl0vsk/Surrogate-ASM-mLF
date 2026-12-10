function [out] = plot_sim_error(FOM,ROM)
%PLOT_SIM_ERROR Summary of this function goes here
%   Detailed explanation goes here
fig_loc = [100,100, 1000, 600];

N_id = 8192;  % number of samples
T_end = 100;

A = 10;       % PRBS amplitude
clock = 10;   % PRBS clock period 

r1 = idinput(N_id,'sine',[0.01 50],[-A A],[100,10,1]);  % [NumSinusoids,NumTrials,GridSkip]
r2 = idinput(N_id,'prbs',[0 1/clock],[-A A]); % 

% r2 = idinput(N_id,'rbs',[0,0.05]);
% r2 = idinput(N_id,'rgs',[0.01 50],[-A A]);


% r1 = r1 + 0.25 * A * randn([N_id,1]);    % normal noise
% r2 = r2 + 0.25 * A * randn([N_id,1]);

tt = linspace(0,T_end,N_id);

[y1_FOM, tt1] = lsim(FOM,r1,tt);
[y2_FOM, tt2] = lsim(FOM,r2,tt);

[y1_ROM, tt1] = lsim(ROM,r1,tt);
[y2_ROM, tt2] = lsim(ROM,r2,tt);

err1 = y1_FOM - y1_ROM;
err2 = y2_FOM - y2_ROM;

figure,tiledlayout(2,2,'TileSpacing','compact','Padding','compact');

t1 = nexttile;
plot(tt2,r1,'b', 'LineWidth', 1.2);
xlabel(t1,"time [s]",'Interpreter','latex','FontSize',12);
ylabel(t1,"Input u(t) [N]",'Interpreter','latex','FontSize',12);
ylim([-1.1*A 1.1*A])
title(t1,"Random phase multisine",'Interpreter','latex','FontSize',14);
t2 = nexttile;
plot(tt1,y1_FOM,'k', 'LineWidth', 1.2); hold on;
plot(tt1,y1_ROM,'r--', 'LineWidth', 1.2); 
plot(tt1,err1,'b', 'LineWidth', 1.2);  grid on;
legend(t2,"FOM","ROM","error")
xlabel(t2,"time [s]",'Interpreter','latex','FontSize',12);
ylabel(t2,"position [m]",'Interpreter','latex','FontSize',12);
title(t2,"Multisine simulation output",'Interpreter','latex','FontSize',14);

t3 = nexttile;
plot(tt2,r2,'b', 'LineWidth', 1.2); grid on;
xlabel(t3,"time [s]",'Interpreter','latex','FontSize',12);
ylabel(t3,"Input u(t) [N]",'Interpreter','latex','FontSize',12);
title(t3,"PRBS input signal",'Interpreter','latex','FontSize',14);
ylim([-1.1*A 1.1*A])
set(gcf,'position',[fig_loc(1),fig_loc(2),fig_loc(3),fig_loc(4)])
t4 = nexttile;
plot(tt2,y2_FOM,'k', 'LineWidth', 1.2);  hold on;
plot(tt2,y2_ROM,'r--', 'LineWidth', 1.2); 
plot(tt2,err2,'b', 'LineWidth', 1.2); grid on;
legend(t4,"FOM","ROM","error")
xlabel(t4,"time [s]",'Interpreter','latex','FontSize',12);
ylabel(t4,"position [m]",'Interpreter','latex','FontSize',12);
title(t4,"PRBS simulation output",'Interpreter','latex','FontSize',14);


end

