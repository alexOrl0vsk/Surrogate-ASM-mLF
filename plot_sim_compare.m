function [out] = plot_sim_compare(config)
%PLOT_SIM_COMPARE Plot simulation errors FOM vs ROM1 vs ROM2 
arguments
    config struct
end
missing = [~isfield(config,'FOM'), ~isfield(config,'ROM1'), ~isfield(config,'ROM2')];  % required args
if any(missing)
    miss_strs = ["FOM","ROM1","ROM2"];
    miss_str = miss_strs(missing);
    error("Config is missing field(s) :: %s",join(miss_str,', '))
end

if ~isfield(config,'input')
    u = idinput(2000,'rgs');        % default input signal
else
    u = config.input;
end

if ~isfield(config,'input_name')
    u_lbl = "Input signal";         % default input signal name
else
    u_lbl = config.input_name;
end

if ~isfield(config,'sim_time')      % default sim time
    tt = linspace(0,10,length(u));
else
    tt = config.sim_time;
end

if isfield(config,'fig_name')      % provide fig name
    fig_name = config.fig_name;
end

if isfield(config,'rom_lbls')      % provide legends for ROM1 and ROM2 (array of strings)
    rom1_lbl = config.rom_lbls(1);
    rom2_lbl = config.rom_lbls(2);
else
    rom1_lbl = "$\mathrm{ROM}_1$";   % default legend
    rom2_lbl = "$\mathrm{ROM}_2$";
end


[y_FOM, t_FOM] = lsim(config.FOM,u,tt);
[y_ROM1, t_ROM1] = lsim(config.ROM1,u,tt);
[y_ROM2, t_ROM2] = lsim(config.ROM2,u,tt);

u_max = max(abs(u(:)));
% err1 = y_FOM - y_ROM1;
% err2 = y_FOM - y_ROM2;


if exist('fig_name','var')
    figure("Name", fig_name)
else 
    figure
end

tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
t1 = nexttile;
plot(tt,u,'b', 'LineWidth', 1.2);  grid on;
xlabel(t1,"time [s]",'Interpreter','latex','FontSize',12);
ylabel(t1,"input u(t) [N]",'Interpreter','latex','FontSize',12);
ylim([-1.1*u_max 1.1*u_max])
title(t1,u_lbl,'Interpreter','latex','FontSize',14);

t2 = nexttile;
plot(t_FOM,y_FOM,'k', 'LineWidth', 1.2); hold on; grid on;
plot(t_ROM1,y_ROM1,'r--', 'LineWidth', 1.2); 
plot(t_ROM2,y_ROM2,'b--', 'LineWidth', 1.2); 

% plot(tt1,err1,'m', 'LineWidth', 1.2);  grid on;
% plot(tt1,err1,'m', 'LineWidth', 1.2);  grid on;
legend(t2,"FOM",rom1_lbl,rom2_lbl,'Interpreter','latex','FontSize',12,"Location",'best')
xlabel(t2,"time [s]",'Interpreter','latex','FontSize',12);
ylabel(t2,"output y (t) [m]",'Interpreter','latex','FontSize',12);
title(t2,"Simulation output",'Interpreter','latex','FontSize',14);

if isfield(config,'fig_size')
    loc = config.fig_size;
    set(gcf,'position',[loc(1),loc(2),loc(3),loc(4)])
end




end