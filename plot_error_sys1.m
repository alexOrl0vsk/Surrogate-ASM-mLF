function [out] = plot_error_sys1(config)
% Plots the error system
% :: inputs :: 
%      config                 --  struct with fields:
%               FOM           --  FOM uss object
%               ROM           --  ROM uss object
%               param_val     --  3 normalized uncertainties
%               ASM           --  (optional) bool, if true, must also have U1
%               U1            --  (optional) projector for ASM
%               omega         --  (optional) custom frequency grid
%               step_p        --  (optional) step response time
%               save          --  (optional) bool, save the figure
%               save_name     --  (optional) name for figure save
%               fig_szie      --  (optional) [x0, y0, w, h], custom figure size
%               fig_name      --  (optional) string, figure name
%               variant       --  (optional) int, 1 (default), 2 or 4 plots 
arguments
    config struct
end
missing = [~isfield(config,'FOM'), ~isfield(config,'ROM'), ~isfield(config,'param_val')];
if any(missing)
    miss_strs = ["FOM","ROM","param_val"];
    miss_str = miss_strs(missing);
    error("Config is missing field(s) :: %s",join(miss_str,', '))
end

if ~isfield(config,'ASM')
    asm_ = false;
else 
    asm_ = config.ASM;
end

if ~isfield(config,'variant') 
    variant = 1;                % FOM/ROM FRF plots with error sys overlaid
else
    variant = config.variant;
end

switch variant 
    case 1                      % 1 fig, FRF plots with error sys overlaid
        lay1 = 1; lay2 = 1;
        size1 = 560; size2 = 420;
    case 2                      % FRF plots + step response
        lay1 = 1; lay2 = 2;
        size1 = 800; size2 = 400;
    case 4                      % variant 2 + error sys + pzmap
        lay1 = 2; lay2 = 2;
        size1 = 1000; size2 = 600;
    otherwise
        error("Invalid variant option, choose 1, 2 or 4, got: %d",num2str(variant))
end

param_val = config.param_val;
FOM = config.FOM;
ROM = config.ROM;

if asm_
    if ~isfield(config,'U1')
        error("Projector for ASM not specified.")
    end
    U1 = config.U1;
    [error_sys, FOM1, ROM1] = get_error_sys_AS(FOM, ROM, param_val, U1);
else
    [error_sys, FOM1, ROM1] = get_error_sys(FOM, ROM, param_val);
end

if ~isfield(config,'omega')
    omega = logspace(-2,2,100);
else
    omega = config.omega;
end

[mag_FOM, phase_FOM] = bode(FOM1,omega);
[mag_ROM, phase_ROM] = bode(ROM1,omega);
[mag_e, ~] = bode(error_sys,omega);

param_str = sprintf("$\\delta_m$ = %.3f, $\\delta_k$ = %.3f, $\\delta_d$ = %.3f",param_val);

if isfield(config,'fig_name') && isstring(config.fig_name)
    figure("Name", config.fig_name);
else 
    figure;
end
t = tiledlayout(lay1,lay2,'TileSpacing','compact','Padding','tight');

if variant == 1  % one plot

    title(t,"Bode for "+ param_str,'Interpreter','latex','FontSize',14);
    t_bode = tiledlayout(t,2,1,'TileSpacing','compact','Padding','tight'); % Bode
    t_bode.Layout.Tile = 1;  
    
    t_bode1 = nexttile(t_bode);  % Bode MAG
    ax1 = semilogx(omega,20*log10(squeeze(mag_FOM)),'k', 'LineWidth', 1.2,'DisplayName',"$\Sigma$"); hold on;
    ax2 = semilogx(omega,20*log10(squeeze(mag_ROM)),'r--', 'LineWidth', 1.2,'DisplayName',"$\Sigma_r$"); grid on;
    ax3 = semilogx(omega,20*log10(squeeze(mag_e)),'b.', 'LineWidth', 1.2,'DisplayName',"$\Sigma - \Sigma_r$"); grid on;
    ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
    
    t_bode2 = nexttile(t_bode);   % Bode PHASE
    semilogx(omega,wrapTo360(squeeze(phase_FOM))-360,'k', 'LineWidth', 1.2); hold on;
    semilogx(omega,wrapTo360(squeeze(phase_ROM))-360,'r--', 'LineWidth', 1.2);grid on;
    ylabel("phase [deg]",'Interpreter','latex','FontSize',12);
    xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
    legend(t_bode2,[ax1,ax2,ax3], 'Interpreter','latex','FontSize',12, 'Location','best')

else   %---------------------- << 2 or 4 plots >> --------------------------------------------% 
    if ~isfield(config,'step_t')
        step_t = 120;
    else
        step_t = config.step_t;
    end
    
    [step_fom, t_fom] = step(FOM1,step_t);
    [step_rom, t_rom] = step(ROM1,step_t);
    
    
    title(t,"For "+ param_str,'Interpreter','latex','FontSize',14);
    t_bode = tiledlayout(t,2,1,'TileSpacing','compact','Padding','tight'); % Bode
    t_bode.Layout.Tile = 1;  
    
    t_bode1 = nexttile(t_bode);  % Bode MAG
    semilogx(omega,20*log10(squeeze(mag_FOM)),'k', 'LineWidth', 1.2,'DisplayName','FOM'); hold on;
    semilogx(omega,20*log10(squeeze(mag_ROM)),'r--', 'LineWidth', 1.2,'DisplayName','ROM'); grid on;
    ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
    % ylim([-80, 25])

    t_bode2 = nexttile(t_bode);   % Bode PHASE
    semilogx(omega,wrapTo360(squeeze(phase_FOM))-360,'k', 'LineWidth', 1.2); hold on;
    semilogx(omega,wrapTo360(squeeze(phase_ROM))-360,'r--', 'LineWidth', 1.2);grid on;
    ylabel("phase [deg]",'Interpreter','latex','FontSize',12);
    xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
    title(t_bode,"Bode plots",'Interpreter','latex','FontSize',14);

    
    t2 =  nexttile(t);   % STEP
    plot(t_fom, step_fom,'k','LineWidth',1.2); hold on;
    plot(t_rom, step_rom,'r--','LineWidth',1.2);
    xlabel("time [s]",'Interpreter','latex','FontSize',12);
    ylabel("y(t) [m] ",'Interpreter','latex','FontSize',12);
    grid on;ylim([0,1.1*max(max(step_fom), max(step_rom))]);
    xlim([0, min([step_t,t_fom(end),t_rom(end)])])
    legend("$\Sigma$", "$\Sigma_r$", 'Location','Best', 'Interpreter','latex','FontSize',12)
    title(t2,"Step response",'Interpreter','latex','FontSize',14)
    
    if variant == 4   % 4 plots 
        t3 = nexttile(t);    % Bode ERROR MAG
        semilogx(omega,20*log10(squeeze(mag_e)),'bd', 'LineWidth', 1.2, 'MarkerSize', 1.2); grid on; hold on;
        ylabel("magnitude [dB]",'Interpreter','latex','FontSize',12);
        xlabel("frequency [rad/s]",'Interpreter','latex','FontSize',12);
        title(t3,"Bode for the error system $\Sigma - \Sigma_r$",'Interpreter','latex','FontSize',14);
    
        t4 =  nexttile(t);   % PZMAP
        pzmap(FOM1,'k'); hold on; 
        pzmap(ROM1,'r'); 
        legend("FOM", "ROM", 'Location','best', 'Interpreter','latex','FontSize',12)
        % title(t4,"Pole-Zero map",'Interpreter','latex','FontSize',12);
    end

end

if ~isfield(config,'fig_size')
    set(gcf,'position',[100,100,size1,size2]) 
else
    fig_loc = config.fig_size;
    set(gcf,'position',[fig_loc(1),fig_loc(2),fig_loc(3),fig_loc(4)])
end

out.FOM1 = FOM1;
out.ROM1 = ROM1;
out.error_sys = error_sys;

if isfield(config,'save') && config.save
    if ~isfield(config,'save_name')
        name = "plot_error_sys_save_" + num2str(randi(10000)) + ".png";
    else
        name = config.save_name;
    end
    exportgraphics(gcf, name, "Resolution", 600);
end


end