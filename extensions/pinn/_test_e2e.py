import sys
sys.path.insert(0, '.')
from extensions.pinn.vtu_parser import load_frame, frame_summary
from extensions.pinn.vm_stress import tissue_stress

vtu = (
    r'D:/New Downloads/a bunch of data (for chris)/'
    r'a bunch of data (for chris)/Cell Adhesion Results/'
    r'0.25_cell_adhesion/EpithelialFillSimulation/'
    r'results_from_time_0/results_1000.vtu'
)

frame = load_frame(vtu)
summ  = frame_summary(frame)
sigma = tissue_stress(frame, lambda_cc=0.25)

print(f'Frame timestep : {frame["timestep"]}')
print(f'n_cells        : {frame["n_cells"]}')
print(f'mean_q         : {summ["mean_q"]:.5f}  (expect ~3.84 for adhesion data)')
print(f'M_11           : {summ["M_11"]:.5f}')
print(f'M_22           : {summ["M_22"]:.5f}')
print(f'anisotropy     : {summ["anisotropy"]:.5f}')
print(f'sigma_xx       : {sigma[0,0]:.4f}')
print(f'sigma_yy       : {sigma[1,1]:.4f}')
print(f'sigma_xy       : {sigma[0,1]:.4f}')
print('Real VTU load: OK')
