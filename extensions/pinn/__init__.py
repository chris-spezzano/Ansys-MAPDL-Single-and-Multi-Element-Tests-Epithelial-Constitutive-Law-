"""
MAPDL PINN Sub-package — constitutive parameter identification from
Chaste vertex model data.

Pipeline overview
-----------------
  vtu_parser   → load_frame()       raw VTU → per-cell geometry (A, P, q, M_ij)
  vm_stress    → tissue_stress()    NH energy → virial Cauchy stress (ground truth)
  dataset      → ChasteDataset      assemble all conditions/frames into one corpus
  pinn_model   → EpithelialPINN     PyTorch model with learnable constitutive params
  physics_loss → total_loss()       data + equilibrium + regularisation terms
  train_pinn   → train()            Adam → L-BFGS training loop
  export_params→ export_yaml()      fitted params → defaults_extended.yaml
"""
