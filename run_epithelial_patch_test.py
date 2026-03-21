# file: epithelial_patch_test.py

from ansys.mapdl.core import launch_mapdl

mapdl = launch_mapdl(start_instance=False, port=50052)

mapdl.clear()
mapdl.prep7()

# Element and plane-stress setting (usermatps)
mapdl.et(1, "PLANE182")
mapdl.keyopt(1, 3, 0)              # plane stress

# USER material parameters:
#   prop(1) = K_mod   cell area elasticity
#   prop(2) = A0      reference cell area
#   prop(3) = gamma0  junction tension
#   prop(4) = Lambda0 isotropic tension
mat_id = 1
mapdl.tb("USER", mat_id, "", "", 4)

K_mod   = 1.0
A0      = 1.0
gamma0  = 0.3
Lambda0 = 0.0

mapdl.tbpt("", K_mod, A0, gamma0, Lambda0)

# 1-element patch: unit square, 4 nodes
mapdl.n(1, 0, 0)
mapdl.n(2, 1, 0)
mapdl.n(3, 1, 1)
mapdl.n(4, 0, 1)
mapdl.e(1, 2, 3, 4)

# Boundary conditions:
#   node 1 (0,0): fully clamped
#   nodes 2,3 (right edge): UY=0, UX=0.01 (prescribed tension)
mapdl.d(1, "ALL", 0)
mapdl.d(2, "UY", 0)
mapdl.d(3, "UY", 0)
mapdl.d(2, "UX", 0.01)
mapdl.d(3, "UX", 0.01)

mapdl.finish()

# Solution
mapdl.run("/SOLU")
mapdl.antype("STATIC")
mapdl.nlgeom("ON")
mapdl.outres("ALL", "ALL")
mapdl.nsubst(1, 1, 1)
mapdl.solve()
mapdl.finish()

# Postprocessing
mapdl.post1()
mapdl.set("LAST")

ux = mapdl.post_processing.nodal_displacement("X")
uy = mapdl.post_processing.nodal_displacement("Y")
print("ux:", ux)
print("uy:", uy)

mapdl.post_processing.plot_nodal_displacement("NORM")
