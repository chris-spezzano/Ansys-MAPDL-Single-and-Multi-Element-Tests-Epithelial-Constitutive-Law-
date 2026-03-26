from ansys.mapdl.core import launch_mapdl

mapdl = launch_mapdl()   # let it choose a free port
print(mapdl)