from em_sim.physics import PointCharge, electric_field

charges = [PointCharge(1e-9, (0, 0, 0)), PointCharge(-1e-9, (0, 1, 0))]
field, contributions = electric_field(charges, (1, 0, 0), return_contributions=True)
print('Individual fields (N/C):', contributions)
print('Resultant field (N/C):', field)
